from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import ctranslate2
import faster_whisper
from faster_whisper import WhisperModel


def timestamp(seconds: float, srt: bool = False) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    separator = "," if srt else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def gpu_name() -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip().splitlines()[0]
    except Exception:
        return "unavailable"


def transcribe(video: Path, model_name: str, device: str, compute_type: str):
    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        cpu_threads=8,
        num_workers=1,
    )
    segment_iterator, info = model.transcribe(
        str(video),
        language="en",
        task="transcribe",
        beam_size=5,
        best_of=5,
        patience=1.0,
        condition_on_previous_text=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        initial_prompt="System administration, security, and User Master walkthrough.",
    )
    segments = []
    for segment in segment_iterator:
        text = segment.text.strip()
        if text:
            segments.append(
                {
                    "id": segment.id,
                    "start": segment.start,
                    "end": segment.end,
                    "text": text,
                    "avg_logprob": segment.avg_logprob,
                    "no_speech_prob": segment.no_speech_prob,
                }
            )
    return segments, {
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
        "duration_after_vad": info.duration_after_vad,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--output-dir", type=Path, default=Path("transcripts"))
    parser.add_argument("--work-dir", type=Path, default=Path(".transcription-work"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    started_wall = time.time()
    started_local = time.strftime("%Y-%m-%d %H:%M:%S %z")
    attempts = []
    selected = None
    segments = None
    info = None

    for device, compute_type in (("cuda", "float16"), ("cpu", "int8")):
        attempt_start = time.time()
        try:
            candidate_segments, candidate_info = transcribe(
                args.video, args.model, device, compute_type
            )
            attempts.append(
                {
                    "device": device,
                    "compute_type": compute_type,
                    "status": "success",
                    "seconds": time.time() - attempt_start,
                }
            )
            selected = {"device": device, "compute_type": compute_type}
            segments, info = candidate_segments, candidate_info
            break
        except Exception as exc:
            attempts.append(
                {
                    "device": device,
                    "compute_type": compute_type,
                    "status": "failed",
                    "seconds": time.time() - attempt_start,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
            print(
                f"{device}/{compute_type} failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    if segments is None or info is None or selected is None:
        metadata = {
            "status": "failed",
            "attempts": attempts,
            "elapsed_seconds": time.time() - started_wall,
        }
        (args.work_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return 1

    raw_path = args.output_dir / "raw_timestamped_transcript.txt"
    srt_path = args.output_dir / "timestamped_subtitles.srt"
    segments_path = args.work_dir / "segments.json"

    raw_lines = [
        f"Source: {args.video.name}",
        f"Model: {args.model}",
        f"Runtime: {selected['device']} / {selected['compute_type']}",
        "",
    ]
    for segment in segments:
        raw_lines.append(
            f"[{timestamp(segment['start'])} --> {timestamp(segment['end'])}] "
            f"{segment['text']}"
        )
    raw_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    srt_blocks = []
    for index, segment in enumerate(segments, start=1):
        srt_blocks.append(
            f"{index}\n"
            f"{timestamp(segment['start'], True)} --> {timestamp(segment['end'], True)}\n"
            f"{segment['text']}"
        )
    srt_path.write_text("\n\n".join(srt_blocks) + "\n", encoding="utf-8")
    segments_path.write_text(json.dumps(segments, indent=2), encoding="utf-8")

    metadata = {
        "status": "success",
        "source": str(args.video.resolve()),
        "model": args.model,
        "software": {
            "python": platform.python_version(),
            "faster_whisper": faster_whisper.__version__,
            "ctranslate2": ctranslate2.__version__,
        },
        "gpu_name": gpu_name(),
        "selected_runtime": selected,
        "attempts": attempts,
        "started_local": started_local,
        "finished_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "elapsed_seconds": time.time() - started_wall,
        "transcription_info": info,
        "segment_count": len(segments),
        "first_segment_start": segments[0]["start"] if segments else None,
        "last_segment_end": segments[-1]["end"] if segments else None,
        "outputs": {
            "raw": str(raw_path.resolve()),
            "srt": str(srt_path.resolve()),
            "segments": str(segments_path.resolve()),
        },
    }
    (args.work_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
