"""Transcription pipeline: faster-whisper -> repair suspicious spans -> pyannote speakers -> SRT.

The only file this module ever writes next to a video is "<video name>.srt".
Intermediate data stays in memory; the SRT is staged in %TEMP% and moved into place.
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

# pyannote 3.x checkpoints predate torch's weights_only default; they are loaded
# only from the official pyannote Hugging Face repositories.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _add_cuda_dll_dirs() -> None:
    """Expose the CUDA/cuDNN DLLs shipped in pip wheels so CTranslate2 can load them."""
    candidates = []
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec and torch_spec.origin:
        candidates.append(Path(torch_spec.origin).parent / "lib")
    nvidia_spec = importlib.util.find_spec("nvidia")
    if nvidia_spec and nvidia_spec.submodule_search_locations:
        for root in nvidia_spec.submodule_search_locations:
            candidates.extend(Path(root).glob("*/bin"))
    for directory in candidates:
        if directory.is_dir():
            os.add_dll_directory(str(directory))
            os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")


_add_cuda_dll_dirs()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from faster_whisper import WhisperModel, decode_audio  # noqa: E402

from videos import srt_path_for  # noqa: E402

WHISPER_MODEL = "large-v3"
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
SAMPLE_RATE = 16_000
# Batched decoding was tested: ~3x faster transcription but it dropped words (Teams match
# 92.7 vs 95.7), so sequential decoding is kept.
MAX_CUE_SECONDS = 7.0
MAX_CUE_CHARS = 90

# Repair thresholds, tuned on the hallucinated 05:10-05:49 span of the test recording.
LOW_LOGPROB = -0.6          # healthy speech decodes around -0.1 to -0.3
HIGH_COMPRESSION = 2.4      # repetitive text compresses unusually well
COLLAPSED_SECONDS = 1.0     # hallucinated runs often get exactly 1.0 s timestamps
MIN_SPLIT_SECONDS = 1.0     # shorter speaker changes inside a segment are boundary noise
MIN_SPEAKER_SHARE = 0.10    # auto-detected speakers below this share of talk time are dropped


class Cancelled(Exception):
    pass


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float
    compression_ratio: float
    no_speech_prob: float
    words: list[Word] = field(default_factory=list)


@dataclass
class Settings:
    vocabulary: str = ""
    identify_speakers: bool = True
    num_speakers: int | None = None  # None = auto-detect


@dataclass
class Result:
    srt_path: Path
    device: str
    speakers: int
    cues: int
    repaired_spans: int


class Pipeline:
    def __init__(self, log):
        self.log = log
        self.whisper: WhisperModel | None = None
        self.device = ""
        self.diarizer = None

    # ---------------------------------------------------------------- models
    def load_whisper(self) -> None:
        if self.whisper is not None:
            return
        try:
            self.log("Loading Whisper large-v3 on GPU (CUDA / float16)...")
            model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
            # Run one tiny decode: CUDA library problems only surface at inference time.
            warmup, _ = model.transcribe(np.zeros(SAMPLE_RATE * 2, dtype=np.float32),
                                         language="en", vad_filter=False)
            list(warmup)
            self.whisper, self.device = model, "GPU (CUDA float16)"
        except Exception as exc:
            self.log(f"GPU unavailable ({type(exc).__name__}: {exc}); falling back to CPU / int8.")
            threads = max(1, (os.cpu_count() or 8) // 2)
            self.whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8",
                                        cpu_threads=threads)
            self.device = "CPU (int8)"
        self.log(f"Whisper ready on {self.device}.")

    def load_diarizer(self) -> None:
        if self.diarizer is not None:
            return
        from huggingface_hub import get_token
        from pyannote.audio import Pipeline as PyannotePipeline

        if not get_token():
            raise RuntimeError("No Hugging Face token saved. Use 'Hugging Face token...' first.")
        self.log("Loading pyannote speaker-diarization-3.1...")
        diarizer = PyannotePipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=True)
        if diarizer is None:
            raise RuntimeError(
                "Could not load the speaker model. Accept the terms for "
                "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0 on huggingface.co."
            )
        if torch.cuda.is_available():
            diarizer.to(torch.device("cuda"))
        self.diarizer = diarizer
        self.log("Speaker model ready.")

    # -------------------------------------------------------------- pipeline
    def process(self, video: Path, settings: Settings, progress, cancel) -> Result:
        """progress(fraction, stage) is called often; cancel() returning True aborts."""
        def check():
            if cancel():
                raise Cancelled()

        progress(0.0, "Loading models")
        self.load_whisper()
        if settings.identify_speakers:
            self.load_diarizer()
        check()

        progress(0.02, "Decoding audio")
        audio = decode_audio(str(video), sampling_rate=SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE
        prompt = settings.vocabulary.strip() or None
        check()

        segments = self._transcribe(audio, duration, prompt, progress, check)

        progress(0.70, "Checking for misheard sections")
        segments, repaired = self._repair(audio, segments, prompt, progress, check)

        speakers = 0
        if settings.identify_speakers:
            # Whisper + pyannote together overflow an 8 GB card, and Windows then pages VRAM
            # to system RAM (orders of magnitude slower), so park Whisper in RAM meanwhile.
            on_gpu = self.whisper.model.device == "cuda"
            if on_gpu:
                self.whisper.model.unload_model(to_cpu=True)
            try:
                turns = self._diarize(audio, settings.num_speakers, progress, check)
            finally:
                if on_gpu:
                    torch.cuda.empty_cache()
                    self.whisper.model.load_model()
            if settings.num_speakers is None:
                turns = drop_minor_speakers(turns)
            speakers = assign_speakers(segments, turns)

        progress(0.98, "Writing subtitles")
        cues = build_cues(segments, with_speakers=settings.identify_speakers)
        target = srt_path_for(video)
        write_srt_atomically(cues, target)
        progress(1.0, "Done")
        return Result(target, self.device, speakers, len(cues), repaired)

    def _decode(self, audio, prompt, **options) -> list[Segment]:
        raw, _ = self.whisper.transcribe(audio, language="en", task="transcribe",
                                         word_timestamps=True, initial_prompt=prompt, **options)
        return [_to_segment(s) for s in raw]

    def _transcribe(self, audio, duration, prompt, progress, check) -> list[Segment]:
        progress(0.05, "Transcribing")
        raw, _ = self.whisper.transcribe(
            audio,
            language="en",
            task="transcribe",
            beam_size=5,
            best_of=5,
            patience=1.0,
            condition_on_previous_text=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            word_timestamps=True,
            initial_prompt=prompt,
        )
        segments = []
        for s in raw:
            check()
            segment = _to_segment(s)
            if segment.text:
                segments.append(segment)
            progress(0.05 + 0.65 * min(1.0, segment.end / max(duration, 1e-6)), "Transcribing")
        return split_long_segments(segments)

    def _repair(self, audio, segments, prompt, progress, check):
        """Re-decode spans that look hallucinated, keeping the re-decode only if it scores better."""
        spans = find_suspicious_spans(segments)
        if not spans:
            return segments, 0
        self.log(f"Re-checking {len(spans)} suspicious section(s).")
        repaired = 0
        # Work from the end so earlier indices stay valid while splicing.
        for number, (first, last) in enumerate(reversed(spans), start=1):
            check()
            progress(0.70 + 0.05 * number / len(spans), "Re-checking misheard sections")
            start = segments[first - 1].end if first > 0 else 0.0
            end = segments[last + 1].start if last + 1 < len(segments) else len(audio) / SAMPLE_RATE
            clip = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
            redo = self._decode(clip, prompt, beam_size=10, best_of=10,
                                condition_on_previous_text=False, vad_filter=False)
            redo = split_long_segments([_shift(s, start) for s in redo
                                        if s.text and not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)])
            old = segments[first:last + 1]
            if span_score(redo) > span_score(old):
                segments[first:last + 1] = redo
                repaired += 1
                self.log(f"  Replaced {_clock(start)}-{_clock(end)} with a cleaner re-decode.")
            else:
                self.log(f"  Kept original text for {_clock(start)}-{_clock(end)}.")
        return segments, repaired

    def _diarize(self, audio, num_speakers, progress, check):
        weights = {"segmentation": (0.75, 0.05), "speaker_counting": (0.80, 0.0),
                   "embeddings": (0.80, 0.16), "discrete_diarization": (0.96, 0.0)}

        def hook(step_name, step_artifact, file=None, total=None, completed=None):
            check()
            base, span = weights.get(step_name, (0.96, 0.0))
            fraction = (completed / total) if total and completed is not None else 1.0
            progress(base + span * fraction, "Identifying speakers")

        progress(0.75, "Identifying speakers")
        waveform = torch.from_numpy(audio).unsqueeze(0)
        options = {"num_speakers": num_speakers} if num_speakers else {}
        annotation = self.diarizer({"waveform": waveform, "sample_rate": SAMPLE_RATE},
                                   hook=hook, **options)
        return [(turn.start, turn.end, label)
                for turn, _, label in annotation.itertracks(yield_label=True)]


# ------------------------------------------------------------------ helpers
def _to_segment(s) -> Segment:
    words = [Word(w.start, w.end, w.word) for w in (s.words or [])]
    return Segment(s.start, s.end, s.text.strip(), s.avg_logprob, s.compression_ratio,
                   s.no_speech_prob, words)


def _shift(segment: Segment, offset: float) -> Segment:
    segment.start += offset
    segment.end += offset
    for word in segment.words:
        word.start += offset
        word.end += offset
    return segment


def split_long_segments(segments: list[Segment]) -> list[Segment]:
    """Cut segments at sentence ends, and at commas or hard limits when a sentence runs long."""
    result = []
    for segment in segments:
        if not segment.words:
            result.append(segment)
            continue
        piece: list[Word] = []
        for index, word in enumerate(segment.words):
            piece.append(word)
            text = "".join(w.text for w in piece).strip()
            seconds = piece[-1].end - piece[0].start
            ending = word.text.rstrip()
            long_enough = seconds >= MAX_CUE_SECONDS * 0.6 or len(text) >= MAX_CUE_CHARS * 0.6
            if (index == len(segment.words) - 1
                    or ending.endswith((".", "?", "!"))
                    or (ending.endswith((",", ";", ":")) and long_enough)
                    or seconds >= MAX_CUE_SECONDS or len(text) >= MAX_CUE_CHARS):
                result.append(Segment(piece[0].start, piece[-1].end, text, segment.avg_logprob,
                                      segment.compression_ratio, segment.no_speech_prob, piece))
                piece = []
    return result


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9' ]", "", text.lower()).strip()


def _has_repetition(text: str) -> bool:
    words = _normalise(text).split()
    trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    if trigrams and max(trigrams.count(t) for t in set(trigrams)) >= 3:
        return True
    return any(len(set(words[i:i + 4])) == 1 for i in range(len(words) - 3))


def find_suspicious_spans(segments: list[Segment]) -> list[tuple[int, int]]:
    flagged = set()
    for i, s in enumerate(segments):
        if (s.avg_logprob < LOW_LOGPROB or s.compression_ratio > HIGH_COMPRESSION
                or _has_repetition(s.text)):
            flagged.add(i)
        if i and _normalise(s.text) and _normalise(s.text) == _normalise(segments[i - 1].text):
            flagged.update({i - 1, i})
    # Three or more back-to-back segments of exactly 1.0 s are a collapsed-timestamp sign.
    run = []
    for i, s in enumerate(segments + [None]):
        if s is not None and abs((s.end - s.start) - COLLAPSED_SECONDS) < 0.01:
            run.append(i)
            continue
        if len(run) >= 3:
            flagged.update(run)
        run = []

    spans = []
    for i in sorted(flagged):
        if spans and i <= spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], i)
        else:
            spans.append((i, i))
    return spans


def span_score(segments: list[Segment]) -> float:
    """Duration-weighted log-probability, penalised for repetition and collapsed timing."""
    if not segments:
        return -10.0
    total = sum(max(s.end - s.start, 0.01) for s in segments)
    score = sum(s.avg_logprob * max(s.end - s.start, 0.01) for s in segments) / total
    texts = [_normalise(s.text) for s in segments]
    duplicates = sum(1 for a, b in zip(texts, texts[1:]) if a and a == b)
    repeats = sum(1 for s in segments if _has_repetition(s.text))
    collapsed = sum(1 for s in segments if abs((s.end - s.start) - COLLAPSED_SECONDS) < 0.01)
    return score - 0.5 * duplicates - 0.5 * repeats - 0.1 * collapsed


def drop_minor_speakers(turns):
    """Remove speakers with a tiny share of talk time.

    On presentation-style recordings pyannote often splits one presenter into a main voice
    plus a small spurious one. Their words then fall to whichever main speaker overlaps or
    is nearest. The trade-off: someone who genuinely says very little is folded in too.
    """
    totals: dict[str, float] = {}
    for start, end, label in turns:
        totals[label] = totals.get(label, 0.0) + (end - start)
    overall = sum(totals.values())
    keep = {label for label, seconds in totals.items() if seconds >= MIN_SPEAKER_SHARE * overall}
    return [turn for turn in turns if turn[2] in keep]


def assign_speakers(segments: list[Segment], turns) -> int:
    """Label words with diarization speakers; returns the number of distinct speakers.

    Each subtitle segment takes the speaker who covers most of it. A segment is only split
    when another speaker holds a run of its words for at least MIN_SPLIT_SECONDS, because
    word-level diarization flickers at boundaries and would otherwise chop sentences apart.
    """
    if not turns:
        return 0
    for segment in segments:
        main = _dominant_speaker(turns, segment.start, segment.end)
        labels = [_dominant_speaker(turns, w.start, w.end, fallback=main) for w in segment.words]
        i = 0
        while i < len(labels):
            j = i
            while j + 1 < len(labels) and labels[j + 1] == labels[i]:
                j += 1
            run_seconds = segment.words[j].end - segment.words[i].start
            if labels[i] != main and run_seconds < MIN_SPLIT_SECONDS:
                labels[i:j + 1] = [main] * (j - i + 1)
            i = j + 1
        for word, label in zip(segment.words, labels):
            word.speaker = label

    names: dict[str, str] = {}
    for segment in segments:
        for word in segment.words:
            if word.speaker not in names:
                names[word.speaker] = f"Speaker {len(names) + 1}"
            word.speaker = names[word.speaker]
    return len(names)


def _dominant_speaker(turns, start: float, end: float, fallback: str | None = None) -> str:
    overlap: dict[str, float] = {}
    for turn_start, turn_end, label in turns:
        shared = min(turn_end, end) - max(turn_start, start)
        if shared > 0:
            overlap[label] = overlap.get(label, 0.0) + shared
    if overlap:
        return max(overlap, key=overlap.get)
    if fallback is not None:
        return fallback
    middle = (start + end) / 2
    return min(turns, key=lambda t: min(abs(t[0] - middle), abs(t[1] - middle)))[2]


def build_cues(segments: list[Segment], with_speakers: bool) -> list[tuple[float, float, str]]:
    cues = []
    for segment in segments:
        if not with_speakers or not segment.words or segment.words[0].speaker is None:
            cues.append((segment.start, segment.end, segment.text))
            continue
        run: list[Word] = []
        for word in segment.words + [None]:
            if word is not None and (not run or word.speaker == run[0].speaker):
                run.append(word)
                continue
            text = "".join(w.text for w in run).strip()
            if text:
                cues.append((run[0].start, run[-1].end, f"{run[0].speaker}: {text}"))
            run = [word] if word is not None else []
    return cues


def _clock(seconds: float, srt: bool = False) -> str:
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    if srt:
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def write_srt_atomically(cues, target: Path) -> None:
    blocks = [f"{i}\n{_clock(start, True)} --> {_clock(end, True)}\n{text}"
              for i, (start, end, text) in enumerate(cues, start=1)]
    staging = Path(tempfile.gettempdir()) / f"video-transcriber-{uuid.uuid4().hex}.srt"
    try:
        staging.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
        shutil.move(str(staging), str(target))
    finally:
        staging.unlink(missing_ok=True)
