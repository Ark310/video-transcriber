from pathlib import Path

from faster_whisper import WhisperModel


clip = Path(".transcription-work/suspect_5m.wav")
model = WhisperModel("large-v3", device="cpu", compute_type="int8", cpu_threads=8)
segments, info = model.transcribe(
    str(clip),
    language="en",
    beam_size=10,
    best_of=10,
    condition_on_previous_text=False,
    vad_filter=False,
    word_timestamps=True,
    initial_prompt="User Master permissions: edit narration, free-form templates, confirmation templates, and view posted entries.",
)
print(f"duration={info.duration:.3f}")
for segment in segments:
    print(
        f"{segment.start + 295:.3f}-{segment.end + 295:.3f} "
        f"logp={segment.avg_logprob:.3f}: {segment.text.strip()}"
    )
