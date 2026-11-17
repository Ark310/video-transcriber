# accuracy-test: local Whisper vs. the Teams transcript

The one-day experiment (26-27 Oct 2026) that came before the Video Transcriber app. It asked one question: **can a fully local Whisper transcript match or beat the Microsoft Teams auto-transcript of a recorded product walkthrough?**

Only the scripts are published. The recording, the Teams `.docx`, every generated transcript, frame grabs and audio clips are private and are excluded by `.gitignore`.

| Script | What it does |
|---|---|
| `transcribe_local.py` | `python transcribe_local.py <video> [--model large-v3]`. Runs faster-whisper on CUDA/float16, falls back to CPU/int8, and records every attempt (with its error), the GPU name, versions and timings in `.transcription-work/run_metadata.json`. Writes `transcripts/raw_timestamped_transcript.txt`, `timestamped_subtitles.srt` and `segments.json` (per-segment avg log-prob and no-speech probability). |
| `recheck_segment.py` | Re-decodes an extracted suspect clip (`.transcription-work/suspect_5m.wav`) with stricter settings (beam 10, best_of 10, no previous-text conditioning, no VAD, domain prompt) and prints each segment's log-probability on the original timeline. |
| `compare_transcripts.py` | Pulls the speech out of the Teams `.docx` (raw zip/XML, speaker and time stamps removed). It then tokenises the Teams, raw, corrected-SRT and cleaned transcripts without case or punctuation and computes word-level Levenshtein alignment (substitutions, deletions, insertions, WER) plus a `difflib` sequence-match ratio. Output goes to `.transcription-work/comparison_metrics.json`. |

## Findings (numbers only)

Reference: the Teams transcript, 1,762 words, of a 12 min 55 s recording.

| Hypothesis | Words | Matches | Sub | Del | Ins | WER | Word accuracy | Sequence match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Whisper large-v3 | 1,826 | 1,708 | 39 | 15 | 79 | 7.5% | 92.5 | 95.3 |
| Corrected SRT | 1,764 | 1,702 | 43 | 17 | 19 | 4.5% | **95.5** | **96.8** |
| Cleaned, edited prose | 1,334 | 717 | 575 | 470 | 42 | 61.7% | 38.3 | 48.1 |

- **Hallucination was the main error source.** The raw pass had 64 more words than the reference, almost all of them in one looping, low-log-prob stretch of about 40 seconds with collapsed timestamps. Re-decoding that stretch with stricter settings removed 60 of the 79 insertions.
- **Healthy speech decodes at a log-prob of about -0.1 to -0.3, and the hallucinated lines sat well below that.** This gave the app its `LOW_LOGPROB = -0.6`, `HIGH_COMPRESSION = 2.4` and "three or more 1.0 s segments" rules.
- **The edited prose score is not an accuracy score.** Rephrasing for readability turns into substitutions and deletions even when the meaning is preserved. It is reported only to show why the comparison has to use the verbatim transcript.
- **The reference is not ground truth.** The Teams transcript mis-hears several product terms, so a correct local spelling counts against the local transcript.
- **Runtime:** the GPU path failed (`cublas64_12.dll` not found), so the run used CPU/int8 and took 607 s of inference for 775 s of audio. The app fixes the DLL lookup and runs on the GPU.
