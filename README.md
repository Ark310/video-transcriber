# Video Transcriber

> Point it at a folder of recordings and get an accurate, speaker-labelled `.srt` next to every video. It runs entirely on the local GPU with Whisper large-v3 and pyannote, and it finds and repairs the sections Whisper hallucinated.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Whisper](https://img.shields.io/badge/Whisper-large--v3-412991)
![faster-whisper](https://img.shields.io/badge/faster--whisper-CTranslate2-informational)
![pyannote](https://img.shields.io/badge/pyannote.audio-3.3-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Built with Claude Code](https://img.shields.io/badge/Built%20with-Claude%20Code-D97757?logo=anthropic&logoColor=white)

<!-- showcase:banner:start -->
> 🧭 Part of **Abdul Raqeeb Khatri's portfolio**: [📂 Hub](https://github.com/Ark310/portfolio) · [🌐 Site](https://portfolio.khatris.ca) · [💼 Experience](https://github.com/Ark310/experience)
<!-- showcase:banner:end -->

## Overview

Training and product-walkthrough recordings need subtitles and searchable transcripts. Cloud tools such as the meeting platform's auto-transcript send the recording off the machine and still make mistakes. Plain Whisper is accurate most of the time, but now and then it **hallucinates**: on a long pause or a stretch of UI clicking it can loop a phrase or invent a sentence, often stamping each line with a suspicious exactly-one-second duration.

Video Transcriber is a small desktop app that keeps everything local. It queues every video in a folder, transcribes each one with Whisper large-v3 on the GPU, re-decodes only the spans that look hallucinated, labels speakers with pyannote, and writes `<video>.srt` beside the video. Nothing else is written to the video folder.

It started as a one-day experiment ([`accuracy-test/`](accuracy-test/)) that measured local Whisper against the Teams transcript of the same recording. The repair step exists because of what that experiment found.

<!-- showcase:why-impact:start -->
## 💡 Why I Built It

Training and walkthrough recordings needed accurate subtitles, but cloud transcription sends recordings off the machine and still makes mistakes. Plain local Whisper was close, but now and then it hallucinated looping or invented lines. I wanted a tool that keeps everything local and catches those spans by itself.

## 📈 Impact

- Word accuracy against the Teams transcript of a 13-minute walkthrough went from **92.5 to 95.5** after the repair step, and WER from 7.5% to 4.5%.
- Repairing the hallucinated span cut extra (inserted) words from **79 to 19**.
- Runs fully on a local 8 GB GPU (Whisper and pyannote take turns on the card). Only `<video>.srt` is ever written next to a video, and **12** unit tests cover the repair and speaker logic.

`95.5 word accuracy vs Teams` · `WER 7.5% → 4.5%`
<!-- showcase:why-impact:end -->

## Features

- **Folder queue**: scans a folder and its subfolders (skipping hidden folders such as `.venv`), queues every video that has no SRT yet, and lists videos that already have one as skipped. You can remove items, redo finished ones, open the SRT or show it in Explorer.
- **Hallucination repair**: flags segments with a low average log-probability (< -0.6), a high compression ratio (> 2.4), repeated trigrams, adjacent duplicate lines, or runs of three or more collapsed 1.0-second timestamps. Each flagged span is re-decoded with stricter settings (beam 10, best_of 10, no previous-text conditioning, no VAD), and the new text replaces the old **only if it scores better**.
- **Speaker labels**: pyannote `speaker-diarization-3.1` with Auto or a fixed 1-10 speaker count. Auto mode drops "speakers" with under 10% of the talk time, which is usually one presenter split in two. Words are assigned per speaker, and a segment is only split when another speaker holds at least 1 second of it, so boundary flicker doesn't chop sentences apart.
- **Readable cues**: segments are cut at sentence ends, or at commas and hard limits (7 s / 90 characters) when a sentence runs long.
- **Fits an 8 GB GPU**: Whisper is parked in system RAM while pyannote uses the GPU, because together they overflow 8 GB and Windows starts paging VRAM. It falls back to CPU/int8 if CUDA is unavailable.
- **Safe by design**: the SRT is staged in `%TEMP%` and moved into place, so a cancelled or crashed run never leaves a partial file. Intermediates stay in memory. The Hugging Face token is stored by `huggingface_hub` in the user profile, never by the app.
- **Custom vocabulary**: product terms go into Whisper's initial prompt, so screen and feature names come out spelled correctly.
- **Windows GPU packaging**: the CUDA/cuDNN DLLs that ship inside the pip wheels are added to the DLL search path, so CTranslate2 finds cuBLAS without a separate CUDA install. That error is what pushed the first experiment onto the CPU.

## Tech Stack

| Layer | Choice |
|---|---|
| Speech-to-text | OpenAI Whisper **large-v3** via **faster-whisper** (CTranslate2), CUDA float16 or CPU int8 |
| Speaker diarization | **pyannote.audio 3.3.2**, `pyannote/speaker-diarization-3.1` (gated model on Hugging Face) |
| Runtime | Python 3.11, PyTorch / torchaudio 2.7.1 (CUDA 12.8 wheels), numpy |
| GUI | Tkinter / ttk, worker thread with an event queue |
| Evaluation | word-level Levenshtein alignment and `difflib` sequence matching (`accuracy-test/`) |

## Architecture

```mermaid
flowchart LR
    A[Folder scan<br/>videos.py] --> B[Queue<br/>app.py]
    B --> C[Decode audio<br/>16 kHz mono]
    C --> D[Whisper large-v3<br/>beam 5, VAD, word timestamps]
    D --> E{Suspicious spans?<br/>log-prob, compression,<br/>repetition, 1.0 s runs}
    E -- yes --> F[Re-decode span<br/>beam 10, no conditioning]
    F --> G[Keep if span_score improves]
    E -- no --> H
    G --> H[pyannote diarization<br/>Whisper parked in RAM]
    H --> I[Drop minor speakers<br/>assign per word]
    I --> J[Build cues<br/>7 s / 90 chars]
    J --> K[Atomic SRT write<br/>%TEMP% then move]
```

| File | Role |
|---|---|
| `app.py` | Tkinter GUI: folder picker, options, queue and completed lists, progress, log, settings in `%APPDATA%\VideoTranscriber\settings.json` |
| `engine.py` | The pipeline: model loading, transcription, repair, diarization, speaker assignment, cue building, SRT writing |
| `videos.py` | Lightweight video discovery, with no ML imports so the window opens instantly |
| `Launch Transcriber.bat` | First run builds `.venv` with Python 3.11 and installs `requirements.txt`, then starts the app with `pythonw` |
| `accuracy-test/` | The experiment that came first: local transcription CLI, suspect-clip re-check, and transcript scoring |
| `tests/` | Unit tests for the repair heuristics, cue building, speaker assignment, SRT writing and discovery |

## Getting Started

**Requirements:** Windows 10/11, Python 3.11, an NVIDIA GPU with 8 GB or more for comfortable speed (CPU works, slowly), and a free Hugging Face account if you want speaker labels.

```bash
git clone https://github.com/Ark310/video-transcriber.git
cd video-transcriber
```

Double-click **`Launch Transcriber.bat`**. The first run creates `.venv` and downloads PyTorch and the models (a few GB). Edit the Python path at the top of the batch file if Python 3.11 isn't installed at `C:\Program Files\Python311`.

Or run it manually:

```bash
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\pythonw app.py
```

**For speaker labels:** accept the terms for `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0` on huggingface.co. Then click **Hugging Face token…** in the app and paste a read token.

**Tests** (no GPU stack needed: `torch` and `faster_whisper` are stubbed):

```bash
pip install numpy pytest
python -m pytest -q
```

## Configuration

Everything is set in the GUI and saved to `%APPDATA%\VideoTranscriber\settings.json`:

| Setting | Meaning |
|---|---|
| Video folder | Scanned recursively; hidden folders are skipped |
| Custom terms | Passed to Whisper as the initial prompt, e.g. `User Master, TOTP, Override Overdraft Limit` |
| Identify speakers | Turns pyannote diarization on or off |
| Number of speakers | `Auto` (minor speakers dropped) or a fixed 1-10 |

The tuning constants (`LOW_LOGPROB`, `HIGH_COMPRESSION`, `COLLAPSED_SECONDS`, `MIN_SPLIT_SECONDS`, `MIN_SPEAKER_SHARE`, `MAX_CUE_SECONDS`, `MAX_CUE_CHARS`) are at the top of `engine.py`.

## Results

These results come from scoring a 13-minute internal product walkthrough against the meeting platform's own transcript of the same recording, word for word, ignoring case and punctuation. The recording and all transcripts stay private; only the numbers are published here. [`accuracy-test/README.md`](accuracy-test/README.md) has the method.

| Transcript | Word accuracy vs Teams | Errors (sub / del / ins) | WER | Sequence match |
|---|---:|---:|---:|---:|
| Whisper large-v3, first pass | 92.5 | 133 (39 / 15 / 79) | 7.5% | 95.3 |
| After repairing the hallucinated span | **95.5** | 79 (43 / 17 / 19) | **4.5%** | **96.8** |

- The repair cut insertions from **79 to 19**. Most of the extra words came from a single hallucinated stretch of about 40 seconds.
- The remaining differences are mostly ones where the reference is wrong: the reference transcript itself mis-hears product terms, and a correct local spelling then counts as an error.
- In the app, **batched** decoding was about 3x faster but dropped words (92.7 vs 95.7 match), so sequential decoding was kept.

## Project Journey

| Date | Step |
|---|---|
| 2026-10-26 | Question: is local, private transcription good enough to replace cloud transcripts for internal walkthrough recordings? |
| 2026-10-27 morning | `transcribe_local.py`: Whisper large-v3 on the GPU **failed** (`cublas64_12.dll` not found), so the fallback ran on CPU/int8. That took 10 minutes for 13 minutes of video. |
| 2026-10-27 midday | A stretch of about 40 seconds came out as looping, low-confidence text with collapsed timestamps. `recheck_segment.py` re-decoded the clip with stricter settings, and the log-probabilities showed a clear cutoff between real and hallucinated speech. |
| 2026-10-27 afternoon | `compare_transcripts.py` scored everything against the Teams transcript: 92.5 raw and 95.5 corrected. Work on the GUI app started the same afternoon. |
| 2026-10-28 | `engine.py`: automatic detection and repair of suspicious spans using the thresholds found the day before, pyannote speaker labels, a VRAM juggling fix for 8 GB cards, and the CUDA DLL path fix that makes the GPU path work. Batched decoding was tried and rejected. |
| 2026-10-28 | Dependencies pinned around a pyannote / huggingface_hub incompatibility. |
| 2026-11-17 | Portfolio packaging: README, tests for the pure helpers, licence. |

Early history was reconstructed from file modification times. The source folders weren't under git.

## 🤖 Built with AI

- Built with **Claude Code** as the AI pair-programmer. The working machine has a Claude Code project for the experiment folder, last active on 2026-10-27, and the app was built from there. The session transcripts are not part of this export, so the exact number of sessions is not known.
- **6** source commits reconstructed from file timestamps, plus the portfolio commit. All carry a `Co-Authored-By: Claude` trailer.
- **12** unit tests were added for this release and pass. They stub `torch` and `faster_whisper`, so the heuristics can be tested on any machine.
- Every threshold in the repair step came from the measured failure in `accuracy-test/`, not from guesswork.

Designed and built by Abdul Raqeeb Khatri, with Claude Code and Codex as AI pair-programmers.

## License

MIT, see [LICENSE](LICENSE). The models have their own licences: Whisper is MIT, and the pyannote models are gated on Hugging Face under their own terms.

<!-- showcase:footer:start -->
---

<p align="center"><a href="https://github.com/Ark310/portfolio">← Back to the portfolio hub</a> · <a href="https://portfolio.khatris.ca">Interactive site</a> · <a href="https://github.com/Ark310/experience">Experience</a></p>

**Related projects:** [YouTube Video Downloader](https://github.com/Ark310/youtube-video-downloader) · [Read AI Meeting Downloader](https://github.com/Ark310/readai-meeting-downloader) · [Enterprise Knowledge Platform](https://github.com/Ark310/enterprise-knowledge-platform)
<!-- showcase:footer:end -->

## Author

**Abdul Raqeeb Khatri** ([@Ark310](https://github.com/Ark310))
