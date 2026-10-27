from __future__ import annotations

import json
import re
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
TEAMS = ROOT / "walkthrough_Transcript_from_Teams.docx"
RAW = ROOT / "transcripts" / "raw_timestamped_transcript.txt"
CLEAN = ROOT / "transcripts" / "cleaned_transcript.md"
SRT = ROOT / "transcripts" / "timestamped_subtitles.srt"
OUT = ROOT / ".transcription-work" / "comparison_metrics.json"


def read_docx_paragraphs(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    paragraphs = []
    for paragraph in re.findall(r"<w:p\b.*?</w:p>", xml, flags=re.S):
        parts = re.findall(r"<w:t(?:\s[^>]*)?>(.*?)</w:t>", paragraph, flags=re.S)
        text = "".join(parts)
        text = (
            text.replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", '"')
            .replace("&apos;", "'")
        )
        if text.strip():
            paragraphs.append(text.strip())
    return paragraphs


def teams_speech() -> str:
    paragraphs = read_docx_paragraphs(TEAMS)[3:]
    text = " ".join(paragraphs)
    text = re.sub(r"(?:Sam Rivera|Abdul Raqeeb Khatri)\s+\d{1,2}:\d{2}", " ", text)
    text = re.sub(r"Abdul Raqeeb Khatri stopped transcription", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def raw_speech() -> str:
    lines = RAW.read_text(encoding="utf-8").splitlines()[4:]
    text = " ".join(lines)
    text = re.sub(
        r"\[\d{2}:\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}:\d{2}\.\d{3}\]\s*",
        "",
        text,
    )
    return re.sub(r"\s+", " ", text).strip()


def cleaned_speech() -> str:
    lines = CLEAN.read_text(encoding="utf-8").splitlines()
    kept = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("**Source:") or line.startswith("**Recording duration:") or line.startswith("**Speaker:"):
            line = re.sub(r"^\*\*Speaker:\*\*\s*", "", line)
            if line.startswith("**"):
                continue
        line = re.sub(r"\*\*", "", line)
        line = line.replace("`", "")
        line = re.sub(r"\[unclear\s+\d{2}:\d{2}:\d{2}\]", "unclear", line)
        kept.append(line)
    return re.sub(r"\s+", " ", " ".join(kept)).strip()


def srt_speech() -> str:
    kept = []
    for line in SRT.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.isdigit() or " --> " in stripped:
            continue
        kept.append(stripped)
    return re.sub(r"\s+", " ", " ".join(kept)).strip()


def tokens(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text)


def levenshtein(ref: list[str], hyp: list[str]) -> dict:
    rows, cols = len(ref) + 1, len(hyp) + 1
    dp = np.empty((rows, cols), dtype=np.int16)
    dp[:, 0] = np.arange(rows)
    dp[0, :] = np.arange(cols)
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(
                int(dp[i - 1, j]) + 1,
                int(dp[i, j - 1]) + 1,
                int(dp[i - 1, j - 1]) + cost,
            )
    i, j = len(ref), len(hyp)
    matches = substitutions = deletions = insertions = 0
    examples = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i, j] == dp[i - 1, j - 1]:
            matches += 1
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + 1:
            substitutions += 1
            if len(examples) < 100:
                examples.append({"type": "substitution", "teams": ref[i - 1], "ours": hyp[j - 1]})
            i -= 1
            j -= 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            deletions += 1
            if len(examples) < 100:
                examples.append({"type": "missing_from_ours", "teams": ref[i - 1], "ours": ""})
            i -= 1
        else:
            insertions += 1
            if len(examples) < 100:
                examples.append({"type": "extra_in_ours", "teams": "", "ours": hyp[j - 1]})
            j -= 1
    errors = substitutions + deletions + insertions
    return {
        "reference_words": len(ref),
        "comparison_words": len(hyp),
        "matches": matches,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "errors": errors,
        "wer": errors / len(ref),
        "word_accuracy_score": max(0.0, 100.0 * (1.0 - errors / len(ref))),
        "sequence_match_ratio": 100.0 * SequenceMatcher(None, ref, hyp, autojunk=False).ratio(),
        "reverse_order_examples": examples,
    }


def main() -> None:
    reference_text = teams_speech()
    raw_text = raw_speech()
    srt_text = srt_speech()
    clean_text = cleaned_speech()
    reference = tokens(reference_text)
    raw = tokens(raw_text)
    srt = tokens(srt_text)
    clean = tokens(clean_text)
    result = {
        "method": "case-and-punctuation-insensitive word-level Levenshtein distance; Teams speech is the reference",
        "teams": {"words": len(reference)},
        "raw": levenshtein(reference, raw),
        "corrected_srt": levenshtein(reference, srt),
        "cleaned": levenshtein(reference, clean),
        "texts": {
            "teams": reference_text,
            "raw": raw_text,
            "corrected_srt": srt_text,
            "cleaned": clean_text,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k != "texts"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
