"""Unit tests for the pure helpers in engine.py and videos.py.

torch and faster_whisper are replaced with stubs so the tests run without a GPU stack
(only numpy is needed). The models themselves are never loaded.
"""
from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _stub(name: str, **attrs) -> None:
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


_stub("torch", cuda=types.SimpleNamespace(is_available=lambda: False))
_stub("faster_whisper", WhisperModel=object, decode_audio=lambda *a, **k: None)

import engine  # noqa: E402
from engine import Segment, Word  # noqa: E402
from videos import find_videos, srt_path_for  # noqa: E402


def seg(start, end, text, logprob=-0.2, compression=1.5, words=None):
    return Segment(start, end, text, logprob, compression, 0.01, words or [])


def words_from(text, start=0.0, step=0.5):
    out = []
    t = start
    for token in text.split():
        out.append(Word(t, t + step, " " + token))
        t += step
    return out


# ------------------------------------------------------------------ suspicious spans
def test_healthy_segments_are_not_flagged():
    segments = [seg(0, 3, "Open the settings page."), seg(3, 6, "Then choose a user.")]
    assert engine.find_suspicious_spans(segments) == []


def test_low_logprob_and_high_compression_are_flagged():
    segments = [seg(0, 3, "fine"), seg(3, 6, "mumble", logprob=-0.9),
                seg(6, 9, "fine again"), seg(9, 12, "x", compression=2.8)]
    assert engine.find_suspicious_spans(segments) == [(1, 1), (3, 3)]


def test_repeated_text_and_adjacent_duplicates_are_flagged():
    segments = [seg(0, 2, "Thank you."), seg(2, 4, "Thank you."), seg(4, 8, "Next step.")]
    assert engine.find_suspicious_spans(segments) == [(0, 1)]
    looping = [seg(0, 5, "go to the menu go to the menu go to the menu")]
    assert engine.find_suspicious_spans(looping) == [(0, 0)]


def test_three_collapsed_one_second_segments_form_a_span():
    segments = [seg(0, 4, "Intro."), seg(4, 5, "a"), seg(5, 6, "b"), seg(6, 7, "c"),
                seg(7, 11, "Outro.")]
    assert engine.find_suspicious_spans(segments) == [(1, 3)]
    two_only = [seg(0, 4, "Intro."), seg(4, 5, "a"), seg(5, 6, "b"), seg(6, 10, "Outro.")]
    assert engine.find_suspicious_spans(two_only) == []


def test_span_score_prefers_clean_redecode():
    hallucinated = [seg(0, 1, "Thank you.", -0.5), seg(1, 2, "Thank you.", -0.5),
                    seg(2, 3, "Thank you.", -0.5)]
    clean = [seg(0, 3, "Select the role and save the changes.", -0.3)]
    assert engine.span_score(clean) > engine.span_score(hallucinated)
    assert engine.span_score([]) == -10.0


# ------------------------------------------------------------------ cue building
def test_split_long_segments_cuts_at_sentence_end():
    text = "First sentence here. Second one follows"
    original = seg(0, 3, text, words=words_from(text))
    pieces = engine.split_long_segments([original])
    assert [p.text for p in pieces] == ["First sentence here.", "Second one follows"]


def test_split_long_segments_enforces_hard_limits():
    text = " ".join(["word"] * 40)  # 20 s of speech, no punctuation
    pieces = engine.split_long_segments([seg(0, 20, text, words=words_from(text))])
    assert all(p.end - p.start <= engine.MAX_CUE_SECONDS for p in pieces)
    assert all(len(p.text) <= engine.MAX_CUE_CHARS for p in pieces)


def test_drop_minor_speakers_removes_tiny_share():
    turns = [(0, 50, "A"), (50, 95, "B"), (95, 97, "C")]
    assert {label for *_, label in engine.drop_minor_speakers(turns)} == {"A", "B"}


def test_assign_speakers_ignores_short_flicker_and_renames():
    text = "hello there and welcome"
    segment = seg(0, 2, text, words=words_from(text))
    # B only overlaps one word for 0.5 s, below MIN_SPLIT_SECONDS
    turns = [(0, 0.5, "SPK_07"), (0.5, 1.0, "SPK_02"), (1.0, 2.0, "SPK_07")]
    assert engine.assign_speakers([segment], turns) == 1
    assert {w.speaker for w in segment.words} == {"Speaker 1"}


def test_build_cues_prefixes_speakers():
    text = "yes please go ahead"
    words = words_from(text)
    for w in words[:2]:
        w.speaker = "Speaker 1"
    for w in words[2:]:
        w.speaker = "Speaker 2"
    cues = engine.build_cues([seg(0, 2, text, words=words)], with_speakers=True)
    assert [c[2] for c in cues] == ["Speaker 1: yes please", "Speaker 2: go ahead"]


def test_srt_is_written_atomically(tmp_path):
    target = tmp_path / "clip.srt"
    engine.write_srt_atomically([(0.0, 1.25, "Hi"), (3661.5, 3662.0, "Bye")], target)
    assert target.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,250\nHi\n\n"
        "2\n01:01:01,500 --> 01:01:02,000\nBye\n")


# ------------------------------------------------------------------ discovery
def test_find_videos_skips_hidden_folders(tmp_path):
    (tmp_path / "a.MP4").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.mkv").write_bytes(b"")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "c.mp4").write_bytes(b"")
    found = [p.relative_to(tmp_path).as_posix() for p in find_videos(tmp_path)]
    assert found == ["a.MP4", "sub/b.mkv"]
    assert srt_path_for(tmp_path / "a.MP4").name == "a.srt"
