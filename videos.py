"""Lightweight helpers for finding videos (kept free of heavy ML imports so the GUI starts fast)."""
from __future__ import annotations

from pathlib import Path

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".avi", ".wmv", ".webm", ".m4v", ".flv", ".mpg", ".mpeg", ".ts",
}


def find_videos(folder: Path) -> list[Path]:
    """All videos under folder, including subfolders, skipping hidden folders like .venv."""
    videos = []
    for path in folder.rglob("*"):
        if any(part.startswith(".") for part in path.relative_to(folder).parts[:-1]):
            continue
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(path)
    return sorted(videos, key=lambda p: str(p).lower())


def srt_path_for(video: Path) -> Path:
    return video.with_suffix(".srt")
