"""Video Transcriber GUI: scan a folder, queue its videos, write "<video>.srt" next to each."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, simpledialog, ttk

SETTINGS_FILE = Path(os.environ.get("APPDATA", Path.home())) / "VideoTranscriber" / "settings.json"
DEFAULT_FOLDER = Path.home() / "Documents" / "Transcription Test"
SPEAKER_CHOICES = ["Auto"] + [str(n) for n in range(1, 11)]


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(data: dict) -> None:
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.events: queue.Queue = queue.Queue()
        self.pending: list[Path] = []        # queue order
        self.completed: set[Path] = set()
        self.current: Path | None = None
        self.worker: threading.Thread | None = None
        self.stop_after_current = threading.Event()
        self.cancel_current = threading.Event()
        self.pipeline = None
        self.video_started = 0.0

        saved = load_settings()
        self.folder = tk.StringVar(value=saved.get("folder", str(DEFAULT_FOLDER)))
        self.vocabulary = tk.StringVar(value=saved.get("vocabulary", ""))
        self.speakers = tk.StringVar(value=saved.get("speakers", "Auto"))
        self.identify_speakers = tk.BooleanVar(value=saved.get("identify_speakers", True))

        root.title("Video Transcriber")
        root.geometry("1100x760")
        root.minsize(900, 600)
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(100, self._drain_events)
        root.after(300, self._refresh_token_label)
        if Path(self.folder.get()).is_dir():
            root.after(200, self.scan)

    # ------------------------------------------------------------------ layout
    def _build(self):
        pad = {"padx": 8, "pady": 4}
        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)
        ttk.Label(top, text="Video folder:").pack(side="left")
        ttk.Entry(top, textvariable=self.folder).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(top, text="Browse...", command=self.browse).pack(side="left")
        ttk.Button(top, text="Scan", command=self.scan).pack(side="left", padx=(6, 0))

        options = ttk.LabelFrame(self.root, text="Options")
        options.pack(fill="x", **pad)
        ttk.Label(options, text="Custom terms:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(options, textvariable=self.vocabulary).grid(row=0, column=1, columnspan=5,
                                                             sticky="ew", padx=6, pady=4)
        ttk.Label(options, text="e.g. User Master, Twilio, TOTP, Override Overdraft Limit",
                  foreground="gray").grid(row=1, column=1, columnspan=5, sticky="w", padx=6)
        ttk.Checkbutton(options, text="Identify speakers", variable=self.identify_speakers) \
            .grid(row=2, column=0, sticky="w", padx=6, pady=4)
        ttk.Label(options, text="Number of speakers:").grid(row=2, column=1, sticky="e")
        ttk.Combobox(options, textvariable=self.speakers, values=SPEAKER_CHOICES, width=6,
                     state="readonly").grid(row=2, column=2, sticky="w", padx=6)
        ttk.Button(options, text="Hugging Face token...", command=self.set_token) \
            .grid(row=2, column=3, padx=6)
        self.token_label = ttk.Label(options, text="")
        self.token_label.grid(row=2, column=4, sticky="w")
        options.columnconfigure(5, weight=1)

        lists = ttk.PanedWindow(self.root, orient="horizontal")
        lists.pack(fill="both", expand=True, **pad)

        queue_frame = ttk.LabelFrame(lists, text="Queue")
        self.queue_tree = self._tree(queue_frame, ("video", "folder", "status"),
                                     ("Video", "Folder", "Status"), (260, 180, 110))
        q_buttons = ttk.Frame(queue_frame)
        q_buttons.pack(fill="x", pady=4)
        self.start_button = ttk.Button(q_buttons, text="Start", command=self.start)
        self.start_button.pack(side="left", padx=4)
        self.stop_button = ttk.Button(q_buttons, text="Stop after current", command=self.stop,
                                      state="disabled")
        self.stop_button.pack(side="left", padx=4)
        self.cancel_button = ttk.Button(q_buttons, text="Cancel current", command=self.cancel,
                                        state="disabled")
        self.cancel_button.pack(side="left", padx=4)
        ttk.Button(q_buttons, text="Remove selected", command=self.remove_selected) \
            .pack(side="right", padx=4)
        lists.add(queue_frame, weight=1)

        done_frame = ttk.LabelFrame(lists, text="Completed")
        self.done_tree = self._tree(done_frame, ("video", "result", "speakers", "time"),
                                    ("Video", "Result", "Speakers", "Time"), (240, 170, 70, 70))
        d_buttons = ttk.Frame(done_frame)
        d_buttons.pack(fill="x", pady=4)
        ttk.Button(d_buttons, text="Redo selected", command=self.redo_selected) \
            .pack(side="left", padx=4)
        ttk.Button(d_buttons, text="Open SRT", command=self.open_srt).pack(side="left", padx=4)
        ttk.Button(d_buttons, text="Show in folder", command=self.show_in_folder) \
            .pack(side="left", padx=4)
        lists.add(done_frame, weight=1)

        status = ttk.LabelFrame(self.root, text="Current video")
        status.pack(fill="x", **pad)
        self.current_label = ttk.Label(status, text="Idle")
        self.current_label.pack(anchor="w", padx=6, pady=(4, 0))
        self.progress = ttk.Progressbar(status, maximum=1000, mode="determinate")
        self.progress.pack(fill="x", padx=6, pady=4)
        row = ttk.Frame(status)
        row.pack(fill="x", padx=6, pady=(0, 4))
        self.stage_label = ttk.Label(row, text="")
        self.stage_label.pack(side="left")
        self.overall_label = ttk.Label(row, text="")
        self.overall_label.pack(side="right")

        self.log_box = scrolledtext.ScrolledText(self.root, height=7, state="disabled",
                                                 font=("Consolas", 9))
        self.log_box.pack(fill="x", **pad)

    def _tree(self, parent, columns, headings, widths):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=columns, show="headings", selectmode="extended")
        for column, heading, width in zip(columns, headings, widths):
            tree.heading(column, text=heading)
            tree.column(column, width=width, anchor="w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        return tree

    # ----------------------------------------------------------------- actions
    def browse(self):
        chosen = filedialog.askdirectory(initialdir=self.folder.get() or str(Path.home()))
        if chosen:
            self.folder.set(str(Path(chosen)))
            self.scan()

    def scan(self):
        from videos import find_videos, srt_path_for

        folder = Path(self.folder.get())
        if not folder.is_dir():
            messagebox.showerror("Video Transcriber", f"Folder not found:\n{folder}")
            return
        self._persist()
        found = find_videos(folder)
        added = existing = 0
        for video in found:
            if video == self.current or video in self.pending or video in self.completed:
                continue
            if srt_path_for(video).exists():
                self._add_completed(video, "Existing SRT (skipped)", "", "")
                existing += 1
            else:
                self.pending.append(video)
                self.queue_tree.insert("", "end", iid=str(video),
                                       values=(video.name, self._relative(video), "Waiting"))
                added += 1
        self.log(f"Scanned {folder}: {len(found)} video(s), {added} queued, "
                 f"{existing} already had an SRT.")
        self._update_overall()

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        if not self.pending:
            messagebox.showinfo("Video Transcriber", "The queue is empty.")
            return
        if self.identify_speakers.get() and not self._has_token():
            messagebox.showwarning(
                "Video Transcriber",
                "Speaker identification needs a free Hugging Face token.\n\n"
                "Click 'Hugging Face token...', or untick 'Identify speakers'.")
            return
        self._persist()
        self.stop_after_current.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.cancel_button.configure(state="normal")
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_after_current.set()
        self.log("Will stop after the current video.")

    def cancel(self):
        if self.current:
            self.cancel_current.set()
            self.stop_after_current.set()
            self.log("Cancelling current video...")

    def remove_selected(self):
        for iid in self.queue_tree.selection():
            video = Path(iid)
            if video in self.pending:
                self.pending.remove(video)
                self.queue_tree.delete(iid)
        self._update_overall()

    def redo_selected(self):
        for iid in self.done_tree.selection():
            video = Path(iid)
            self.completed.discard(video)
            self.done_tree.delete(iid)
            self.pending.append(video)
            self.queue_tree.insert("", "end", iid=str(video),
                                   values=(video.name, self._relative(video), "Waiting (redo)"))
        self._update_overall()

    def open_srt(self):
        from videos import srt_path_for

        for iid in self.done_tree.selection()[:1]:
            srt = srt_path_for(Path(iid))
            if srt.exists():
                os.startfile(srt)

    def show_in_folder(self):
        for iid in self.done_tree.selection()[:1]:
            subprocess.Popen(["explorer", "/select,", str(Path(iid))])

    def set_token(self):
        token = simpledialog.askstring(
            "Hugging Face token",
            "Paste your Hugging Face access token (read access is enough).\n"
            "It is stored by Hugging Face in your user profile, not in this app or the video folder.",
            show="*", parent=self.root)
        if not token:
            return
        try:
            from huggingface_hub import login

            login(token=token.strip(), add_to_git_credential=False)
        except Exception as exc:
            messagebox.showerror("Video Transcriber", f"Token not accepted:\n{exc}")
            return
        self.log("Hugging Face token saved.")
        self._refresh_token_label()

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("Video Transcriber",
                                       "A video is being processed. Quit anyway?\n"
                                       "(No partial SRT will be left behind.)"):
                return
        self._persist()
        self.root.destroy()

    # ------------------------------------------------------------------ worker
    def _work(self):
        from engine import Cancelled, Pipeline, Settings

        try:
            if self.pipeline is None:
                self.pipeline = Pipeline(lambda message: self.events.put(("log", message)))
            while self.pending and not self.stop_after_current.is_set():
                video = self.pending.pop(0)
                self.events.put(("begin", video))
                settings = Settings(
                    vocabulary=self.vocabulary.get(),
                    identify_speakers=self.identify_speakers.get(),
                    num_speakers=None if self.speakers.get() == "Auto" else int(self.speakers.get()),
                )
                started = time.time()
                try:
                    result = self.pipeline.process(
                        video, settings,
                        progress=lambda f, stage: self.events.put(("progress", f, stage)),
                        cancel=self.cancel_current.is_set)
                    summary = f"Done on {result.device.split(' ')[0]}"
                    if result.repaired_spans:
                        summary += f", {result.repaired_spans} fixed"
                    self.events.put(("finish", video, summary,
                                     str(result.speakers or "-"), time.time() - started))
                except Cancelled:
                    self.events.put(("cancelled", video))
                except Exception as exc:
                    self.events.put(("log", f"ERROR on {video.name}: {type(exc).__name__}: {exc}"))
                    self.events.put(("finish", video, f"Failed: {exc}"[:80], "-",
                                     time.time() - started))
                finally:
                    self.cancel_current.clear()
        except Exception as exc:
            self.events.put(("log", f"ERROR: {type(exc).__name__}: {exc}"))
        finally:
            self.events.put(("idle",))

    def _drain_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "log":
                    self.log(event[1])
                elif kind == "begin":
                    self.current = event[1]
                    self.video_started = time.time()
                    self.queue_tree.set(str(self.current), "status", "Processing")
                    self.current_label.configure(text=f"Now processing: {self.current.name}")
                    self.progress["value"] = 0
                    self.log(f"Started {self.current.name}")
                elif kind == "progress":
                    _, fraction, stage = event
                    self.progress["value"] = int(fraction * 1000)
                    elapsed = time.time() - self.video_started
                    self.stage_label.configure(
                        text=f"{stage} - {fraction * 100:.0f}% - elapsed {_duration(elapsed)}")
                elif kind == "finish":
                    _, video, summary, speakers, seconds = event
                    self._remove_from_queue_tree(video)
                    self._add_completed(video, summary, speakers, _duration(seconds))
                    self.current = None
                    self.log(f"Finished {video.name}: {summary} ({_duration(seconds)})")
                elif kind == "cancelled":
                    video = event[1]
                    self.pending.insert(0, video)
                    self.queue_tree.set(str(video), "status", "Waiting (cancelled)")
                    self.current = None
                    self.log(f"Cancelled {video.name}; no SRT written.")
                elif kind == "idle":
                    self.current = None
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.cancel_button.configure(state="disabled")
                    self.current_label.configure(text="Idle")
                    self.stage_label.configure(text="")
                    self.progress["value"] = 0
                self._update_overall()
        except queue.Empty:
            pass
        self.root.after(100, self._drain_events)

    # ----------------------------------------------------------------- helpers
    def _add_completed(self, video: Path, result: str, speakers: str, seconds: str):
        self.completed.add(video)
        if self.done_tree.exists(str(video)):
            self.done_tree.delete(str(video))
        self.done_tree.insert("", 0, iid=str(video), values=(video.name, result, speakers, seconds))

    def _remove_from_queue_tree(self, video: Path):
        if self.queue_tree.exists(str(video)):
            self.queue_tree.delete(str(video))

    def _relative(self, video: Path) -> str:
        try:
            parent = video.parent.relative_to(Path(self.folder.get()))
            return "." if str(parent) == "." else str(parent)
        except ValueError:
            return str(video.parent)

    def _update_overall(self):
        remaining = len(self.pending) + (1 if self.current else 0)
        self.overall_label.configure(text=f"Queue: {remaining} remaining | "
                                          f"Completed: {len(self.completed)}")

    def _has_token(self) -> bool:
        try:
            from huggingface_hub import get_token

            return bool(get_token())
        except Exception:
            return False

    def _refresh_token_label(self):
        if self._has_token():
            self.token_label.configure(text="Token saved", foreground="green")
        else:
            self.token_label.configure(text="No token (needed for speakers)", foreground="red")

    def _persist(self):
        save_settings({
            "folder": self.folder.get(),
            "vocabulary": self.vocabulary.get(),
            "speakers": self.speakers.get(),
            "identify_speakers": self.identify_speakers.get(),
        })

    def log(self, message: str):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"{time.strftime('%H:%M:%S')}  {message}\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")


def _duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
