"""A live countdown for lerobot-record: which phase it is in (recording or reset), which episode, seconds left.

    run_with_timer(command, episode_s=20, reset_s=15)     # used by record.py

lerobot-record logs a line when each phase starts ("Recording episode 3", "Reset the environment",
"Re-record episode", "Stop recording"). This runs lerobot-record, passes its output through to the terminal,
watches for those lines and shows the countdown twice:
  - in the terminal: a status line under the log, updated every second;
  - in a small window that stays on top, in large letters (green = recording, orange = reset), readable
    from the robot. No window when there is no screen (plain SSH): the terminal line only.
The arrow keys still go to lerobot-record (it listens to the keyboard itself); an early end (right arrow)
simply starts the next phase sooner, and the countdown follows.
"""
import os
import re
import signal
import subprocess
import sys
import threading
import time

PHASES = [  # (pattern in lerobot-record's log, phase name, colour)
    (re.compile(r"Recording episode (\d+)"), "RECORDING", "#1b8a3a"),
    (re.compile(r"Reset the environment"), "RESET", "#d9822b"),
    (re.compile(r"Re-record episode"), "RE-RECORD", "#b03030"),
    (re.compile(r"Stop recording"), "SAVING", "#555555"),
]


class Status:
    """What the countdown shows; written by the log reader, read by the displays."""

    def __init__(self, episode_s, reset_s, last_episode=None):
        self.lengths = {"RECORDING": episode_s, "RESET": reset_s}
        self.last_episode = last_episode       # numbered from 1, as shown
        self.phase, self.colour, self.episode, self.started = "STARTING", "#555555", None, time.monotonic()
        self.done = False

    def update(self, line):
        for pattern, phase, colour in PHASES:
            match = pattern.search(line)
            if match:
                self.phase, self.colour, self.started = phase, colour, time.monotonic()
                if phase == "RECORDING":
                    self.episode = int(match.group(1))
                return True
        return False

    def label(self):
        """Episode number from 1 (lerobot counts from 0), e.g. '4 of 50'."""
        return f"{self.episode + 1}" + (f" of {self.last_episode}" if self.last_episode else "")

    def seconds_left(self):
        length = self.lengths.get(self.phase)
        return None if length is None else max(0, length - (time.monotonic() - self.started))

    def text(self):
        episode = "" if self.episode is None else f"episode {self.label()}  "
        left = self.seconds_left()
        hint = {"RECORDING": "pick, lift, hold still", "RESET": "move the cube, leader back to the home pose",
                "RE-RECORD": "this episode is recorded again", "SAVING": "wait until it is saved",
                "STARTING": "connecting the arms and cameras"}[self.phase]
        return f"{self.phase}  {episode}{'' if left is None else f'{left:4.0f} s left'}  ({hint})"


def read_log(process, status):
    """Pass lerobot-record's output through and follow its phases."""
    for line in process.stdout:
        sys.stdout.write("\r\033[K" + line)          # clear the status line, then the log line
        if status.update(line):
            sys.stdout.write("\n")
        sys.stdout.flush()
    status.done = True


def terminal_status(status):
    while not status.done:
        sys.stdout.write("\r\033[K>>> " + status.text())
        sys.stdout.flush()
        time.sleep(1.0)
    sys.stdout.write("\r\033[K\n")


def window_status(status):
    """The large window, in the main thread (Tk needs it). Returns False when there is no screen."""
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception:
        return False
    root.title("Recording timer")
    root.attributes("-topmost", True)
    phase = tk.Label(root, font=("Helvetica", 40, "bold"), fg="white", padx=30, pady=10)
    count = tk.Label(root, font=("Helvetica", 90, "bold"), fg="white", padx=30)
    hint = tk.Label(root, font=("Helvetica", 18), fg="white", padx=30, pady=10)
    for label in (phase, count, hint):
        label.pack(fill="x")

    def refresh():
        if status.done:
            root.destroy()
            return
        left = status.seconds_left()
        episode = "" if status.episode is None else f"  episode {status.label()}"
        phase.config(text=status.phase + episode)
        count.config(text="" if left is None else f"{left:.0f} s")
        hint.config(text=status.text().split("(", 1)[1].rstrip(")"))
        for label in (phase, count, hint):
            label.config(bg=status.colour)
        root.configure(bg=status.colour)
        root.after(200, refresh)

    refresh()
    root.mainloop()
    return True


def run_with_timer(command, episode_s, reset_s, last_episode=None, window=True):
    """Run lerobot-record with the countdown; returns its exit code."""
    status = Status(episode_s, reset_s, last_episode)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                               env=dict(os.environ, PYTHONUNBUFFERED="1"))
    threading.Thread(target=read_log, args=(process, status), daemon=True).start()
    threading.Thread(target=terminal_status, args=(status,), daemon=True).start()
    try:
        if not (window and os.environ.get("DISPLAY") and window_status(status)):
            process.wait()
        return process.wait()
    except KeyboardInterrupt:          # Ctrl+C: let lerobot-record stop and save as it does on its own
        process.send_signal(signal.SIGINT)
        return process.wait()
