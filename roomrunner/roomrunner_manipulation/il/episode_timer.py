"""A live countdown for lerobot-record: which phase it is in (recording or reset), which episode, seconds left.

    run_with_timer(command, episode_s=20, reset_s=15)     # used by record.py

lerobot-record logs a line when each phase starts ("Recording episode 3", "Reset the environment",
"Re-record episode", "Stop recording"). This runs lerobot-record, passes its output through to the terminal,
watches for those lines and shows the countdown twice:
  - in the terminal: a status line under the log, updated every second;
  - in a small window that stays on top in the bottom right corner (green = recording, orange = reset). No window when there is no screen (plain SSH): the terminal line only.
The arrow keys still go to lerobot-record (it listens to the keyboard itself). Their effect is shown as a
message for a few seconds (yellow bar in the window, a *** line in the terminal): right arrow = episode ended
early, left arrow = episode cancelled and recorded again, Esc = stopping; and "SAVED" when an episode is kept,
with the number saved in this session.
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
KEYS = [  # (pattern lerobot-record prints when a key is pressed, message shown), {episode}: the episode shown
    (re.compile(r"Right arrow key pressed"), "NEXT: episode {episode} ended early (right arrow)"),
    (re.compile(r"Left arrow key pressed"), "CANCELLED: episode {episode} will be recorded again (left arrow)"),
    (re.compile(r"Escape key pressed"), "STOP: saving and stopping (Esc)"),
]
MESSAGE_S = 6.0      # how long a key message stays in the window


class Status:
    """What the countdown shows; written by the log reader, read by the displays."""

    def __init__(self, episode_s, reset_s, last_episode=None, spots=None):
        self.lengths = {"RECORDING": episode_s, "RESET": reset_s}
        self.last_episode = last_episode       # numbered from 1, as shown
        self.spots = spots or []               # where to put the cube, one per episode of this session
        self.first = None                      # lerobot's index of this session's first episode
        self.phase, self.colour, self.episode, self.started = "STARTING", "#555555", None, time.monotonic()
        self.done = False
        self.saved = 0                # episodes kept in this session
        self.cancelled = False        # left arrow in this episode: it is recorded again, not kept
        self.message, self.message_time = "", 0.0

    def say(self, message):
        """Remember a message for the window; returns it for the terminal."""
        self.message, self.message_time = message, time.monotonic()
        return message

    def update(self, line):
        """Follow one log line; returns the messages to print in the terminal."""
        for pattern, message in KEYS:
            if pattern.search(line):
                if "Left arrow" in pattern.pattern:
                    self.cancelled = True
                return [self.say(message.format(episode=self.label() if self.episode is not None else "?"))]
        for pattern, phase, colour in PHASES:
            match = pattern.search(line)
            if not match:
                continue
            messages = []
            if phase == "RECORDING" and self.phase == "RESET" and not self.cancelled:
                messages.append(self.keep())      # the episode before this one was kept
            if phase == "SAVING" and not self.cancelled and (
                    self.phase == "RESET" or (self.phase == "RECORDING" and time.monotonic() - self.started > 1.0)):
                messages.append(self.keep())      # Esc keeps the episode it stops in (not one with no frames yet)
            if phase == "RECORDING":
                self.episode, self.cancelled = int(match.group(1)), False
                if self.first is None:
                    self.first = self.episode
            self.phase, self.colour, self.started = phase, colour, time.monotonic()
            return messages + [f"{phase}" + ("" if self.episode is None else f": episode {self.label()}")]
        return []

    def keep(self):
        self.saved += 1
        return self.say(f"SAVED: episode {self.label()} ({self.saved} saved this session)")

    def current_message(self):
        return self.message if time.monotonic() - self.message_time < MESSAGE_S else ""

    def label(self):
        """Episode number from 1 (lerobot counts from 0), e.g. '4 of 50'."""
        return f"{self.episode + 1}" + (f" of {self.last_episode}" if self.last_episode else "")

    def next_spot(self):
        """Where the cube goes for the coming episode (shown before the first one and during each reset)."""
        if not self.spots:
            return None
        k = 0 if self.first is None else self.episode - self.first + (0 if self.cancelled else 1)
        return self.spots[k] if k < len(self.spots) else None

    def seconds_left(self):
        length = self.lengths.get(self.phase)
        return None if length is None else max(0, length - (time.monotonic() - self.started))

    def text(self):
        episode = "" if self.episode is None else f"episode {self.label()}  "
        left = self.seconds_left()
        spot = self.next_spot()
        move = f"cube {spot}, leader to the home pose" if spot else "move the cube, leader back to the home pose"
        hint = {"RECORDING": "pick, lift, hold still", "RESET": move,
                "RE-RECORD": "this episode is recorded again", "SAVING": "wait until it is saved",
                "STARTING": f"connecting; first cube {spot}" if spot else "connecting the arms and cameras"}[self.phase]
        return f"{self.phase}  {episode}{'' if left is None else f'{left:4.0f} s left'}  ({hint})"


def read_log(process, status):
    """Pass lerobot-record's output through and follow its phases."""
    for line in process.stdout:
        sys.stdout.write("\r\033[K" + line)          # clear the status line, then the log line
        for message in status.update(line):
            sys.stdout.write(f"*** {message} ***\n")
        sys.stdout.flush()
    status.done = True


def end_with(process, status, grace_s=3.0):
    """Stop the displays when lerobot-record exits, even if its output pipe stays open: the Rerun viewer it
    starts inherits the pipe and keeps running, so the log reader alone never sees the end."""
    process.wait()
    time.sleep(grace_s)            # let the last log lines arrive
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
    phase = tk.Label(root, font=("Helvetica", 14, "bold"), fg="white", padx=10, pady=2)
    count = tk.Label(root, font=("Helvetica", 34, "bold"), fg="white", padx=10)
    hint = tk.Label(root, font=("Helvetica", 9), fg="white", padx=10, pady=2, wraplength=260)
    event = tk.Label(root, font=("Helvetica", 10, "bold"), fg="black", bg="#ffe066", padx=10, pady=3, wraplength=260)
    saved = tk.Label(root, font=("Helvetica", 9), fg="white", padx=10, pady=2)
    for label in (phase, count, hint, event, saved):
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
        event.config(text=status.current_message() or " ")
        saved.config(text=f"saved this session: {status.saved}")
        for label in (phase, count, hint, saved):
            label.config(bg=status.colour)
        root.configure(bg=status.colour)
        root.after(200, refresh)

    width, height = 280, 175                 # small, in the bottom right corner, clear of the camera window
    x, y = root.winfo_screenwidth() - width - 15, root.winfo_screenheight() - height - 60
    root.geometry(f"{width}x{height}+{x}+{y}")
    refresh()
    root.mainloop()
    return True


def run_with_timer(command, episode_s, reset_s, last_episode=None, spots=None, window=True):
    """Run lerobot-record with the countdown; returns its exit code."""
    status = Status(episode_s, reset_s, last_episode, spots)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                               env=dict(os.environ, PYTHONUNBUFFERED="1"))
    threading.Thread(target=read_log, args=(process, status), daemon=True).start()
    threading.Thread(target=end_with, args=(process, status), daemon=True).start()
    threading.Thread(target=terminal_status, args=(status,), daemon=True).start()
    try:
        if not (window and os.environ.get("DISPLAY") and window_status(status)):
            process.wait()
        return process.wait()
    except KeyboardInterrupt:          # Ctrl+C: let lerobot-record stop and save as it does on its own
        process.send_signal(signal.SIGINT)
        return process.wait()
