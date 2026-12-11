"""Live servo voltage and temperature of the LeKiwi (arm ids 1-6, wheels 7-9), refreshed once a second, logged to
~/roomrunner_data/voltage_<time>.csv. Q or Ctrl+C stops it.

The motor bus allows one program at a time: run this only while robot_node / lerobot-rollout are stopped (it
checks and refuses otherwise). Mixed packets from two programs cause the "no status packet" errors.

    python3 experiments/voltage_view.py [--port /dev/serial/by-id/...]

Below 11.0 V the arm loses torque under load and servos stop answering (we saw it at ~9 V).
"""
import argparse
import csv
import curses
import os
import subprocess
import time
from pathlib import Path

import scservo_sdk as scs

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79017378-if00"
BAUDRATE = 1_000_000
ADDR_VOLTAGE, ADDR_TEMPERATURE = 62, 63      # Present_Voltage (0.1 V), Present_Temperature (deg C)
NAMES = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex", 4: "wrist_flex", 5: "wrist_roll", 6: "gripper",
         7: "wheel_left", 8: "wheel_back", 9: "wheel_right"}
LOW, CRITICAL = 11.5, 11.0                   # V


def port_in_use(port):
    """True when another program has the motor board's serial port open."""
    real = os.path.realpath(port)
    result = subprocess.run(["fuser", real], capture_output=True, text=True)
    return bool(result.stdout.strip())


def read_all(port, packet):
    rows = {}
    for servo_id in NAMES:
        volts, comm, _ = packet.read1ByteTxRx(port, servo_id, ADDR_VOLTAGE)
        temp, comm2, _ = packet.read1ByteTxRx(port, servo_id, ADDR_TEMPERATURE)
        rows[servo_id] = (volts / 10 if comm == scs.COMM_SUCCESS else None,
                          temp if comm2 == scs.COMM_SUCCESS else None)
    return rows


def draw(screen, rows, history, started):
    screen.erase()
    screen.addstr(0, 0, f"LeKiwi servo voltage  ({time.strftime('%H:%M:%S')}, {time.time() - started:.0f} s)   Q to quit",
                  curses.A_BOLD)
    seen = [v for v, _ in rows.values() if v is not None]
    for line, (servo_id, (volts, temp)) in enumerate(rows.items(), start=2):
        if volts is None:
            text, colour = f"{servo_id}  {NAMES[servo_id]:14s}  no reply", 3
        else:
            colour = 1 if volts >= LOW else 2 if volts >= CRITICAL else 3
            bar = "#" * max(0, int((volts - 9.0) * 8))
            text = f"{servo_id}  {NAMES[servo_id]:14s}  {volts:5.1f} V  {temp if temp is not None else '--':>3} C  {bar}"
        screen.addstr(line, 0, text, curses.color_pair(colour))
    row = len(rows) + 3
    if seen:
        low_seen = min(v for v in history if v is not None) if history else min(seen)
        status = "OK" if min(seen) >= LOW else "LOW: charge soon" if min(seen) >= CRITICAL else "CRITICAL: arm will drop out"
        colour = 1 if min(seen) >= LOW else 2 if min(seen) >= CRITICAL else 3
        screen.addstr(row, 0, f"now min {min(seen):.1f} V, max {max(seen):.1f} V; lowest this session {low_seen:.1f} V",
                      curses.A_BOLD)
        screen.addstr(row + 1, 0, status, curses.color_pair(colour) | curses.A_BOLD)
    else:
        screen.addstr(row, 0, "no servo answers: is the robot powered?", curses.color_pair(3) | curses.A_BOLD)
    screen.refresh()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=PORT)
    args = parser.parse_args()
    if port_in_use(args.port):
        raise SystemExit("The motor bus is in use (robot_node or lerobot-rollout is running). Stop it first: "
                         "two programs on the bus cause servo errors.")
    port = scs.PortHandler(args.port)
    if not port.openPort():
        raise SystemExit(f"cannot open {args.port}")
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)
    log = Path.home() / "roomrunner_data" / f"voltage_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    history, started = [], time.time()

    def loop(screen):
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_GREEN, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_RED, -1)
        screen.nodelay(True)
        with open(log, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time"] + [f"v{i}" for i in NAMES] + [f"t{i}" for i in NAMES])
            while True:
                rows = read_all(port, packet)
                history.extend(v for v, _ in rows.values())
                writer.writerow([f"{time.time():.1f}"] + [rows[i][0] for i in NAMES] + [rows[i][1] for i in NAMES])
                f.flush()
                draw(screen, rows, history, started)
                for _ in range(10):
                    if screen.getch() in (ord("q"), ord("Q")):
                        return
                    time.sleep(0.1)

    try:
        curses.wrapper(loop)
    except KeyboardInterrupt:
        pass
    finally:
        port.closePort()
    print(f"log: {log}")


if __name__ == "__main__":
    main()
