"""Extract trial-local latency samples and aggregate metrics from the archived logs."""
import csv
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRIAL_LINE = re.compile(r"(smol55|pi35) (red|yellow) (SHADOW|MOTION) (\d+) seconds")
TIMING_LINE = re.compile(r"server ([\d.]+) ms, capture to control ([\d.]+) ms")


def samples_from_log(log: str):
    current = None
    groups = {}
    for line in (ROOT / "logs" / log).read_text().splitlines():
        match = TRIAL_LINE.search(line)
        if match:
            _, _, mode, seconds = match.groups()
            current = (mode.lower(), int(seconds))
            groups.setdefault(current, [])
        timing = TIMING_LINE.search(line)
        if timing and current:
            groups[current].append(tuple(map(float, timing.groups())))
    return groups


def write_csv(name, fields, rows):
    with (ROOT / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (ROOT / "trials.csv").open(newline="") as source:
        trials = list(csv.DictReader(source))
    samples = []
    summaries = []
    for trial in trials:
        key = {field: trial[field] for field in (
            "job_id", "model", "checkpoint", "task", "mode", "requested_seconds"
        )}
        log = trial["log"]
        timings = (
            samples_from_log(log).get((trial["mode"], int(trial["requested_seconds"])), [])
            if log else []
        )
        for index, (server, elapsed) in enumerate(timings, 1):
            samples.append(dict(key, sample_index=index, server_ms=server,
                                capture_to_control_ms=elapsed))
        summary = dict(key, control_status=trial["control_status"],
                       stack_result=trial["stack_result"], samples=len(timings))
        for label, values in zip(("server", "capture_to_control"), zip(*timings)):
            summary[f"{label}_mean_ms"] = round(statistics.mean(values), 3)
            summary[f"{label}_median_ms"] = round(statistics.median(values), 3)
            summary[f"{label}_min_ms"] = min(values)
            summary[f"{label}_max_ms"] = max(values)
        summaries.append(summary)
    common = ["job_id", "model", "checkpoint", "task", "mode", "requested_seconds"]
    write_csv("latency-samples.csv", common + [
        "sample_index", "server_ms", "capture_to_control_ms"
    ], samples)
    write_csv("latency-summary.csv", common + ["control_status", "stack_result", "samples"] + [
        f"{label}_{stat}_ms" for label in ("server", "capture_to_control")
        for stat in ("mean", "median", "min", "max")
    ], summaries)


if __name__ == "__main__":
    main()
