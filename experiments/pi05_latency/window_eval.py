"""Evaluate each recorded start and simulate causal replanning without actuating a robot."""

import argparse
import csv
import json
from pathlib import Path

import duckdb
import numpy as np
from filter_actions import train_limits, smooth, limit


def limits(root, split):
    a = duckdb.execute(
        'SELECT action,episode_index FROM read_parquet(?) ORDER BY "index"',
        [str(root / "data/*/*.parquet")],
    ).fetchall()
    return train_limits(
        np.array([row[0] for row in a]), np.array([row[1] for row in a]), split["train"]
    )


def filtered(p, s, bounds, stride):
    out = p.copy()
    out[stride:] = smooth(p[stride:], p[:-stride], stride)
    return out, limit(out, s, bounds)


def timed_replay(mean, state, bounds, trace, cadence):
    """Use the last returned plan until the next one arrives, one request in flight."""
    n = len(state)
    launch = 0
    prev = None
    arrivals = []
    plans = []
    for delay in np.resize(trace, n):
        if launch + delay >= n:
            break
        blend = smooth(
            mean[launch],
            None if prev is None else mean[prev],
            cadence if prev is None else launch - prev,
        )
        plans.append(
            (
                mean[launch],
                blend,
                limit(mean[launch], state[launch], bounds),
                limit(blend, state[launch], bounds),
            )
        )
        arrivals.append((launch, launch + delay))
        prev = launch
        launch += max(cadence, delay)
    predictions = []
    hold = []
    gaps = 0
    for i, (launch, arrival) in enumerate(arrivals):
        end = arrivals[i + 1][1] if i + 1 < len(arrivals) else n
        offsets = np.arange(arrival, end) - launch
        gaps += int((offsets >= 50).sum())
        # When a plan expires, repeat the last available command.
        predictions.append(np.stack(plans[i])[:, np.minimum(49, offsets)])
        hold.append(np.repeat(state[launch : launch + 1], len(offsets), axis=0))
    result = np.concatenate(predictions, axis=1)
    for i in (2, 3):
        result[i] = limit(result[i], state[0], bounds)
        assert np.all(np.abs(np.diff(result[i], axis=0)) <= bounds[2] + 1e-5)
    return arrivals[0][1], result, np.concatenate(hold), gaps


def summarize(folder, source, latency, output):
    split = json.loads((folder.parent / "splits.json").read_text())
    assert len(set(split["test"])) == 10 and not set(split["test"]) & set(
        split["train"] + split["validation"]
    )
    bounds = limits(source, split)
    latency = np.loadtxt(latency, delimiter=",", skiprows=1)
    delays = []
    for mode in (0, 1):
        block = latency[latency[:, 1] == mode]
        assert len(block) == 50 and np.isfinite(block).all()
        print("latency", mode, np.percentile(block[:, [3, 5]], [50, 95, 100], axis=0))
        delays.append(int(np.ceil(np.percentile(block[:, 5], 95) * 0.03)))
    print("p95 frames", delays)
    rows = []

    def record(label, pred, truth, hold, scope, window=50, lag=0):
        err = np.abs(pred - truth) / span * 100
        baseline = np.abs(hold - truth) / span * 100
        assert np.isfinite(err).all()
        outside = ((pred < bounds[0] - 1e-4) | (pred > bounds[1] + 1e-4)).any(-1)
        rows.append(
            dict(
                episode=ep,
                scope=scope,
                variant=label,
                window=window,
                delay=lag,
                pairs=len(pred),
                mae_pct=err.mean(),
                hold_pct=baseline.mean(),
                outside_train_pct=outside.mean() * 100,
                **dict(
                    zip(
                        ("pan", "lift", "elbow", "wrist_flex", "wrist_roll", "gripper"),
                        err.mean(0),
                    )
                ),
            )
        )

    total = 0
    trace = np.ceil(latency[latency[:, 1] == 1, 5] * 0.03).astype(int)
    assert 0 < trace.min() and trace.max() < 50
    gaps = {k: 0 for k in (15, 20, 25, 30)}
    for number, ep in enumerate(split["test"]):
        with np.load(folder / f"episode-{ep}.npz") as z:
            samples, s, a, span = [
                z[k].astype(float) for k in ("samples", "state", "action", "span")
            ]
            assert samples.shape == (len(a), 3, 50, 6)
            n = len(a)
            total += n
            mean = samples.mean(1)
            np.testing.assert_allclose(mean, z["pred"], atol=2e-5)
            single = samples[:, 0]
            bounded = limit(mean, s, bounds)
            smoothed, combined = filtered(mean, s, bounds, 10)
            for cadence in gaps:
                first, plans, hold, expired = timed_replay(
                    mean, s, bounds, np.roll(trace, -5 * number), cadence
                )
                gaps[cadence] += expired
                for variant, plan in zip(
                    ("mean3", "smoothed", "bounded_mean3", "filtered"), plans
                ):
                    record(
                        variant, plan, a[first:], hold, "measured_trace", cadence, -1
                    )
            for width in (50, 10, 20):
                r, c = np.where(np.arange(n)[:, None] + np.arange(width) < n)
                # Average individual errors across draws, keeping one count per pair.
                for draw in range(3):
                    record(
                        "individual_avg",
                        samples[r, draw, c],
                        a[r + c],
                        s[r],
                        "all_starts",
                        width,
                    )
                averaged = rows[-3].copy()
                for col in list(averaged)[6:]:
                    averaged[col] = np.mean([row[col] for row in rows[-3:]])
                rows[-3:] = [averaged]
                for label, p in [
                    ("single", single),
                    ("mean3", mean),
                    ("bounded_mean3", bounded),
                    ("smoothed", smoothed),
                    ("filtered", combined),
                ]:
                    record(label, p[r, c], a[r + c], s[r], "all_starts", width)
            for label, p in [
                ("single", single),
                ("mean3", mean),
                ("bounded_mean3", bounded),
                ("filtered", combined),
            ]:
                record(label, p[:, 0], a, s, "first", 1)
            # One plan every w frames. Each label uses the same time-aligned observations.
            # Discard commands whose target time is already in the past at arrival.
            for w in (10, 15, 20, 25, 30, 50):
                blend, constrained = filtered(mean, s, bounds, w)
                for lag in sorted(set([0, max(delays)])):
                    if lag + w > 50:
                        continue
                    starts = np.arange(0, n - lag, w)
                    times = starts[:, None] + np.arange(lag, lag + w)
                    keep = times < n
                    for name, plan in (
                        ("single", single),
                        ("mean3", mean),
                        ("bounded_mean3", bounded),
                        ("smoothed", blend),
                        ("filtered", constrained),
                    ):
                        pred = plan[starts, lag : lag + w][keep]
                        if name in ("filtered", "bounded_mean3"):
                            # Enforce transition limits across successive chunks as well.
                            pred = limit(pred, s[0], bounds)
                            assert np.all(
                                abs(np.diff(pred, axis=0)) <= bounds[2] + 1e-5
                            )
                        record(
                            name,
                            pred,
                            a[times[keep]],
                            s[starts].repeat(w, axis=0)[: len(pred)],
                            "replan",
                            w,
                            lag,
                        )
    assert total == 7204
    print("Frames beyond available chunk", gaps)
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("scope", "variant", "window", "delay"))
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        assert len(group) == 10
        weights = [r["pairs"] for r in group]
        merged = dict(zip(("scope", "variant", "window", "delay"), key))
        merged["pairs"] = sum(weights)
        for k in list(group[0])[6:]:
            merged[k] = np.average([r[k] for r in group], weights=weights)
        merged["beats_hold_episodes"] = sum(r["mae_pct"] < r["hold_pct"] for r in group)
        summary.append(merged)
        if key[0] != "replan" or key[1] in ("single", "filtered"):
            print(
                *key,
                *(
                    round(merged[k], 4)
                    for k in ("mae_pct", "hold_pct", "outside_train_pct")
                ),
            )
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("window-summary", summary), ("window-episodes", rows)):
        with (output / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("folder", "dataset", "latency", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    summarize(args.folder, args.dataset, args.latency, args.output)
