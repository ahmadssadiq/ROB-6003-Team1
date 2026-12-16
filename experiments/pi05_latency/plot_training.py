"""Plot the actual training log and the separate generated-action validation sweep."""

import argparse
import csv
import re
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np


def figures(log, ranking, out):
    out.mkdir(exist_ok=True, parents=True)
    text = log.read_text(encoding="utf8")
    raw = np.array(
        re.findall(
            r"^step=(\d+) loss=([\d.]+) grad=([\d.]+) sec_per_step=([\d.]+)", text, re.M
        ),
        float,
    )
    val = np.array(
        re.findall(r"^step=(\d+) validation_loss=([\d.]+)", text, re.M), float
    )
    with ranking.open() as f:
        rank = sorted(csv.DictReader(f), key=lambda r: int(r["step"]))
    x, y, hold = np.array(
        [
            [float(r[k]) for k in ("step", "validation_mae_pct", "hold_pct")]
            for r in rank
        ]
    ).T
    assert len(raw) == 803 and len(val) == 42 and len(x) == 31
    assert raw[-1, 0] == val[-1, 0] == x[-1] == 20000
    smooth = np.array(
        [raw[(raw[:, 0] > s - 500) & (raw[:, 0] <= s), 1].mean() for s in raw[:, 0]]
    )
    with (out / "training-history.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "step",
                "train_loss",
                "trailing_500_step_logged_mean",
                "gradient_norm",
                "cumulative_seconds_per_step",
                "validation_loss",
                "validation_action_mae_pct",
            ]
        )
        for (step, loss, g, t), avg in zip(raw, smooth):
            w.writerow(
                [
                    int(step),
                    loss,
                    avg,
                    g,
                    t,
                    dict(val).get(step, ""),
                    dict(zip(x, y)).get(step, ""),
                ]
            )
    ink = "#142f46"
    teal = "#00796b"
    orange = "#b34212"
    blue = "#185f9b"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#a7bac5",
            "pdf.fonttype": 42,
            "axes.titleweight": "bold",
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(
        top=0.816, bottom=0.158, left=0.087, right=0.968, wspace=0.235, hspace=0.53
    )
    fig.text(
        0.042,
        0.946,
        "ROOMRUNNER     /     SO-101     /     π0.5   ·   LoRA rank 16",
        color=teal,
        weight="bold",
    )
    fig.text(
        0.042,
        0.888,
        "Learning curves across 20,000 optimizer steps",
        size=20,
        weight="bold",
    )
    a, b, c, d = axs.flat
    for ax, title in zip(
        axs.flat,
        [
            "A    Training loss",
            "B    Validation loss",
            "C    Validation loss after step 10,000",
            "D    Generated-action error on validation data",
        ],
    ):
        ax.set_title(title, loc="left", pad=10, fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ec", linewidth=0.75)
        ax.tick_params(length=0, pad=5)
        ax.set_xlim(0, 20400)
        ax.set_xticks(np.arange(0, 20001, 5000))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda s, _: str(int(s / 1000)) + "k" if s else "0")
        )
        ax.set_xlabel("Optimizer step")
    a.plot(raw[:, 0], raw[:, 1], color="#99c5dd", lw=0.7, label="Logged batches")
    a.plot(raw[:, 0], smooth, color=blue, lw=2, label="Trailing 500 steps")
    a.legend(frameon=False, fontsize=9)
    for ax in [b, c]:
        ax.plot(*val.T, "o-", color=teal, lw=1.8, ms=3.5)
        ax.scatter(*val[-1], s=46, color=orange, zorder=3)
    b.annotate(
        "0.14072",
        val[0],
        xytext=(16, -4),
        textcoords="offset points",
        color=teal,
        weight="bold",
    )
    b.annotate(
        "0.06572",
        val[-1],
        xytext=(-6, 18),
        ha="right",
        textcoords="offset points",
        color=orange,
        weight="bold",
    )
    b.set_ylim(0.059, 0.15)
    c.set_xlim(9900, 20400)
    c.set_xticks(np.arange(10000, 20001, 2000))
    c.set_ylim(0.065, 0.073)
    c.annotate(
        "Lowest at 20k",
        val[-1],
        xytext=(-8, 51),
        textcoords="offset points",
        ha="right",
        color=orange,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=orange),
    )
    d.plot(x, y, "o-", ms=3.8, color=blue, lw=1.8)
    d.axhline(hold[0], ls="--", color=orange, lw=1.4)
    d.set_ylim(7, 12)
    d.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    d.text(600, hold[0] + 0.13, f"Hold position   {hold[0]:.2f}%", color=orange)
    d.annotate(
        f"{y[-1]:.2f}%",
        (x[-1], y[-1]),
        xytext=(-3, 17),
        textcoords="offset points",
        ha="right",
        color=blue,
        weight="bold",
    )
    fig.text(
        0.043,
        0.064,
        "A–C   Flow-matching loss. Validation uses 64 fixed samples. The training line averages logged batches only.",
        size=9,
    )
    fig.text(
        0.043,
        0.038,
        "D   31 checkpoints on 320 validation observations. Error is mean absolute error relative to each joint’s training percentile span.",
        size=9,
    )
    fig.savefig(out / "training-curves.pdf")
    fig.savefig(out / "training-curves.png", dpi=300)
    print("Logged", len(raw), len(val), len(rank), "final smoothed train", smooth[-1])
    for start in (0, 5000, 10000, 15000, 17500):
        idx = (raw[:, 0] > start) & (raw[:, 0] <= start + min(5000, 20000 - start))
        print(start, raw[idx, 1].mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("log", "ranking", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    figures(args.log, args.ranking, args.output)
