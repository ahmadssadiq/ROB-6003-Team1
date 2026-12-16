"""Paired, reversible optimizer benchmarks for the RoomRunner PI05 run."""

import copy
import gc
import json
import time
from unittest.mock import patch

import numpy as np
import torch


def group_loss(per_example, padding):
    # Original update averaged four individual means over non-padding targets.
    counts = (~padding).sum(1).float().view(-1, 4)
    return ((per_example.reshape(-1, 4) * counts).sum(1) / counts.sum(1)).sum() / 4


def update(model, params, optimizer, batch, ids, micro, lr):
    optimizer.param_groups[0]["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    core = model.get_base_model().model
    total = 0.0
    for part in ids.reshape(-1, micro):
        b = batch(part)
        if micro == 4:
            loss = model(b)[0] / 4
        else:
            # Generate noise/time in the original order, even for larger forwards.
            draws = [
                (
                    core.sample_noise((4, 50, 32), b["action"].device),
                    core.sample_time(4, b["action"].device),
                )
                for _ in range(micro // 4)
            ]
            noise, times = (torch.cat(x) for x in zip(*draws))
            with (
                patch.object(core, "sample_noise", lambda shape, device: noise),
                patch.object(core, "sample_time", lambda n, device: times),
            ):
                per = model(b, reduction="none")[0]
            loss = group_loss(per, b["action_is_pad"])
        loss.backward()
        total += loss.item()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total, norm.item()


def choose(model, params, optimizer, batch, indices, saved, lr_fn, out):
    weights = [p.detach().clone() for p in params]
    begin = int(saved["step"])
    generator = np.random.default_rng()
    generator.bit_generator.state = copy.deepcopy(saved["rng"])
    examples = [generator.choice(indices, size=16) for _ in range(35)]

    def restore():
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, w in zip(params, weights):
                p.copy_(w)
        optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
        assert all(int(optimizer.state[p]["step"]) == begin for p in params)
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["cuda"])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def trial(micro):
        restore()
        torch.cuda.reset_peak_memory_stats()
        records = []
        for i, ids in enumerate(examples):
            torch.cuda.synchronize()
            start = time.perf_counter()
            loss, norm = update(
                model, params, optimizer, batch, ids, micro, lr_fn(begin + i + 1)
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not (np.isfinite(loss) and np.isfinite(norm) and norm > 0):
                raise FloatingPointError("invalid loss or gradient")
            if i == 0:
                grad = torch.cat(
                    [p.grad.detach().float().flatten() for p in params]
                ).cpu()
            records.append((elapsed, loss, norm))
        if not all(torch.isfinite(p).all().item() for p in params):
            raise FloatingPointError("nonfinite weights")
        return np.array(records), grad, torch.cuda.max_memory_allocated() / 2**30

    model.train()
    rows = []
    for micro in (4, 8, 16):
        try:
            data, grad, peak = trial(micro)
            if micro == 4:
                ref, refgrad = data, grad
            cosine = (
                torch.nn.functional.cosine_similarity(
                    grad.double(), refgrad.double(), dim=0
                )
                .clamp(-1, 1)
                .item()
            )
            loss_ratio = data[:, 1].mean() / ref[:, 1].mean()
            grad_ratio = data[:, 2].mean() / ref[:, 2].mean()
            duration = data[5:, 0]
            stable = (
                peak < 0.90 * torch.cuda.get_device_properties(0).total_memory / 2**30
                and cosine >= 0.98
                and abs(loss_ratio - 1) <= 0.05
                and abs(grad_ratio - 1) <= 0.15
            )
            rows.append(
                dict(
                    micro=micro,
                    accumulation=16 // micro,
                    stable=bool(stable),
                    peak_gib=peak,
                    seconds=float(duration.mean()),
                    median=float(np.median(duration)),
                    p95=float(np.percentile(duration, 95)),
                    mean_loss=float(data[:, 1].mean()),
                    mean_grad=float(data[:, 2].mean()),
                    cosine=cosine,
                )
            )
            np.savetxt(
                out / f"micro-{micro}.csv",
                data,
                delimiter=",",
                header="seconds,loss,grad_norm",
                comments="",
            )
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
            if micro == 4:
                raise
            rows.append(dict(micro=micro, stable=False, error=str(exc)[:200]))
        print("BENCHMARK", json.dumps(rows[-1]), flush=True)
    restore()
    winner = min((row for row in rows if row["stable"]), key=lambda r: r["seconds"])[
        "micro"
    ]
    assert all(torch.equal(p, w) for p, w in zip(params, weights))
    (out / "benchmark.json").write_text(
        json.dumps(dict(selected=winner, results=rows), indent=2)
    )
    print(
        "Restored checkpoint",
        begin,
        "selected microbatch",
        winner,
        "effective batch",
        16,
        flush=True,
    )
    return winner
