"""Resume RoomRunner LoRA training and evaluate on fixed validation episodes."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from filter_actions import limit, train_limits
from roomrunner_data import dataset, load_frames
from train import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, encode, load_model


def learning_rate(step):
    return float(np.interp(step, [20001, 40000, 60000], [5e-6, 2.5e-6, 1e-6]))


def main(checkpoint, out, benchmark=False):
    from microbatch import choose, update

    out.mkdir(parents=True, exist_ok=False)
    print("GPU", torch.cuda.get_device_name(), "job", os.environ.get("SLURM_JOB_ID"))
    root = Path("roomrunner_stack")
    meta, splits, indices, states, actions, ends, stats = dataset(root)
    for name, value in (("stats", stats), ("splits", splits)):
        src = checkpoint.parent / f"{name}.json"
        assert json.loads(src.read_text()) == value
        shutil.copy2(src, out / src.name)
    torch.set_float32_matmul_precision("high")
    model, config = load_model()
    config.save_pretrained(out)
    adapter = load_file(str(checkpoint / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, adapter)
    active = get_peft_model_state_dict(model, save_embedding_layers=False)
    assert active.keys() == adapter.keys() and all(
        torch.equal(active[k].cpu(), v) for k, v in adapter.items()
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01)
    saved = torch.load(
        checkpoint / "progress.pt", map_location="cpu", weights_only=True
    )
    optimizer.load_state_dict(saved["optimizer"])
    begin = int(saved["step"])
    assert (
        checkpoint.name == f"step-{begin:06}"
        and 20000 <= begin < 60000
        and begin % 1000 == 0
    )
    assert len(optimizer.state) == len(params) and all(
        int(optimizer.state[p]["step"]) == begin for p in params
    )
    print(
        "Verified resume",
        begin,
        "adapter tensors",
        len(active),
        "AdamW states",
        len(optimizer.state),
    )
    (out / "source.txt").write_text(str(checkpoint))
    shutil.copytree(checkpoint, out / checkpoint.name)
    tokens, masks = encode(states, meta, config.tokenizer_max_length)
    selected = [meta[i] for i in sorted(splits["train"] + splits["validation"])]
    frames = load_frames(root, selected, len(states))
    raw = duckdb.execute(
        'SELECT "observation.state",action,episode_index FROM read_parquet(?) ORDER BY "index"',
        [str(root / "data/*/*.parquet")],
    ).fetchall()
    state, target = [np.asarray([r[i] for r in raw]) for i in (0, 1)]
    bounds = train_limits(target, np.array([r[2] for r in raw]), splits["train"])
    lo, hi = [np.array(stats["action"][k]) for k in ("q01", "q99")]
    span = hi - lo
    vrng = np.random.default_rng(810)
    vids = np.concatenate(
        [
            np.sort(
                vrng.choice(
                    np.arange(
                        meta[e]["dataset_from_index"], meta[e]["dataset_to_index"]
                    ),
                    32,
                    replace=False,
                )
            )
            for e in splits["validation"]
        ]
    )
    assert len(vids) == 320 and np.isin(vids, indices["validation"]).all()
    np.save(out / "validation_ids.npy", vids)
    future = vids[:, None] + np.arange(50)
    valid = future <= ends[vids, None]
    truth = target[np.minimum(future, ends[vids, None])]
    loss_ids = np.random.default_rng(71).choice(indices["validation"], size=(16, 4))

    def batch(ids, labels=True):
        images = (
            torch.from_numpy(frames[ids]).cuda().permute(0, 1, 4, 2, 3).float() / 255
        )
        b = {
            "observation.images.base_0_rgb": images[:, 0],
            "observation.images.left_wrist_0_rgb": images[:, 1],
            OBS_LANGUAGE_TOKENS: tokens[ids],
            OBS_LANGUAGE_ATTENTION_MASK: masks[ids],
        }
        if labels:
            ix = ids[:, None] + np.arange(50)
            b["action"] = torch.from_numpy(
                actions[np.minimum(ix, ends[ids, None])]
            ).cuda()
            b["action_is_pad"] = torch.from_numpy(ix > ends[ids, None]).cuda()
        return b

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        policy = model.get_base_model()
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(71)
            loss = float(np.mean([model(batch(ids))[0].item() for ids in loss_ids]))
            predictions = []
            for seed in [810, 811, 812]:
                torch.manual_seed(seed)
                chunks = [
                    policy.predict_action_chunk(batch(ids, False))[:, :, :6]
                    .float()
                    .cpu()
                    .numpy()
                    for ids in vids.reshape(-1, 32)
                ]
                predictions.append(
                    (np.concatenate(chunks) + 1) * (span + 1e-6) / 2 + lo
                )
            draws = np.stack(predictions)
            avg = draws.mean(0)
            bounded = limit(avg, state[vids], bounds)

            def err(p):
                return np.abs(p - truth) / span * 100

            e = err(bounded)
            timings = []
            example = {
                k: v.repeat_interleave(3, dim=0)
                for k, v in batch(vids[:1], False).items()
            }
            for i in range(13):
                torch.cuda.synchronize()
                t = time.perf_counter()
                policy.predict_action_chunk(example)[:, :, :6].float().mean(0).cpu()
                if i >= 3:
                    timings.append((time.perf_counter() - t) * 1000)
        model.train()
        results = dict(
            step=step,
            validation_loss=loss,
            single_pct=float(err(draws[0])[valid].mean()),
            seed_mae_pct=[float(err(p)[valid].mean()) for p in draws],
            mean3_pct=float(err(avg)[valid].mean()),
            bounded_pct=float(e[valid].mean()),
            first_pct=float(e[:, 0].mean()),
            joint_pct=e[valid].mean(0).tolist(),
            gripper_pct=float(e[valid][:, 5].mean()),
            hold_pct=float(err(state[vids, None])[valid].mean()),
            sampling_std_pct=float((draws.std(0) / span)[valid].mean() * 100),
            unbounded_outside_pct=float(
                ((avg < bounds[0]) | (avg > bounds[1])).any(-1)[valid].mean() * 100
            ),
            gpu_batch3_median_ms=float(np.median(timings)),
        )
        line = json.dumps(results, allow_nan=False)
        with (out / "validation.jsonl").open("a") as f:
            print(line, file=f)
        print("EVALUATION", line)
        return results["bounded_pct"], loss

    rng = np.random.default_rng()
    rng.bit_generator.state = saved["rng"]
    torch.set_rng_state(saved["cpu"])
    torch.cuda.set_rng_state(saved["cuda"])
    best_loss = float(saved["best"])
    best, initial_loss = evaluate(begin)
    best_loss = min(best_loss, initial_loss)
    best_name = checkpoint.name
    if benchmark and begin == 22000:
        original = checkpoint.parent / "step-020000"
        reference = json.loads(
            (checkpoint.parent / "validation.jsonl").read_text().splitlines()[0]
        )
        assert reference["step"] == 20000
        if reference["bounded_pct"] < best:
            shutil.copytree(original, out / original.name)
            best_name = original.name
            best = reference["bounded_pct"]
    anchor = best
    stagnant = 0
    (out / "best.txt").write_text(best_name)
    micro = (
        choose(
            model, params, optimizer, batch, indices["train"], saved, learning_rate, out
        )
        if benchmark
        else 4
    )
    started = time.perf_counter()
    for step in range(begin + 1, 60001):
        lr = learning_rate(step)
        total, norm = update(
            model,
            params,
            optimizer,
            batch,
            rng.choice(indices["train"], size=16),
            micro,
            lr,
        )
        if step <= begin + 3 or step % 25 == 0:
            print(
                f"step={step} loss={total:.5f} grad={norm:.4f} sec_per_step={(time.perf_counter() - started) / (step - begin):.3f} lr={lr:.8g} micro={micro}"
            )
        if step % 1000 == 0:
            name = f"step-{step:06}"
            if step % 5000 == 0:
                score, val_loss = evaluate(step)
                best_loss = min(best_loss, val_loss)
            tmp = out / ("." + name)
            model.save_pretrained(tmp, save_embedding_layers=False)
            torch.save(
                dict(
                    step=step,
                    best=best_loss,
                    optimizer=optimizer.state_dict(),
                    rng=rng.bit_generator.state,
                    cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                ),
                tmp / "progress.pt",
            )
            tmp.rename(out / name)
            print("checkpoint", out / name)
            if step % 5000 == 0:
                if score < best:
                    best = score
                    (out / "best.txt").write_text(name)
                if anchor - score >= 0.01:
                    stagnant = 0
                    anchor = score
                else:
                    stagnant += 1
                print("Validation checks without 0.01 pp gain", stagnant)
                if stagnant >= 4 and step < 60000:
                    print(
                        "Early stop at",
                        step,
                        "best",
                        (out / "best.txt").read_text(),
                        best,
                    )
                    return
    print("Finished 60000 best", (out / "best.txt").read_text(), best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    main(args.resume, args.out, args.benchmark)
