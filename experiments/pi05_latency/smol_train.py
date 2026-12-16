"""Fine-tune SmolVLA on RoomRunner with the frozen pi0.5 episode split."""

import argparse
import json
import math
import os
from pathlib import Path
import duckdb
import numpy as np
import torch
from roomrunner_data import dataset, load_frames


def prepare(root, reference):
    meta, split, indices, _, _, ends, _ = dataset(root)
    if split != json.loads(reference.read_text()):
        raise ValueError("Episode split differs from pi0.5")
    rows = duckdb.execute(
        'SELECT "observation.state", action FROM read_parquet(?) ORDER BY "index"',
        [str(root / "data/*/*.parquet")],
    ).fetchall()
    states, actions = np.asarray(rows, dtype=np.float32).transpose(1, 0, 2)
    stats = {}
    for key, x in [("observation.state", states), ("action", actions)]:
        train = x[indices["train"]].astype(float)
        mu, sd = train.mean(0), train.std(0)
        if not (np.isfinite(mu).all() and np.all(sd > 1e-6)):
            raise ValueError("Invalid train stats")
        stats[key] = {"mean": mu.tolist(), "std": sd.tolist()}
        x[:] = (x - mu) / sd
    lang = np.empty(len(states), dtype=np.int64)
    tasks = sorted({m["tasks"][0] for m in meta})
    val = []
    for m in meta:
        start, stop = m["dataset_from_index"], m["dataset_to_index"]
        lang[start:stop] = tasks.index(m["tasks"][0])
        if m["episode_index"] in split["validation"]:
            val.extend(np.linspace(start, stop - 1, 32, dtype=int))
    val = np.array(val)
    assert len(val) == 320 and np.isin(val, indices["validation"]).all()
    return meta, split, indices, states, actions, ends, stats, tasks, lang, val


def chunk(ix, ends):
    pos = ix[:, None] + np.arange(50)
    return np.minimum(pos, ends[ix, None]), pos > ends[ix, None]


def train(args):
    root = Path("roomrunner_stack")
    ref = Path(os.environ["PI05_RUN"]) / "splits.json"
    meta, split, indices, states, actions, ends, stats, tasks, lang, val = prepare(
        root, ref
    )
    if args.check:
        print({k: len(v) for k, v in indices.items()}, tasks, len(val))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (("stats", stats), ("splits", split), ("tasks", tasks)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2))
    np.save(out / "validation_ids.npy", val)
    import draccus

    data = json.loads(Path("smol-base/config.json").read_text())
    if data.pop("type") != "smolvla":
        raise ValueError("Wrong base model")
    data["trust_remote_code"] = False
    cfg = draccus.decode(SmolVLAConfig, data)
    cfg.device = "cuda"
    cfg.push_to_hub = False
    cfg.train_expert_only = cfg.freeze_vision_encoder = cfg.train_state_proj = True
    # The complete policy file includes the backbone weights.
    cfg.load_vlm_weights = False
    policy = SmolVLAPolicy.from_pretrained(
        "smol-base", config=cfg, local_files_only=True, strict=True
    ).cuda()
    keys = ["observation.images.camera1", "observation.images.camera2"]
    assert cfg.chunk_size == 50 and all(k in cfg.image_features for k in keys)
    tok = policy.model.vlm_with_expert.processor.tokenizer
    tokens = tok(
        [t + "\n" for t in tasks],
        max_length=cfg.tokenizer_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    selected = [meta[i] for i in sorted(split["train"] + split["validation"])]
    frames = load_frames(root, selected, len(states))

    def batch(ix):
        pos, pad = chunk(ix, ends)
        rgb = torch.from_numpy(frames[ix]).cuda().permute(0, 1, 4, 2, 3).float() / 255
        return {
            keys[0]: rgb[:, 0],
            keys[1]: rgb[:, 1],
            OBS_LANGUAGE_TOKENS: tokens["input_ids"][lang[ix]].cuda(),
            OBS_LANGUAGE_ATTENTION_MASK: tokens["attention_mask"][lang[ix]]
            .bool()
            .cuda(),
            "observation.state": torch.from_numpy(states[ix]).cuda(),
            "action": torch.from_numpy(actions[pos]).cuda(),
            "action_is_pad": torch.from_numpy(pad).cuda(),
        }

    params = [p for p in policy.parameters() if p.requires_grad]
    print("Trainable parameters", sum(p.numel() for p in params))
    opt = torch.optim.AdamW(
        params,
        lr=cfg.optimizer_lr,
        betas=tuple(cfg.optimizer_betas),
        eps=cfg.optimizer_eps,
        weight_decay=cfg.optimizer_weight_decay,
    )
    best = float("inf")
    warm = min(cfg.scheduler_warmup_steps, max(1, args.steps // 10))
    for step in range(1, args.steps + 1):
        policy.train()
        lr = (
            cfg.optimizer_lr * step / warm
            if step <= warm
            else cfg.scheduler_decay_lr
            + (cfg.optimizer_lr - cfg.scheduler_decay_lr)
            * (1 + math.cos(math.pi * (step - warm) / (args.steps - warm)))
            / 2
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy(batch(rng.choice(indices["train"], args.batch)))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            params, cfg.optimizer_grad_clip_norm, error_if_nonfinite=True
        )
        opt.step()
        if step == 1 or step % 50 == 0:
            print(f"step={step} loss={loss.item():.6f} lr={lr:.7g}")
        if step % 2500 and step != args.steps:
            continue
        policy.eval()
        scores = []
        with (
            torch.random.fork_rng(devices=[0]),
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            torch.manual_seed(739)
            for i in range(0, len(val), args.batch):
                b = batch(val[i : i + args.batch])
                scores.extend(policy(b, reduction="none")[0].float().cpu().tolist())
        score = float(np.mean(scores))
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation loss")
        print(f"step={step} validation_loss={score:.7f}")
        name = f"step-{step:06}"
        temp = out / (name + ".tmp")
        policy.save_pretrained(temp)
        temp.rename(out / name)
        with (out / "validation.jsonl").open("a") as f:
            print(json.dumps(dict(step=step, validation_loss=score)), file=f)
        if score < best:
            best = score
            (out / "best.txt").write_text(name + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and (not a.out or min(a.steps, a.batch) < 1):
        p.error("Provide output and positive steps/batch")
    train(a)
