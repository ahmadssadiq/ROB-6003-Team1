"""Fine-tune the RoomRunner action expert and projections with LoRA."""

import argparse
import contextlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from peft import LoraConfig, get_peft_model
from roomrunner_data import dataset, load_frames


def load_model():
    config = PI05Config.from_pretrained("weights")
    config.device = "cuda"
    config.dtype = torch.bfloat16
    config.gradient_checkpointing = False
    config.push_to_hub = False
    config.output_features["action"].shape = (6,)
    config.input_features["observation.state"].shape = (6,)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        policy = PI05Policy.from_pretrained(
            "weights", config=config, local_files_only=True
        )
    print(log.getvalue())
    if "All keys loaded successfully" not in log.getvalue():
        raise RuntimeError("Base checkpoint did not load strictly")
    adapter = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        **policy._get_default_peft_targets(),
    )
    model = get_peft_model(policy, adapter)
    config.use_peft = True
    model.print_trainable_parameters()
    return model, config


def encode(states, meta, length):
    tokenizer = sentencepiece.SentencePieceProcessor(model_file="tokenizer.model")
    bins = (
        np.digitize(np.pad(states, ((0, 0), (0, 26))), np.linspace(-1, 1, 257)[:-1]) - 1
    )
    tokens = np.zeros((len(states), length), dtype=np.int32)
    masks = np.zeros_like(tokens, dtype=bool)
    for m in meta:
        task = m["tasks"][0]
        for i in range(m["dataset_from_index"], m["dataset_to_index"]):
            prompt = f"Task: {task}, State: {' '.join(map(str, bins[i]))};\nAction: "
            ids = tokenizer.encode(prompt, add_bos=True)
            if len(ids) > length:
                raise ValueError("Prompt exceeds token budget")
            tokens[i, : len(ids)] = ids
            masks[i, : len(ids)] = True
    return torch.from_numpy(tokens).long().cuda(), torch.from_numpy(masks).cuda()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source = Path("roomrunner_stack")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(42)
    print("GPU", torch.cuda.get_device_name(), "job", os.getenv("SLURM_JOB_ID"))
    meta, splits, indices, states, actions, ends, stats = dataset(source)
    for name, value in (("splits", splits), ("stats", stats)):
        (args.out / f"{name}.json").write_text(json.dumps(value, indent=2))
    print("Split sizes", {k: len(v) for k, v in indices.items()})
    model, config = load_model()
    config.save_pretrained(args.out)
    tokens, masks = encode(states, meta, config.tokenizer_max_length)
    frames = load_frames(source, meta, len(states))

    def batch(ids):
        steps = ids[:, None] + np.arange(50)
        last = ends[ids, None]
        images = (
            torch.from_numpy(frames[ids]).cuda().permute(0, 1, 4, 2, 3).float() / 255
        )
        return {
            "observation.images.base_0_rgb": images[:, 0],
            "observation.images.left_wrist_0_rgb": images[:, 1],
            OBS_LANGUAGE_TOKENS: tokens[ids],
            OBS_LANGUAGE_ATTENTION_MASK: masks[ids],
            "action": torch.from_numpy(actions[np.minimum(steps, last)]).cuda(),
            "action_is_pad": torch.from_numpy(steps > last).cuda(),
        }

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01)
    begin = 0
    best = float("inf")
    if args.resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(
            model, load_file(str(args.resume / "adapter_model.safetensors"))
        )
        saved = torch.load(
            args.resume / "progress.pt", map_location="cpu", weights_only=True
        )
        optimizer.load_state_dict(saved["optimizer"])
        begin, best = saved["step"], saved["best"]
        rng.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["cuda"])
    model.train()
    started = time.perf_counter()
    for step in range(begin + 1, args.steps + 1):
        optimizer.param_groups[0]["lr"] = 1e-5 * min(1, step / 250)
        optimizer.zero_grad(set_to_none=True)
        total = 0
        for ids in rng.choice(indices["train"], size=(4, 4)):
            loss, _ = model(batch(ids))
            (loss / 4).backward()
            total += loss.item() / 4
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step <= 3 or step % 25 == 0:
            print(
                f"step={step} loss={total:.5f} grad={norm.item():.4f} sec_per_step={(time.perf_counter() - started) / (step - begin):.3f}"
            )
        if step in (1, 100) or step % 500 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                torch.manual_seed(71)
                val_ids = np.random.default_rng(71).choice(
                    indices["validation"], size=(16, 4)
                )
                val = float(np.mean([model(batch(ids))[0].item() for ids in val_ids]))
            model.train()
            if not np.isfinite(val):
                raise ValueError("Nonfinite validation loss")
            print(f"step={step} validation_loss={val:.5f}")
            if step in (1, 100) or step % 2000 == 0 or step == args.steps or val < best:
                name = f"step-{step:06}"
                tmp = args.out / ("." + name)
                model.save_pretrained(tmp, save_embedding_layers=False)
                torch.save(
                    dict(
                        step=step,
                        best=min(best, val),
                        optimizer=optimizer.state_dict(),
                        rng=rng.bit_generator.state,
                        cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(),
                    ),
                    tmp / "progress.pt",
                )
                tmp.rename(args.out / name)
                if val < best:
                    best = val
                    (args.out / "best.txt").write_text(name)
                print("checkpoint", args.out / name)


if __name__ == "__main__":
    main()
