# SO-101 cube stacking · Torch inference handoff for Codex

**Start here.** The trained weights live on NYU Torch under `/scratch/at7382/roomrunner_latency`. The Ubuntu computer handles the SO-101 follower, two cameras and control timing. Torch runs the policy on one H100. Keep the weights on Torch. Start with **SmolVLA 55k** in shadow mode.

## Instructions for the receiving Codex session

1. Confirm which machine and NYU identity you are using. Follow sections 1–4 to inspect access and run local tests. Reading this document alone does not authorize a GPU submission or robot motion.
2. When the owner requests inference, use section 5 for a hardware-free check or section 6 for live shadow inference. **Only one Slurm job at a time.** Stop if any job is queued, running or completing, or if the queue query fails. Never cancel another job to make space.
3. Keep motion off unless the operator expressly requests it, is present and has verified the physical setup. The operator must handle the motion confirmations. Do not infer limits from training statistics.
4. Report the exact checkpoint, task, job ID, mode, latency and final queue state. Do not retrain, change the allocation, expose a public endpoint or copy credentials.

Last verified on **December 17, 2026**. Torch replay job `26977104` completed with exit code 0 in 7m 45s. All four models produced finite 50 × 6 plans for both prompts in one allocation. This was recorded-input testing. Physical success, current queue state, file availability and Ubuntu network latency require fresh checks.

## 1. Model inventory

All paths below are relative to `/scratch/at7382/roomrunner_latency/`. The [model registry](https://github.com/ahmadssadiq/ROB-6003-Team1/blob/c1ad5da47d8f2e9c64a7672d3070986e651655f9/experiments/pi05_latency/models.py) pins exact steps.

| Menu | CLI ID | Model | Checkpoint directory |
| --- | --- | --- | --- |
| 1 | `smol55` | SmolVLA 55,000 | `runs/smol-26935886/step-055000/` |
| 2 | `smol20` | SmolVLA 20,000 | `runs/smol-26842985/step-020000/` |
| 3 | `pi35` | π0.5 35,000 | `runs/pi05-26803835/step-035000/` |
| 4 | `smol60` | SmolVLA 60,000 | `runs/smol-26935886/step-060000/` |

- **SmolVLA** uses each step's `config.json` and `model.safetensors`, the parent run's `stats.json`, `smol-env/bin/python` and the cached SmolVLM processor in `cache/hf`. The 55k and 60k optimizer files are unnecessary for inference.
- **π0.5** uses `adapter_model.safetensors` and `adapter_config.json` with `weights/model.safetensors`, `weights/config.json`, `tokenizer.model`, the run's `stats.json` and `env/bin/python`. The adapter alone cannot run the model.
- **Shared** files include `training_limits.npy` and the deployed code in `vla/`. The launcher also checks the π0.5 split file and all four checkpoints, even for a single selection. GitHub contains code. Cloning it does not download trained weights.
- **Selection rationale** — 55k had 6.9319% bounded action error versus 6.9417% at 20k on 10 validation episodes. This small difference is why both are worth trying. These percentages measure prediction error, not robot success rates.

## 2. Get access

**Same owner on a new Ubuntu machine** — use your own NYU sign-in for `at7382`. No new training or account request is needed if the account and allocation remain active. Connect to the NYU VPN for the project portal and remote access.

**Different person** — use your own NetID and [request an HPC account](https://services.rt.nyu.edu/docs/hpc/getting_started/HPC_Accounts/getting_and_renewing_an_account/) if needed. Ask Professor Chris Clark or the project manager to add you to the project and its active [Torch allocation](https://services.rt.nyu.edu/docs/hpc/getting_started/Slurm_Accounts/requesting_an_allocation/). Check the [projects portal](https://projects.hpc.nyu.edu/) on VPN. The allocation used by the launcher is `torch_pr_1478_tandon_priority`.

**File permissions are separate.** Project membership alone does not grant access to the owner's scratch files. The launcher uses `/scratch/$USER/roomrunner_latency`. Another NetID needs an owner-approved deployment under its own root or a coordinated change to the paths in the client, sync script and launcher for shared storage. Ask the owner and NYU HPC support to arrange this. Include the dependencies in section 1 and recreate the Python environments at their new location if needed. Never share an account, SSH key, PIN or browser session.

Suggested request for a teammate

> Could you add my NetID to the project's active Torch allocation and help arrange authorized read access to the SO-101 deployment files for SmolVLA 20k, 55k, 60k and π0.5 35k? I need the inference dependencies and run statistics as well as the checkpoint files.

## 3. Verify Torch without requesting a GPU

**Ubuntu terminal** — these examples assume the original owner. If you are a teammate, use your own NetID after arranging access.

```bash
export NETID=at7382
ssh "${NETID}@login.torch.hpc.nyu.edu"
```

Follow the [NYU SSH guide](https://services.rt.nyu.edu/docs/hpc/tutorial_intro_shell_hpc/connecting_to_hpc/). Verify a new host fingerprint through NYU. If SSH warns that the host key changed, stop and resolve it with NYU before continuing. Keep strict checking enabled. Complete the current device sign-in in the browser for your own connection, then press Enter at the SSH prompt. A new SSH connection may require another sign-in.

### First Ubuntu login and the Torch SSH host key

The **host key** identifies the Torch server. The **Microsoft device code** signs you in as the user. The **Slurm account** determines which allocation can run the GPU job. The deployment uses interactive NYU sign-in. You do not need to transfer a private key from the Windows laptop.

1. In an Ubuntu terminal, run `ssh-keygen -F login.torch.hpc.nyu.edu -l` to inspect fingerprints already saved in `~/.ssh/known_hosts`. An empty result is normal on a new machine.
2. Use the manual SSH command above before running the client. If prompted, compare the displayed key type and SHA256 fingerprint with a value independently confirmed by NYU HPC support. Accept only a verified match. This saves the public host key for the Ubuntu user. The client and sync script both use `StrictHostKeyChecking=yes`.
3. If the fingerprint changes, leave the saved entry intact until NYU confirms the correct key and how to update it. Earlier connections showed different fingerprints, so this guide deliberately does not pin either value from those sessions.
4. For the sign-in prompt described in the [NYU connection guide](https://services.rt.nyu.edu/docs/hpc/tutorial_intro_shell_hpc/connecting_to_hpc/), open [Microsoft device login](https://login.microsoft.com/device) yourself. Enter only the fresh code from your own terminal, verify the NYU account and Torch application, and finish verification. Wait for the browser success message before pressing Enter once in that same terminal. If the terminal issues another code, the previous one is obsolete.
5. Run `whoami` to confirm SSH actually connected. Keep private keys, passwords, device codes, tokens and sign-in cookies out of Git and chat.

**Inside Torch** — the [Torch web shell](https://ood.torch.hpc.nyu.edu/) is also useful for these checks. The Ubuntu client still needs working SSH.

```bash
whoami
export PATH="/opt/slurm/bin:$PATH"
squeue -u "$USER"
sacctmgr -nP show assoc where user="$USER" format=Account,Partition
cd "/scratch/$USER/roomrunner_latency" && bash vla/torch_vla.sh check
```

Confirm the allocation name, an empty queue and the messages `Queue empty` and `All four checkpoint files present`. If accounting queries are unavailable, confirm your allocation in the projects portal. The file check does not load weights or prove GPU availability. If anything fails, diagnose it before launching. Return to Ubuntu with `exit`.

## 4. Prepare Ubuntu

Use a regular interactive terminal. For a fresh checkout with Python 3.12, Git, OpenSSH and venv installed, run

```bash
git clone --branch mourya/pi05-latency https://github.com/ahmadssadiq/ROB-6003-Team1.git
cd ROB-6003-Team1/experiments/pi05_latency
git rev-parse HEAD
python3.12 -m venv ~/.venvs/stack35
source ~/.venvs/stack35/bin/activate
python -m pip install 'lerobot[feetech]==0.7.1' av duckdb
python test_vla.py
bash test_queue.sh
python ubuntu35.py --help
export NETID=at7382
```

For an existing checkout, inspect `git status -sb` first. Preserve local edits. On a clean checkout use `git switch mourya/pi05-latency` and `git pull --ff-only`. Re-enter `experiments/pi05_latency`, activate the environment and set NETID in each new terminal. The [tested code revision](https://github.com/ahmadssadiq/ROB-6003-Team1/tree/c1ad5da47d8f2e9c64a7672d3070986e651655f9/experiments/pi05_latency) is `c1ad5da47d8f2e9c64a7672d3070986e651655f9`. Review differences if the branch has advanced.

The server was already deployed for the owner. **Skip sync** when the deployed version matches. If updating the deployment is authorized, first check the queue and back up any remote edits. From Ubuntu run `bash sync_vla.sh "$NETID"`. This overwrites selected code in `vla/` before checking the queue. It does not install environments, transfer models or submit a GPU job.

## 5. Optional hardware-free inference

This standalone check uses the existing client functions and synthetic black images. It verifies the SSH path, checkpoint loading and response shape only. It never opens a camera or serial device. It **does request one GPU job**. Use it only after section 3 and when inference is authorized. Skip it if going directly to the live menu.

Run from the activated Ubuntu directory. Change `MODEL` to another ID from section 1 if needed.

```bash
MODEL=smol55 python - <<'PY'
import os
import numpy as np
import ubuntu35 as u

name = os.environ["MODEL"]
assert name in u.MODELS
frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(2)]
message = u.packet(frames, np.zeros(6), "red")
with u.connect(os.environ["NETID"]) as proc:
    u.select_model(proc, name, None)
    for i in range(4):
        plan, ms = u.request(proc, message)
        print(name, i + 1, plan.shape, f"{ms:.1f} ms server")
PY
```

Expect a verified checkpoint and four `(50, 6)` replies. Discard all synthetic predictions. Never send them to the robot. Wait for the job to disappear from the queue before starting another session.

## 6. Live camera inference with motion disabled

**On Ubuntu**, close any other camera or serial clients. Locate the devices and the existing follower calibration.

```bash
ls -l /dev/serial/by-id/ /dev/v4l/by-path/
ls ~/.cache/huggingface/lerobot/calibration/robots/so_follower/
cp -n so101.example.json ~/stack35.json
nano ~/stack35.json
```

Set `port` to the follower's serial path, `id` to its calibration filename without `.json`, and `front` and `wrist` to the two matching video capture paths. Use absolute paths. Keep the config outside Git. Leave `min`, `max` and `max_change_per_tick` as JSON `null` for shadow testing. Confirm the recording calibration and camera placement with the operator. The client requests 640 × 480 MJPG at 30 FPS. Use the same follower and units as recording.

**Run this from Ubuntu after the queue check.** The client starts the inference job automatically. Do not start a separate server or second client.

```bash
python ubuntu35.py --netid "$NETID" --config ~/stack35.json --task red --seconds 15 --menu
```

1. Complete SSH verification and wait for Slurm. The launcher takes a submission lock, checks the user's queue, then requests one H100, eight CPUs and 96 GB host memory for up to 35 minutes.
2. Choose `1` for SmolVLA 55k. Choose `red` for red on yellow or `yellow` for yellow on red. Enter accepts the default task.
3. Wait for the verified run and step. A model change can take minutes. Open the printed preview path with `xdg-open` in another terminal while the prompt is open. Verify front on the left and wrist on the right. Only confirm with `y` if correct.
4. Confirm the mode says `SHADOW`. The client reads joint positions, runs three warmups and prints server and capture-to-control latency. No goal positions are sent. Shadow mode requires connected, calibrated hardware.
5. When the trial ends, choose another model or task. Repeating a model keeps it loaded. Switching releases the old model before loading the next one in the same job. The 35-minute limit includes loading and time spent at prompts. Press `q` at the menu to release the allocation.
6. For a single shadow trial replace `--menu` with `--model smol55`, `--model smol20`, `--model pi35` or `--model smol60`. Omitting both flags selects π0.5 35k.

## 7. Supervised motion only

**Stop at shadow mode unless the operator explicitly requests motion.** The operator must verify the robot's calibration, starting pose, workspace, physical cutoff and local movement limits. Follow the [SO-101 hardware guide](https://huggingface.co/docs/lerobot/en/so101). Keep people clear and support the arm during configuration and shutdown because torque can be released. The controller does not detect collisions. A software stop can fail if the process or serial connection stalls.

Set `min`, `max` and `max_change_per_tick` in the local JSON to three independently verified six-number arrays. Each uses this order.

| Index | Joint | Unit |
| --- | --- | --- |
| 0 | shoulder pan | degrees |
| 1 | shoulder lift | degrees |
| 2 | elbow flex | degrees |
| 3 | wrist flex | degrees |
| 4 | wrist roll | degrees |
| 5 | gripper | 0–100 |

The third array limits changes per control tick. Never substitute guessed values or training percentiles. Finish the previous session with `q` and confirm the queue is empty before starting this one.

```bash
python ubuntu35.py --netid "$NETID" --config ~/stack35.json --task red --seconds 3 --menu --execute
```

The first trial of each model and task pair in this menu is shadow-only. After reviewing it, the operator can select the same pair, type `run`, verify the preview and personally type `MOVE` to enable a short trial. Enter at the run prompt repeats shadow mode. Avoid combining single-model mode with `--execute` because it skips the menu's prior shadow requirement. Ctrl+C interrupts the client and attempts cleanup. Use the physical cutoff if necessary.

## 8. Monitor, diagnose and close

Run in a separate Torch shell. The client job name is `vla-live`.

```bash
export PATH="/opt/slurm/bin:$PATH"
squeue -u "$USER" -o "%.18i %.18j %.10T %.10M %.10L %R"
sacct -X -u "$USER" --starttime today -o JobID,JobName,State,Elapsed,ExitCode
```

Record the job ID while active. After `q` or a disconnect, verify that the job has left the queue. If still completing, wait. If a job remains, identify it and consult the owner before taking action. Never issue a blanket cancellation.

| Symptom | What to check |
| --- | --- |
| SSH times out or login repeats | Check NYU network access and use only the newest device prompt. Complete browser sign-in before pressing Enter. |
| Host key changed | Stop and verify with NYU support. Do not disable verification or blindly delete known hosts. |
| Invalid account or allocation | Confirm the active account and your association in the project portal. |
| Missing file or permission denied | Confirm `whoami`, the scratch root and section 1 dependencies. A Git pull cannot restore weights. |
| Queue occupied or lock busy | Check for an existing session, including pending and completing jobs. Wait for it to end. |
| No menu or slow loading | Inspect the Slurm state and reason. A pending allocation has no model process yet. Avoid duplicate launches. |
| Wrong model or unexpected response | Stop and compare the local registry and remote code with the tested revision. |
| Calibration or camera error | Check serial permissions, the calibration ID, capture device paths, frame format and other processes using the devices. |
| Stale frames or late responses | Stay in shadow mode. Investigate camera buffering and network delay. Do not relax timeouts to force a trial. |

### Inference details for debugging

- `ubuntu35.py` sends front and wrist JPEGs resized to 224 × 224, six joint readings and the task string over SSH. No inbound port or separate HTTP server is required.
- `torch_vla.sh session` launches `live.sh`. The selector starts `smol_server.py` or `server.py`. Both average three predictions and apply empirical position and rate limits using `filter_actions.py`.
- The client expects 50 time steps × 6 commands. It requests a fresh plan roughly every 0.5 seconds and skips elapsed actions. Server time excludes the network. Capture-to-control timing includes client processing and transport but excludes camera-internal buffering.
- The client rejects stale camera frames over 100 ms, pending replies over 800 ms during control, expired plans and invalid output. These checks cannot guarantee physical safety.
- For comparisons record model ID, task, trial number, mode, steady-state server and capture-to-control timings, grasp, placement, completion and any intervention. Only mark task success after observing the physical result.

[Repository deployment guide](https://github.com/ahmadssadiq/ROB-6003-Team1/blob/c1ad5da47d8f2e9c64a7672d3070986e651655f9/experiments/pi05_latency/DEPLOY.md) · [NYU project access documentation](https://services.rt.nyu.edu/docs/hpc/getting_started/Slurm_Accounts/hpc_project_management_portal/)
