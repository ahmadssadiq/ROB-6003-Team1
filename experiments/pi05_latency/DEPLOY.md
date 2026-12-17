# SO-101 stacking with Ï€0.5 on Torch

Use the Ubuntu machine connected to the follower. The client sends two JPEGs, six joint readings and a stacking instruction over SSH. Weights stay on Torch. No inbound listener is needed.

## Install and sync

Use Python 3.12 or 3.13. Start in a fresh directory or switch an existing clean clone to this branch.

```bash
git clone --branch mourya/pi05-latency https://github.com/ahmadssadiq/ROB-6003-Team1.git
cd ROB-6003-Team1/experiments/pi05_latency
python3.12 -m venv ~/.venvs/stack35
source ~/.venvs/stack35/bin/activate
python -m pip install 'lerobot[feetech]==0.7.1' av duckdb
python test_vla.py
bash test_queue.sh
export NETID=at7382
bash sync_vla.sh "$NETID"
```

Both SSH commands require a previously verified host key. On a new machine use the [NYU connection guide](https://services.rt.nyu.edu/docs/hpc/tutorial_intro_shell_hpc/connecting_to_hpc/) and confirm the fingerprint with NYU. Complete device verification only for your own session. Sync stages the deployment code under /scratch/$USER/roomrunner_latency/vla, then checks the required files and queue without submitting a job.

## Switch checkpoints in one GPU job

For an existing Ubuntu checkout, run `git switch mourya/pi05-latency` and `git pull --ff-only` first. Use the commands below from experiments/pi05_latency with the virtual environment active. If Torch has already been synced for this version, skip the sync step. Keep the device config outside Git.

| Menu | --model | Run | Step |
| --- | --- | --- | --- |
| 1 | smol55 | smol-26935886 | 55,000 |
| 2 | smol20 | smol-26842985 | 20,000 |
| 3 | pi35 | pi05-26803835 | 35,000 |
| 4 | smol60 | smol-26935886 | 60,000 |

The menu uses a single SSH session and a single H100 allocation for up to 35 minutes. Each trial ends and closes the devices before the menu returns. Selecting the same model keeps its weights loaded. Changing models unloads the previous process before starting the next. Wait for the verified path before confirming the camera preview. Select q when finished to release the allocation promptly. If SSH drops, check `squeue -u "$USER"` on Torch before restarting.

SmolVLA uses smol-env, each run's state and action means and standard deviations, and front/wrist as camera1/camera2. π0.5 uses env, base weights, the 35k adapter and training quantiles. Both average three predictions and apply training_limits.npy without smoothing.

## Shadow test

Stop other programs using the serial port or cameras. Confirm the follower calibration, camera placement and units match recording. The first five axes use degrees and the gripper uses 0â€“100. The [LeRobot SO-101 guide](https://huggingface.co/docs/lerobot/en/so101) covers calibration. The client will not recalibrate.

```bash
ls -l /dev/serial/by-id /dev/v4l/by-path
ls ~/.cache/huggingface/lerobot/calibration/robots/so_follower/
cp so101.example.json ~/stack35.json
nano ~/stack35.json
python ubuntu35.py --netid "$NETID" --config ~/stack35.json --task red --seconds 15 --menu
```

Choose 1–4, then red or yellow. Press Enter to use the default task. For one trial replace --menu with --model smol55 or another ID above. Omitting both selects pi35 for compatibility.

Set the follower port, calibration ID (file stem), and front and wrist camera paths. Use 640Ã—480 MJPG at 30 FPS. Leave the three limit fields null for shadow testing. Red means red on yellow. Yellow means yellow on red.

The client requests one H100 only when your queue is empty. Inspect the temporary preview using xdg-open in another terminal and verify front on the left and wrist on the right. Shadow mode reads positions without configuring the motors or sending targets. Check latency after three warmups.

The control loop requests a new plan about every 0.5 seconds and skips actions based on time since the older camera frame arrived. Timestamps exclude camera-internal buffering. The client stops on missing frames, frames older than 100 ms, invalid results, expired plans, SSH exit or a pending response older than 800 ms.

## Supervised motion

Enter independently verified min, max and max_change_per_tick arrays in ~/stack35.json. Each requires six values ordered shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper. Movement per tick is limited relative to measured and previously commanded positions. Training data cannot establish mechanical limits or prevent collisions.

Verify the start pose and physical stop. Keep people clear and support the arm because configuration and shutdown can release torque. After a successful shadow test, a supervised trial requires both --execute and typing MOVE.

```bash
python ubuntu35.py --netid "$NETID" --config ~/stack35.json --task red --seconds 3 --menu --execute
```

In this menu, the first trial for each model and task pair runs in shadow mode. Inspect the results, then select the same pair and type run to request motion. Confirm the preview and type MOVE only when ready. Enter at the run prompt repeats shadow mode. Single-trial --model mode does not enforce a prior shadow trial.

Ctrl+C exits and attempts to disable torque in motion mode. A stalled serial connection or crash can defeat cleanup. Keep the physical cutoff available. Check your queue after disconnecting.

## SmolVLA on Torch

After syncing, open the [Torch shell](https://ood.torch.hpc.nyu.edu/). Stage uses env/bin/python and env/bin/uv, creates an isolated smol-env, and downloads [SmolVLA base](https://huggingface.co/lerobot/smolvla_base) and its processor. Compute jobs run offline. Allow space for the environment, model and eight full policy checkpoints.

```bash
cd /scratch/$USER/roomrunner_latency
bash vla/torch_vla.sh stage
PI05_RUN=runs/pi05-26803835 smol-env/bin/python vla/smol_train.py --check
bash vla/torch_vla.sh smoke
squeue -u "$USER"
```

Replace JOBID with the smoke job ID. Confirm that four updates, validation and checkpoint saving completed successfully.

```bash
sacct -X -j JOBID -o JobID,State,Elapsed,ExitCode
tail -30 smol-JOBID.log
cat runs/smol-JOBID/best.txt
```

Once the smoke job has passed and inference has exited, launch with `bash vla/torch_vla.sh train`. Each launch checks squeue under a shared submission lock. The full run defaults to one H100, batch 16, 20,000 updates and validation every 2,500 steps. It trains the expert and projections with the VLM frozen. Front and wrist map to camera1 and camera2. State and action means and standard deviations come from training frames alone.

The 80/10/10 split must match Ï€0.5. Validation masks padded actions and uses 32 fixed starts per validation episode. Keep stats.json and splits.json with the policy. best.txt tracks lowest validation flow loss. Compare models later using the same held-out action metric.

## Continue SmolVLA from 20k to 60k

The original run smol-26842985 saved weights only. The continuation initializes AdamW afresh with a 500-update warmup from 2.5e-6 to 1e-5, then cosine decay to 1e-6. It keeps batch size 16. New checkpoints include progress.pt with optimizer and random states.

For a new continuation, copy smol60.sh, smol_train.py, smol_validation.py, roomrunner_data.py and filter_actions.py together into a new directory in Torch scratch. Run `bash smol60.sh check` there first. Use `bash smol60.sh submit` once when the queue is empty. It writes to runs/smol-JOBID under roomrunner_latency and links the 20k baseline from the original run.

The initial evaluation and every 5,000 updates thereafter use all 7,870 validation starts. best.txt tracks minimum bounded_pct in validation.jsonl. This is mean absolute action error as a percentage of each joint's training 1stâ€“99th percentile span after averaging three predictions and applying empirical position and rate limits. Invalid offsets past episode ends are excluded. The file also records the first command, first 15 commands, per-joint and per-episode errors, hold baseline and flow loss. The 10 test episodes remain separate.

## Prior comparison

The results35 directory contains summaries from job 26826918. With averaging and empirical limits, the 35k checkpoint averaged 6.189% normalized action error across 347,950 valid frame-offset pairs. The previous filtered_triple timings used extra smoothing and a Windows laptop. Measure Ubuntu latency afresh. Offline replay cannot confirm physical success.
