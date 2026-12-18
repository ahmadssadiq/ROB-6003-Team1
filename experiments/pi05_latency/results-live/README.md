# SO-101 live stacking experiments, December 18, 2026

The physical robot used the 100-episode red/yellow stacking dataset and trained checkpoints from the existing Torch experiments. Both models were tested with the instruction **Stack the red cube on top of the yellow cube.**

## Completed physical trials

| Model | Checkpoint | Torch job | Duration | Plans | Mean server latency (ms) | Mean capture-to-control latency (ms) | Final stack |
|---|---|---:|---:|---:|---:|---:|---|
| SmolVLA | 55,000 steps | 27115871 | 30 s | 59 | 173.84 | 270.99 | Failed |
| SmolVLA | 55,000 steps | 27116650 | 30 s | 59 | 173.30 | 268.23 | Failed |
| Pi0.5 | 35,000 steps | 27117014 | 30 s | 59 | 234.54 | 334.87 | Failed |

SmolVLA averaged 173.57 ms on the GPU and 269.61 ms capture-to-control across its two full trials. Pi0.5 averaged 234.54 ms and 334.87 ms in its one full trial. All three control loops reached their configured time limit without a timeout. SmolVLA ran faster in these observations. Neither model left the red cube stacked on the yellow cube in the final camera images. The limited trial count does not establish a general task-completion rate.

The SmolVLA results ended with the gripper near the yellow cube. Pi0.5 ended with the gripper near the red cube. No frame-by-frame task scoring was recorded, so intermediate grasp or stacking events cannot be determined from the final snapshots alone.

### Final camera views

The base camera is on the left and wrist camera is on the right.

**SmolVLA first full trial (27115871)**

![SmolVLA first trial](frames/smol55-full-result-27115871.jpg)

**SmolVLA second full trial (27116650)**

![SmolVLA second trial](frames/smol55-full-result-27116650.jpg)

**Pi0.5 full trial (27117014)**

![Pi0.5 trial](frames/pi35-full-result-27117014.jpg)

## Experiment configuration

- The Ubuntu client captured two 640 × 480 MJPG streams at 30 FPS and read six calibrated arm positions. The server received two 224 × 224 JPEGs, joint state, and the task instruction over SSH.
- One Torch H100 was allocated at a time. SmolVLA used `smol-26935886/step-055000`; Pi0.5 loaded the base model and verified 80 adapter tensors from `pi05-26803835/step-035000`.
- The control target update loop was 30 Hz, with a new 50 × 6 action plan requested approximately every 0.5 s. Each timed trial was preceded by three warm-up requests, excluded from reported latency.
- The physical trials used the same per-update relative target limits of 3.3° for each revolute joint and 3.3 gripper percentage points. The first full SmolVLA trial used position limits of `[-115, -108.55, -90, -100, -100, 0]` to `[115, 90, 96.86, 100, 160, 100]`. The subsequent SmolVLA and Pi0.5 trials used `[-115, -108.80, -90, -100, -100, 0]` to `[115, 90, 97.11, 100, 160, 100]`. The slight change kept the resting shoulder and elbow within their independently read motor calibration endpoints. These are historical settings for this arm, not universal control limits.
- The camera placement and starting joint configurations varied slightly between attempts. There was no fixed randomization schedule or standardized reset fixture.
- Before enabling motion, the client initialized raw hold targets at the current encoder positions and verified readback. The STS3215 goal-write operation can energize the motors. The operator explicitly supervised motion, and the cleanup disabled torque. Earlier startup attempts were stopped due to a reversed preview, disconnected motor bus, hold-target acknowledgement timeout, or out-of-range starting elbow.
- Server latency measures the remote inference computation. Capture-to-control measures elapsed time including client-side processing and transport. Camera-internal buffering is excluded. Latency samples count accepted plans observed during the control loop, not individual motor commands.

## Files

- [Trial inventory](trials.csv) includes shadow tests, short motion checkout, cancelled jobs, and the three full physical trials.
- [Per-plan latencies](latency-samples.csv) contains every recorded timing sample, grouped by job and trial mode.
- [Latency summary](latency-summary.csv) contains count, mean, median, minimum, and maximum for each timed phase.
- [Raw logs](logs/) preserve the available console output, including aborted attempts, with terminal line endings normalized. The first reversed-camera preview did not have a saved raw log.
- [Camera frames](frames/) contains the available post-trial snapshots, reset previews, corrected camera preview, and two labeled training reference frames. These are snapshots rather than continuous inference video.
- Run `python3 summarize.py` from this directory to regenerate the latency CSV files from the archived logs and trial inventory.
- [Ubuntu client](../ubuntu35.py) contains the hold-target initialization and optional shorter shadow trial used during the experiments. The original Torch server files and checkpoints are referenced in the parent experiment.

A completed Slurm job or a completed control loop indicates that the execution finished. The task outcome is reported separately using the final observed stack.
