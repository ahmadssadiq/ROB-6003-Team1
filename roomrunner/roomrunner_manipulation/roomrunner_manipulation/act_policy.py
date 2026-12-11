"""A trained LeRobot ACT policy, run step by step from ROS data (pick_place_server mode "act").

    policy = ActPolicy("~/roomrunner_data/act_pick/checkpoints/last/pretrained_model")
    policy.cameras                       # e.g. ["front", "wrist"]: the images it was trained with
    policy.reset()                       # before each pick
    command = policy.step({"front": rgb, "wrist": rgb}, arm_state)   # 6 values, the same layout as arm_state

Compatibility with the recordings (checked, LeRobot 0.6.2): the dataset was recorded with so101_follower, ROS
reads the arm with LeKiwi in robot_node. Both use degrees for the five joints and 0..100 % for the gripper
(use_degrees True), the same calibration (lekiwi_arm is copied from lekiwi.json, robot_node's id "lekiwi") and
the same joint order (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper). So
observation.state = /arm_state and the action = /arm_commands, unchanged. Images: RGB, the size and camera
names of the recording (il_pick.yaml cameras); ROS gives BGR, the caller converts.

LeRobot and torch are imported here only, so the rest of the package (and its tests) does not need them.
"""
from pathlib import Path

import numpy as np

STATE = "observation.state"
IMAGE_PREFIX = "observation.images."


class ActPolicy:
    def __init__(self, path, device="cpu", task="Pick up the object"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.common.control_utils import predict_action
        path = str(Path(path).expanduser())
        self.config = PreTrainedConfig.from_pretrained(path)
        self.config.pretrained_path = path
        self.policy = get_policy_class(self.config.type).from_pretrained(path)
        self.policy.eval()
        self.device = torch.device(device)
        self.policy.to(self.device)
        self.pre, self.post = make_pre_post_processors(
            self.config, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}})
        self.predict = predict_action
        self.task = task
        self.cameras = [k[len(IMAGE_PREFIX):] for k in self.config.input_features if k.startswith(IMAGE_PREFIX)]
        self.image_shapes = {k[len(IMAGE_PREFIX):]: tuple(v.shape) for k, v in self.config.input_features.items()
                             if k.startswith(IMAGE_PREFIX)}

    def reset(self):
        """Forget the action chunk of the previous pick."""
        self.policy.reset()

    def needs_images(self):
        """True when the next step runs the network (its action chunk is used up); otherwise step() only takes
        the next queued action and ignores the images and the arm state."""
        queue = getattr(self.policy, "_action_queue", None)
        return queue is None or len(queue) == 0

    def step(self, images, arm_state):
        """One control step: images {camera: H x W x 3 uint8 RGB}, arm_state 6 floats -> 6 floats.

        ACT predicts n_action_steps (100) actions at once and plays them one per step. Only the step that
        predicts needs the pictures: the others take the next queued action directly. Going through the full
        pipeline every step (image conversion and normalization of two 640 x 480 pictures) took ~0.14 s per
        step on the mini PC, 4 steps/s instead of the recording's 30, so a 15 s pick ran only ~12 % of the
        trained motion."""
        if not self.needs_images():
            import torch
            with torch.inference_mode():
                action = self.post(self.policy._action_queue.popleft())
            return [float(v) for v in np.asarray(action.cpu()).reshape(-1)]
        missing = [c for c in self.cameras if c not in images]
        if missing:
            raise ValueError(f"the policy needs the {missing} camera(s)")
        observation = {STATE: np.asarray(arm_state, np.float32)}
        for name in self.cameras:
            observation[IMAGE_PREFIX + name] = np.ascontiguousarray(images[name], np.uint8)   # torch needs positive strides (BGR->RGB flips are views)
        action = self.predict(observation, self.policy, self.device, self.pre, self.post, use_amp=False,
                              task=self.task, robot_type="so101_follower")
        return [float(v) for v in np.asarray(action.cpu()).reshape(-1)]
