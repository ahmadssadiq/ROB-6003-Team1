"""No robot, credentials, network, checkpoint or GPU needed."""

import io
import json
import unittest
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np
import ubuntu35 as u
from smol_train import chunk


class Offline(unittest.TestCase):
    def test_menu(self):
        from contextlib import nullcontext

        cfg = dict(
            front="f",
            wrist="w",
            port="p",
            min=[0] * 6,
            max=[100] * 6,
            max_change_per_tick=[1] * 6,
        )
        argv = [
            "ubuntu35.py",
            "--menu",
            "--execute",
            "--netid",
            "abc1",
            "--config",
            "cfg",
            "--task",
            "red",
        ]
        answers = ["1", "", "1", "", "run", "1", "yellow", "2", "", "q"]
        with (
            patch("sys.argv", argv),
            patch("builtins.input", side_effect=answers),
            patch.object(u.Path, "read_text", return_value=json.dumps(cfg)),
            patch.object(
                u.Path, "resolve", autospec=True, side_effect=lambda self, strict: self
            ),
            patch.object(u, "connect", return_value=nullcontext(Mock())) as connect,
            patch.object(u, "select_model"),
            patch.object(u, "run_trial", return_value=True) as trial,
        ):
            u.main()
        connect.assert_called_once()
        self.assertEqual(
            [
                (c.args[2].model, c.args[2].task, c.args[2].execute)
                for c in trial.call_args_list
            ],
            [
                ("smol55", "red", False),
                ("smol55", "red", True),
                ("smol55", "yellow", False),
                ("smol20", "red", False),
            ],
        )

    def test_switch(self):
        replies = b"".join(
            f"SELECT\nREADY {path} bounded3\n".encode() for path in u.MODELS.values()
        )
        proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(replies))
        u.expect(proc, b"SELECT")
        current = None
        for name in u.MODELS:
            u.select_model(proc, name, current)
            u.select_model(proc, name, name)
            current = name
        self.assertEqual(
            proc.stdin.getvalue(),
            b"smol55\nUNLOAD\nsmol20\nUNLOAD\npi35\nUNLOAD\nsmol60\n",
        )
        proc.stdout = io.BytesIO(b"READY smol-26935886/step-060000 bounded3\n")
        with self.assertRaises(RuntimeError):
            u.select_model(proc, "smol55", None)

    def test_control_modes(self):
        class Camera:
            @property
            def latest(self):
                return time.monotonic(), np.zeros((480, 640, 3), np.uint8)

        for execute in (False, True):
            robot = Mock()
            robot.get_observation.return_value = {j + ".pos": 50 for j in u.JOINTS}
            robot.send_action.side_effect = lambda x: x
            data = json.dumps(dict(ms=10, actions=np.ones((50, 6)).tolist())).encode()
            proc = SimpleNamespace(
                poll=lambda: None,
                stdin=io.BytesIO(),
                stdout=io.BytesIO((b"RESULT " + data + b"\n") * 6),
            )
            limits = u.envelope(
                dict(min=[0] * 6, max=[100] * 6, max_change_per_tick=[2] * 6)
            )
            args = SimpleNamespace(execute=execute, seconds=0.3, task="red")
            with ThreadPoolExecutor(max_workers=1) as pool:
                u.control(proc, robot, [Camera(), Camera()], args, pool, limits)
            self.assertEqual(robot.send_action.called, execute)
            if execute:
                for call in robot.send_action.call_args_list:
                    self.assertEqual(set(call.args[0].values()), {48})

    def test_wire(self):
        frames = [np.zeros((480, 640, 3), np.uint8)] * 2
        msg = u.packet(frames, np.zeros(6), "yellow")
        self.assertTrue(msg.startswith(b"TRIPLE "))
        self.assertEqual(json.loads(msg[7:])[2], u.TASKS["yellow"])
        for shape in [(50, 6), (49, 6)]:
            data = json.dumps(dict(ms=240, actions=np.ones(shape).tolist())).encode()
            proc = SimpleNamespace(
                stdin=io.BytesIO(), stdout=io.BytesIO(b"RESULT " + data + b"\n")
            )
            if shape == (50, 6):
                plan, ms = u.request(proc, msg)
                self.assertEqual(ms, 240)
                self.assertEqual(plan.shape, shape)
            else:
                with self.assertRaises(ValueError):
                    u.request(proc, msg)

    def test_limits(self):
        lim = u.envelope(dict(min=[0] * 6, max=[100] * 6, max_change_per_tick=[2] * 6))
        x = np.ones(6) * 50
        plan = np.repeat(np.arange(50)[:, None], 6, axis=1) + 40
        np.testing.assert_allclose(u.command(plan, 11 / 30, x, x, lim), 51)
        np.testing.assert_allclose(u.command(plan, 0, x, x, lim), 48)
        with self.assertRaises(TimeoutError):
            u.command(plan, 50 / 30, x, x, lim)
        with self.assertRaises(ValueError):
            u.command(plan, 0, x, x + 20, lim)
        with self.assertRaises(ValueError):
            u.command(plan, 0, x + 70, x, lim)
        with self.assertRaises(ValueError):
            u.vector([np.nan] * 6)
        with self.assertRaises(ValueError):
            u.envelope(dict(min=None, max=None, max_change_per_tick=None))

    def test_stale(self):
        with self.assertRaises(TimeoutError):
            u.capture([SimpleNamespace(latest=(-20, None))] * 2)

    def test_padding(self):
        pos, pad = chunk(np.array([1, 2, 3]), np.array([2, 2, 2, 4, 4]))
        np.testing.assert_array_equal(pos[:, -1], [2, 2, 4])
        np.testing.assert_array_equal((~pad).sum(1), [2, 1, 2])


if __name__ == "__main__":
    unittest.main()
