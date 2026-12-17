"""Template for your own policy. The local evaluation calls ``reset()`` at the start of every episode and ``act()``
every 1/30 s with the observation only (no object poses).

    uv run geniac-eval --policy examples/03_my_policy.py:MyPolicy --task table --episodes 3

This one only holds the start pose with the grippers open. That scores 0 on most layouts, but gets the reach points
(0.15) when a mug comes within 2 cm of a fingertip: on 1 of the 100 table practice seeds and on 18 of the 100 circle
practice seeds (the mug riding the belt passes the hands). Replace ``act`` with your model.
"""

import numpy as np


class MyPolicy:
    def __init__(self):
        # load your model here
        self.start = None

    def reset(self) -> None:
        self.start = None

    def act(self, observation: dict) -> np.ndarray:
        state = observation["state"]  # (16,) left J1-J7, right J1-J7 [rad], left gripper, right gripper
        images = observation["images"]  # "ceiling", "head_left", "head_right", "wrist_left", "wrist_right"
        assert images["head_left"].shape == (720, 1280, 3)
        depth = observation["depth"]["ceiling"]  # (600, 960, 1) uint16, millimetres, aligned to images["ceiling"]
        assert depth.shape == (600, 960, 1)
        if self.start is None:
            self.start = state.copy()
        # (16,) joint targets [rad] and gripper commands (0 open .. 1 firm grip; about 0.66 is closed)
        action = self.start.copy()
        action[14:] = 0.0
        return action
