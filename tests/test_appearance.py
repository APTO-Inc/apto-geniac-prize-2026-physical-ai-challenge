"""Appearance modes: by default only the mug colours vary (Enactic's light and table sheet stay), with the same mug
colours for a seed as before; "all" varies the light and the table too (its look for the v0.1.0 seeds is checked in
test_multi_mug.py)."""

from __future__ import annotations

import numpy as np
import pytest
from geniac_sim.env import GeniacEnv


def _light_and_table(env) -> list[np.ndarray]:
    m, a = env.model, env._appearance
    return [m.light_dir[a.light].copy(), m.light_diffuse[a.light].copy(), m.light_specular[a.light].copy(),
            m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy(), m.mat_rgba[a.table_mat].copy()]


@pytest.mark.parametrize("task", ["table", "circle"])
def test_default_keeps_enactic_light_and_table(task):
    env = GeniacEnv(task, cameras=None)
    a = env._appearance
    enactic = [a.default["light_dir"], a.default["light_diffuse"], a.default["light_specular"],
               a.default["head_ambient"], a.default["head_diffuse"], a.default["table_rgba"]]
    full = GeniacEnv(task, cameras=None, appearance="all")
    for seed in range(40):
        _, info = env.reset(seed=seed)
        assert set(info["appearance"]) == {"mug_rgb"}
        for got, want in zip(_light_and_table(env), enactic):
            assert np.array_equal(got, want), seed
        full.reset(seed=seed)  # "all" varies them, and keeps nothing of the previous episode
        assert not np.array_equal(_light_and_table(full)[0], enactic[0])
        for mat in env._appearance.mats_of_mug[0]:
            assert np.allclose(env.model.mat_rgba[mat, :3], env.look["mug_rgb"])


@pytest.mark.parametrize("n", [1, 2, 3])
def test_mug_colours_are_those_of_v010(n):
    """The default draws the same values as before and keeps the mug colours: a seed gives the same mug colours in
    both modes (and so the same as in v0.1.0, whose full look "all" reproduces)."""
    mugs = GeniacEnv("circle", cameras=None, n_mugs=n)
    full = GeniacEnv("circle", cameras=None, n_mugs=n, appearance="all")
    for seed in list(range(25)) + [2000009, 2100004, 2200007]:
        mugs.reset(seed=seed)
        full.reset(seed=seed)
        key = "mug_rgb" if n == 1 else "mug_rgbs"
        assert mugs.look[key] == full.look[key]  # exact floats
        assert set(mugs.look) == ({"mug_rgb"} if n == 1 else {"mug_rgb", "mug_rgbs"})


def test_appearance_off_and_invalid():
    env = GeniacEnv("table", cameras=None, appearance=False)
    _, info = env.reset(seed=0)
    assert info["appearance"] is None
    a = env._appearance
    assert np.array_equal(env.model.mat_rgba[a.mug_mats], a.default["mug_rgba"])
    with pytest.raises(ValueError):
        GeniacEnv("table", cameras=None, appearance="lights")
