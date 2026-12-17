"""Unit tests for the mug-on-coaster episode scorer.

Run from the repository root:

    uv run pytest tests/test_scoring.py -q
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch

from geniac_sim.scoring import (
    EpisodeScorer,
    ScoringCfg,
    handle_fraction,
    heading_deg,
    hold_steps,
    horizontal_direction_error_deg,
    place_fraction,
    quat_x_axis,
    quat_z_axis,
    tilt_deg,
    wrap_to_180,
)

# --------------------------------------------------------------------------- #
# Scene used by the tests
# --------------------------------------------------------------------------- #

# The stage tests below use only lift, place, upright and handle (weights 0.3, 0.4, 0.1, 0.2); reach, grasp and the
# time bonus have their own tests with the default weights at the end of this file.
CFG = ScoringCfg(w_reach=0.0, w_grasp=0.0, w_lift=0.3, w_place=0.4, w_upright=0.1, w_handle=0.2, w_time=0.0)
HZ = 30  # control rate, unless a test says otherwise
DT = 1.0 / HZ
ONE_S = HZ  # control steps in exactly 1.0 s
TABLE_Z = 0.72  # not 0, so that mixing up world height and height above the table fails
COASTER_XY = (0.45, -0.12)
COASTER_TOP_Z = TABLE_Z + CFG.coaster_thickness
START_XY = (0.30, 0.15)  # where the mug stands on the table at the start
MUG_RADIUS = 0.04

Quat = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]
IDENTITY: Quat = (1.0, 0.0, 0.0, 0.0)


def approx(value: float) -> object:
    return pytest.approx(value, abs=1e-6)


# Quaternion arithmetic in plain Python, independent of the code under test.


def quat_about(axis: str, deg: float) -> Quat:
    """Rotation by ``deg`` about the world axis "x", "y" or "z"."""
    half = math.radians(deg) / 2.0
    s = math.sin(half)
    return (math.cos(half), s * (axis == "x"), s * (axis == "y"), s * (axis == "z"))


def quat_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def rotate(q: Quat, v: Vec3) -> Vec3:
    _, x, y, z = quat_mul(quat_mul(q, (0.0, *v)), (q[0], -q[1], -q[2], -q[3]))
    return (x, y, z)


@dataclasses.dataclass(frozen=True)
class Sample:
    """What the simulator reports for one environment at one control step."""

    mug_pos: Vec3
    mug_quat: Quat = IDENTITY
    lin_vel: Vec3 = (0.0, 0.0, 0.0)
    ang_vel: Vec3 = (0.0, 0.0, 0.0)
    gripper_clear: bool = True
    coaster_quat: Quat = IDENTITY


def on_table(xy: tuple[float, float] = START_XY) -> Sample:
    """Mug standing on the table, released."""
    return Sample(mug_pos=(xy[0], xy[1], TABLE_Z))


def held(height: float = 0.10) -> Sample:
    """Mug held still in the gripper, its bottom ``height`` above the table."""
    return Sample(mug_pos=(START_XY[0], START_XY[1], TABLE_Z + height), gripper_clear=False)


def on_coaster(yaw_deg: float = 0.0, offset: tuple[float, float] = (0.0, 0.0), **overrides: object) -> Sample:
    """Mug standing upright on the coaster, released, handle at ``yaw_deg``."""
    pos = (COASTER_XY[0] + offset[0], COASTER_XY[1] + offset[1], COASTER_TOP_Z)
    return Sample(mug_pos=pos, mug_quat=quat_about("z", yaw_deg), **overrides)


def center_over_coaster(height: float, quat: Quat = IDENTITY) -> Sample:
    """Mug with orientation ``quat`` whose centre is ``height`` above the middle of the coaster top."""
    body_axis = rotate(quat, (0.0, 0.0, 1.0))
    center = (COASTER_XY[0], COASTER_XY[1], COASTER_TOP_Z + height)
    pos = tuple(c - 0.5 * CFG.mug_height * a for c, a in zip(center, body_axis, strict=True))
    return Sample(mug_pos=pos, mug_quat=quat)


def on_its_side() -> Sample:
    return center_over_coaster(MUG_RADIUS, quat_about("y", 90.0))


def upside_down() -> Sample:
    return center_over_coaster(0.5 * CFG.mug_height, quat_about("x", 180.0))


def pushed_onto_coaster(steps: int = ONE_S) -> list[Sample]:
    """The mug slides along the table from its start position onto the coaster."""
    dx, dy = COASTER_XY[0] - START_XY[0], COASTER_XY[1] - START_XY[1]
    duration = steps * DT
    samples = []
    for k in range(1, steps + 1):
        f = k / steps
        z = COASTER_TOP_Z if f > 0.8 else TABLE_Z
        samples.append(
            Sample(
                mug_pos=(START_XY[0] + f * dx, START_XY[1] + f * dy, z),
                lin_vel=(dx / duration, dy / duration, 0.0),
                gripper_clear=False,
            )
        )
    return samples


LIFT = [held()] * ONE_S  # a lift held for exactly lift_hold_s


def lift_then(sample: Sample, steps: int = ONE_S) -> list[Sample]:
    """A valid lift followed by ``steps`` control steps of ``sample`` (1.0 s by default)."""
    return LIFT + [sample] * steps


def step(scorer: EpisodeScorer, samples: list[Sample], action: torch.Tensor | None = None) -> None:
    """Feed one control step; ``samples[i]`` belongs to environment i."""

    def rows(values: list[tuple[float, ...]]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32, device=scorer.device)

    scorer.update(
        mug_pos_w=rows([s.mug_pos for s in samples]),
        mug_quat_w=rows([s.mug_quat for s in samples]),
        mug_lin_vel_w=rows([s.lin_vel for s in samples]),
        mug_ang_vel_w=rows([s.ang_vel for s in samples]),
        coaster_pos_w=rows([(COASTER_XY[0], COASTER_XY[1], TABLE_Z)] * len(samples)),
        coaster_quat_w=rows([s.coaster_quat for s in samples]),
        table_z=TABLE_Z,
        gripper_clear=torch.tensor([s.gripper_clear for s in samples], device=scorer.device),
        action=action,
    )


def run(episodes: list[list[Sample]], dt: float = DT, cfg: ScoringCfg = CFG) -> dict[str, torch.Tensor]:
    """Run equally long episodes as one batch and return the final result."""
    scorer = EpisodeScorer(cfg, num_envs=len(episodes), dt=dt, device="cpu")
    for samples in zip(*episodes, strict=True):
        step(scorer, list(samples))
    return scorer.result()


def run_one(episode: list[Sample], dt: float = DT, cfg: ScoringCfg = CFG) -> dict[str, float]:
    """Run a single episode and return its result as plain Python values."""
    return {key: value.item() for key, value in run([episode], dt=dt, cfg=cfg).items()}


# --------------------------------------------------------------------------- #
# Lift
# --------------------------------------------------------------------------- #


def test_never_lifted_scores_zero():
    result = run_one([on_table()] * (3 * ONE_S))
    assert result["score"] == 0.0
    assert result["lifted"] is False
    assert result["placed"] is False
    assert result["steps"] == 3 * ONE_S


def test_lift_below_the_height_threshold_scores_zero():
    assert run_one([held(height=0.049)] * (3 * ONE_S))["score"] == 0.0


def test_lift_one_step_short_of_the_hold_time_scores_zero():
    result = run_one([held()] * (ONE_S - 1) + [on_table()])
    assert result["score"] == 0.0
    assert result["lifted"] is False


def test_lift_for_exactly_the_hold_time_scores_lift():
    result = run_one([held()] * ONE_S + [on_table()])
    assert result["score"] == approx(0.3)
    assert result["lifted"] is True
    assert result["placed"] is False


# At 49, 98 and 197 Hz, 1.0 / dt rounds to slightly more than the rate in floating point.
@pytest.mark.parametrize("hz", [20, 30, 49, 50, 60, 98, 100, 120, 197, 240])
def test_exact_hold_time_passes_at_any_control_rate(hz: int):
    assert run_one([held()] * (hz - 1), dt=1.0 / hz)["score"] == 0.0
    assert run_one([held()] * hz, dt=1.0 / hz)["score"] == approx(0.3)


def test_interrupted_lift_restarts_the_hold_timer():
    start = [held()] * (ONE_S - 1) + [held(height=0.04)]
    assert run_one(start + [held()] * (ONE_S - 1))["score"] == 0.0
    assert run_one(start + [held()] * ONE_S)["score"] == approx(0.3)


def test_lift_is_kept_for_the_rest_of_the_episode():
    assert run_one(LIFT + [on_table()] * (5 * ONE_S))["score"] == approx(0.3)


# --------------------------------------------------------------------------- #
# Place, upright and handle
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("error_deg", "expected_score"),
    [(0.0, 1.0), (10.0, 1.0), (27.5, 0.9), (45.0, 0.8), (90.0, 0.8), (180.0, 0.8)],
)
def test_lift_then_upright_place_scores_by_handle_error(error_deg: float, expected_score: float):
    result = run_one(lift_then(on_coaster(yaw_deg=error_deg)))
    assert result["score"] == approx(expected_score)
    assert result["score"] <= 1.0  # exactly, not just within the float tolerance
    assert result["lifted"] is True
    assert result["placed"] is True
    assert result["upright"] is True
    assert result["handle_error_deg"] == pytest.approx(error_deg, abs=1e-3)
    assert result["handle_frac"] == approx((expected_score - 0.8) / 0.2)


def test_perfect_episode_scores_exactly_one():
    assert run_one(lift_then(on_coaster()))["score"] == 1.0


@pytest.mark.parametrize("error_deg", [10.0, 20.0, 27.5, 40.0])
def test_negative_and_positive_handle_errors_score_the_same(error_deg: float):
    expected_score = 0.8 + 0.2 * min(1.0, (45.0 - error_deg) / 35.0)
    for sign in (+1.0, -1.0):
        result = run_one(lift_then(on_coaster(yaw_deg=sign * error_deg)))
        assert result["handle_error_deg"] == pytest.approx(error_deg, abs=1e-3)
        assert result["score"] == approx(expected_score)


def test_handle_error_is_measured_from_the_direction_mark():
    sample = on_coaster(yaw_deg=100.0, coaster_quat=quat_about("z", 90.0))
    result = run_one(lift_then(sample))
    assert result["handle_error_deg"] == pytest.approx(10.0, abs=1e-3)
    assert result["score"] == approx(1.0)


def test_handle_error_wraps_around():
    sample = on_coaster(yaw_deg=170.0, coaster_quat=quat_about("z", -170.0))
    result = run_one(lift_then(sample))
    assert result["handle_error_deg"] == pytest.approx(20.0, abs=1e-3)
    assert result["score"] == approx(0.8 + 0.2 * (45.0 - 20.0) / 35.0)


def test_pushed_onto_the_coaster_counts_as_placed():
    # Outcome scoring: a mug that ends up on the coaster, upright and released is placed, lifted or not.
    result = run_one([on_table()] * ONE_S + pushed_onto_coaster() + [on_coaster()] * (2 * ONE_S))
    assert result["lifted"] is False
    assert result["placed"] is True and result["upright"] is True
    assert result["score"] == approx(0.7)  # place 0.4 + upright 0.1 + handle 0.2, no lift


def test_placed_then_knocked_off_keeps_only_the_lift():
    scorer = EpisodeScorer(CFG, num_envs=1, dt=DT, device="cpu")
    for sample in lift_then(on_coaster(), steps=2 * ONE_S):
        step(scorer, [sample])
    assert scorer.result()["score"].item() == approx(1.0)

    for sample in [on_table()] * 5:
        step(scorer, [sample])
    result = {key: value.item() for key, value in scorer.result().items()}
    assert result["score"] == approx(0.3)
    assert result["lifted"] is True
    assert result["placed"] is False
    assert result["upright"] is False
    assert result["handle_frac"] == 0.0
    assert math.isnan(result["handle_error_deg"])
    assert math.isnan(result["time_to_place_s"])


def test_on_its_side_on_the_coaster_scores_lift_and_place():
    result = run_one(lift_then(on_its_side()))
    assert result["score"] == approx(0.7)
    assert result["placed"] is True
    assert result["upright"] is False
    assert result["handle_frac"] == 0.0
    assert math.isnan(result["handle_error_deg"])


def test_place_position_is_measured_at_the_mug_centre_not_its_origin():
    # Same mug on its side, but with its bottom face over the coaster centre:
    # the mug centre is then half a mug height (5.25 cm) off.
    side = quat_about("y", 90.0)
    sample = Sample(mug_pos=(COASTER_XY[0], COASTER_XY[1], COASTER_TOP_Z + MUG_RADIUS), mug_quat=side)
    result = run_one(lift_then(sample))
    assert result["place_dist"] == pytest.approx(0.0525, abs=1e-4)
    assert result["placed"] is False and result["upright"] is False
    assert result["place_frac"] == pytest.approx((0.06 - 0.0525) / 0.05, abs=1e-3)
    assert result["score"] == pytest.approx(0.3 + 0.4 * result["place_frac"], abs=1e-4)


def test_upside_down_on_the_coaster_scores_lift_and_place():
    result = run_one(lift_then(upside_down()))
    assert result["score"] == approx(0.7)
    assert result["placed"] is True
    assert result["upright"] is False


@pytest.mark.parametrize(("tilt", "expected_score"), [(14.0, 1.0), (16.0, 0.7)])
def test_upright_threshold(tilt: float, expected_score: float):
    sample = center_over_coaster(0.5 * CFG.mug_height, quat_about("y", tilt))
    assert run_one(lift_then(sample))["score"] == approx(expected_score)


def test_gripper_never_clear_scores_only_the_lift():
    result = run_one(lift_then(on_coaster(gripper_clear=False), steps=3 * ONE_S))
    assert result["score"] == approx(0.3)
    assert result["placed"] is False


@pytest.mark.parametrize(
    "motion",
    [
        {"lin_vel": (0.02, 0.0, 0.0)},
        {"lin_vel": (0.008, 0.008, 0.0)},  # each component below the limit, the speed above it
        {"ang_vel": (0.0, 0.0, 0.2)},
        {"ang_vel": (0.08, 0.08, 0.0)},
    ],
)
def test_moving_mug_scores_only_the_lift(motion: dict[str, Vec3]):
    assert run_one(lift_then(on_coaster(**motion), steps=3 * ONE_S))["score"] == approx(0.3)


def test_motion_below_the_rest_limits_still_counts_as_placed():
    sample = on_coaster(lin_vel=(0.009, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.09))
    assert run_one(lift_then(sample))["score"] == approx(1.0)


# Upright with the handle at the mark: lift 0.3, then place_frac * (place 0.4 + upright 0.1 + handle 0.2).
@pytest.mark.parametrize(
    ("offset", "place_frac", "placed"),
    [
        ((0.009, 0.0), 1.0, True),
        ((0.0, -0.009), 1.0, True),
        ((0.011, 0.0), 0.98, False),  # just past the full-credit distance
        ((0.0, -0.035), 0.5, False),  # halfway between 1 and 6 cm
        ((0.035 * math.sqrt(0.5), 0.035 * math.sqrt(0.5)), 0.5, False),  # the distance counts, not each axis
        ((0.055, 0.0), 0.1, False),  # close to the zero-credit distance
        ((0.0599, 0.0), 0.002, False),
        ((0.06, 0.0), 0.0, False),
        ((0.0, 0.08), 0.0, False),
    ],
)
def test_place_credit_falls_linearly_from_1_to_6_cm(offset: tuple[float, float], place_frac: float, placed: bool):
    result = run_one(lift_then(on_coaster(offset=offset)))
    assert result["place_frac"] == pytest.approx(place_frac, abs=1e-3)
    assert result["placed"] is placed
    assert result["score"] == pytest.approx(0.3 + place_frac * 0.7, abs=1e-3)


def test_partial_place_scales_the_time_bonus():
    cfg = dataclasses.replace(CFG, w_time=0.25)
    result = run_one(lift_then(on_coaster(offset=(0.035, 0.0))), cfg=cfg)
    assert result["time_frac"] == pytest.approx(1.0)
    assert result["score"] == pytest.approx(0.3 + 0.5 * (0.4 + 0.1 + 0.2 + 0.25), abs=1e-3)


@pytest.mark.parametrize(
    ("center_height", "expected_score"),
    [(0.0425, 1.0), (0.059, 1.0), (0.061, 0.3), (-0.001, 1.0), (-0.003, 0.3)],
)
def test_place_window_on_the_centre_height(center_height: float, expected_score: float):
    assert run_one(lift_then(center_over_coaster(center_height)))["score"] == approx(expected_score)


def test_interrupted_place_restarts_the_hold_timer():
    bumped = on_coaster(lin_vel=(0.05, 0.0, 0.0))
    start = lift_then(on_coaster(), steps=ONE_S - 1) + [bumped]
    assert run_one(start + [on_coaster()] * (ONE_S - 1))["score"] == approx(0.3)

    result = run_one(start + [on_coaster()] * ONE_S)
    assert result["score"] == approx(1.0)
    # 1 s lift + 29 steps + 1 bumped step + 1 s of rest = 3.0 s.
    assert result["time_to_place_s"] == pytest.approx(3.0, abs=1e-5)


def test_placed_now_turns_true_on_exactly_the_expected_step():
    scorer = EpisodeScorer(CFG, num_envs=1, dt=DT, device="cpu")
    for sample in LIFT:
        step(scorer, [sample])
        assert not scorer.placed_now.item()

    for k in range(1, ONE_S + 1):
        step(scorer, [on_coaster()])
        assert scorer.placed_now.item() == (k == ONE_S)
    assert scorer.result()["time_to_place_s"].item() == pytest.approx(2.0, abs=1e-5)

    # Resting longer keeps it placed and does not change the time.
    for _ in range(10):
        step(scorer, [on_coaster()])
    assert scorer.placed_now.item()
    assert scorer.result()["time_to_place_s"].item() == pytest.approx(2.0, abs=1e-5)


def test_thresholds_and_weights_come_from_the_cfg():
    cfg = dataclasses.replace(
        CFG, lift_hold_s=0.5, place_hold_s=2.0, w_lift=0.25, w_place=0.25, w_upright=0.25, w_handle=0.25
    )
    half_s_lift = [held()] * (ONE_S // 2)
    resting = on_coaster(yaw_deg=27.5)
    assert run_one(half_s_lift + [resting] * (2 * ONE_S - 1), cfg=cfg)["score"] == approx(0.25)
    assert run_one(half_s_lift + [resting] * (2 * ONE_S), cfg=cfg)["score"] == approx(0.875)


# --------------------------------------------------------------------------- #
# Batching and reset
# --------------------------------------------------------------------------- #

MIXED_CASES: list[tuple[list[Sample], float]] = [
    ([on_table()] * (3 * ONE_S), 0.0),
    (lift_then(on_table()), 0.3),
    (lift_then(on_coaster()), 1.0),
    (lift_then(on_coaster(yaw_deg=27.5)), 0.9),
    (lift_then(on_coaster(yaw_deg=-90.0)), 0.8),
    (lift_then(on_its_side()), 0.7),
    (lift_then(upside_down()), 0.7),
    (lift_then(on_coaster(gripper_clear=False)), 0.3),
    (lift_then(on_coaster(offset=(0.011, 0.0))), 0.986),
    (pushed_onto_coaster() + [on_coaster()] * (2 * ONE_S), 0.7),
    (lift_then(on_coaster(), steps=2 * ONE_S) + [on_table()] * 5, 0.3),
]


def test_batch_of_mixed_cases_matches_separate_runs():
    length = max(len(episode) for episode, _ in MIXED_CASES)
    episodes = [episode + [episode[-1]] * (length - len(episode)) for episode, _ in MIXED_CASES]
    expected_scores = [score for _, score in MIXED_CASES]

    batched = run(episodes)
    assert batched["score"].tolist() == [approx(score) for score in expected_scores]

    for i, episode in enumerate(episodes):
        single = run([episode])
        for key, value in single.items():
            if value.dtype == torch.float32:
                torch.testing.assert_close(batched[key][i : i + 1], value, rtol=0.0, atol=1e-6, equal_nan=True)
            else:
                assert torch.equal(batched[key][i : i + 1], value), key


def test_reset_clears_only_the_selected_envs():
    scorer = EpisodeScorer(CFG, num_envs=3, dt=DT, device="cpu")
    for sample in lift_then(on_coaster()):
        step(scorer, [sample] * 3, action=torch.zeros(3, 2))

    scorer.reset(torch.tensor([1]))
    result = scorer.result()
    assert result["score"].tolist() == [approx(1.0), 0.0, approx(1.0)]
    assert result["lifted"].tolist() == [True, False, True]
    assert result["placed"].tolist() == [True, False, True]
    assert result["steps"].tolist() == [2 * ONE_S, 0, 2 * ONE_S]
    assert [math.isnan(t) for t in result["time_to_place_s"].tolist()] == [False, True, False]
    assert [math.isnan(j) for j in result["mean_sq_jerk"].tolist()] == [False, True, False]
    assert scorer.placed_now.tolist() == [True, False, True]

    # The reset env starts over: resting on the coaster earns place, upright and handle again, not the lift.
    for _ in range(2 * ONE_S):
        step(scorer, [on_coaster()] * 3)
    assert scorer.result()["score"].tolist() == [approx(1.0), approx(0.7), approx(1.0)]

    scorer.reset([0, 2])
    assert scorer.result()["steps"].tolist() == [0, 2 * ONE_S, 0]
    scorer.reset()
    assert scorer.result()["score"].tolist() == [0.0, 0.0, 0.0]
    assert scorer.result()["steps"].tolist() == [0, 0, 0]


def test_result_before_the_first_step():
    result = EpisodeScorer(CFG, num_envs=2, dt=DT, device="cpu").result()
    assert result["score"].tolist() == [0.0, 0.0]
    assert result["steps"].tolist() == [0, 0]
    assert not result["lifted"].any() and not result["placed"].any() and not result["upright"].any()
    assert result["handle_error_deg"].isnan().all()
    assert result["time_to_place_s"].isnan().all()
    assert result["mean_sq_jerk"].isnan().all()


def test_table_height_may_be_a_float_or_a_tensor():
    def score_with(table_z: float | torch.Tensor) -> list[float]:
        scorer = EpisodeScorer(CFG, num_envs=2, dt=DT, device="cpu")
        zeros = torch.zeros(2, 3)
        identity = torch.tensor([IDENTITY, IDENTITY])
        for _ in range(ONE_S):
            scorer.update(
                mug_pos_w=torch.tensor([[0.0, 0.0, 0.56], [0.0, 0.0, 0.56]]),
                mug_quat_w=identity,
                mug_lin_vel_w=zeros,
                mug_ang_vel_w=zeros,
                coaster_pos_w=zeros,
                coaster_quat_w=identity,
                table_z=table_z,
                gripper_clear=torch.tensor([False, False]),
            )
        return scorer.result()["score"].tolist()

    assert score_with(0.5) == [approx(0.3), approx(0.3)]
    assert score_with(torch.tensor([0.5, 0.52])) == [approx(0.3), 0.0]
    with pytest.raises(ValueError):
        score_with(torch.tensor([[0.5], [0.5]]))


def test_wrong_input_shape_is_rejected():
    scorer = EpisodeScorer(CFG, num_envs=2, dt=DT, device="cpu")
    with pytest.raises(ValueError):
        step(scorer, [on_table()])  # one environment's worth of data for two environments
    with pytest.raises(ValueError):
        step(scorer, [on_table()] * 2, action=torch.zeros(2))  # action must be (N, A)
    assert scorer.result()["steps"].tolist() == [0, 0]  # a rejected call does not advance the episode


def test_works_inside_and_outside_inference_mode():
    scorer = EpisodeScorer(CFG, num_envs=2, dt=DT, device="cpu")
    with torch.inference_mode():
        for sample in lift_then(on_coaster()):
            step(scorer, [sample] * 2, action=torch.zeros(2, 2))
        assert scorer.result()["score"].tolist() == [approx(1.0), approx(1.0)]
    scorer.reset([0])
    step(scorer, [on_coaster()] * 2, action=torch.zeros(2, 2))
    assert scorer.result()["score"].tolist() == [0.0, approx(1.0)]


def test_runs_on_an_accelerator():
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        pytest.skip("no accelerator on this machine")
    scorer = EpisodeScorer(CFG, num_envs=2, dt=DT, device=device)
    for sample in lift_then(on_coaster(yaw_deg=27.5)):
        step(scorer, [sample, on_table()], action=torch.zeros(2, 2, device=device))
    result = scorer.result()
    assert result["score"].device.type == device
    assert result["score"].tolist() == [pytest.approx(0.9, abs=1e-5), 0.0]


# --------------------------------------------------------------------------- #
# Control rate
# --------------------------------------------------------------------------- #


def pick_and_place_at(t: float, hover_s: float, yaw_deg: float) -> Sample:
    """State of one pick-and-place motion at time ``t`` seconds.

    The mug rises 11 cm in 0.5 s, is carried over the coaster during
    ``hover_s``, descends in 0.5 s, and is released 0.33 s after touching down.
    """
    top = 0.11
    rise_end = 0.5
    hover_end = rise_end + hover_s
    descend_end = hover_end + 0.5
    release = descend_end + 0.33
    quat = quat_about("z", yaw_deg)
    if t < rise_end:
        speed = top / rise_end
        pos = (START_XY[0], START_XY[1], TABLE_Z + speed * t)
        return Sample(mug_pos=pos, mug_quat=quat, lin_vel=(0.0, 0.0, speed), gripper_clear=False)
    if t < hover_end:
        f = (t - rise_end) / hover_s
        dx, dy = COASTER_XY[0] - START_XY[0], COASTER_XY[1] - START_XY[1]
        pos = (START_XY[0] + f * dx, START_XY[1] + f * dy, TABLE_Z + top)
        return Sample(mug_pos=pos, mug_quat=quat, lin_vel=(dx / hover_s, dy / hover_s, 0.0), gripper_clear=False)
    if t < descend_end:
        speed = (top - CFG.coaster_thickness) / 0.5
        pos = (COASTER_XY[0], COASTER_XY[1], TABLE_Z + top - speed * (t - hover_end))
        return Sample(mug_pos=pos, mug_quat=quat, lin_vel=(0.0, 0.0, -speed), gripper_clear=False)
    return on_coaster(yaw_deg=yaw_deg, gripper_clear=t >= release)


@pytest.mark.parametrize(
    ("hover_s", "rest_s", "expected_score"),
    [
        (1.0, 1.5, 0.9),  # above the lift height for 1.56 s, released and at rest for 1.5 s
        (0.3, 1.5, 0.6),  # above the lift height for only 0.86 s: no lift, but placed (outcome scoring)
        (1.0, 0.9, 0.3),  # released and at rest for only 0.9 s
    ],
)
def test_same_motion_scores_the_same_at_30_and_60_hz(hover_s: float, rest_s: float, expected_score: float):
    duration_s = 0.5 + hover_s + 0.5 + 0.33 + rest_s
    results = {}
    for hz in (30, 60):
        episode = [pick_and_place_at(k / hz, hover_s, yaw_deg=27.5) for k in range(1, round(duration_s * hz) + 1)]
        results[hz] = run_one(episode, dt=1.0 / hz)
        assert results[hz]["score"] == approx(expected_score)
    for key in ("lifted", "placed", "upright"):
        assert results[30][key] == results[60][key]
    if expected_score == 0.9:
        # Hold times are counted in whole steps, so the two rates agree to within one 30 Hz step.
        assert abs(results[30]["time_to_place_s"] - results[60]["time_to_place_s"]) <= 1.0 / 30 + 1e-5


# --------------------------------------------------------------------------- #
# Jerk tie-breaker
# --------------------------------------------------------------------------- #


def mean_sq_jerk_of(actions: list[list[float]], dt: float) -> float:
    """Feed one action per step to a single environment; ``actions[k]`` is the (A,) action of step k."""
    scorer = EpisodeScorer(CFG, num_envs=1, dt=dt, device="cpu")
    for action in actions:
        step(scorer, [on_table()], action=torch.tensor([action]))
    return scorer.result()["mean_sq_jerk"].item()


# The action values below are exact in float32, so the expected jerks are exact too.


def test_jerk_needs_four_actions():
    assert math.isnan(mean_sq_jerk_of([], dt=DT))
    assert math.isnan(mean_sq_jerk_of([[0.0], [1.0], [0.0]], dt=DT))
    assert not math.isnan(mean_sq_jerk_of([[0.0], [1.0], [0.0], [1.0]], dt=DT))


@pytest.mark.parametrize("dt", [DT, 0.5])
def test_jerk_is_zero_for_constant_velocity_actions(dt: float):
    actions = [[0.25 * k, 1.0 - 0.5 * k, 2.0] for k in range(20)]
    assert mean_sq_jerk_of(actions, dt=dt) == 0.0


def test_jerk_is_zero_for_constant_acceleration_actions():
    assert mean_sq_jerk_of([[0.125 * k * k] for k in range(20)], dt=DT) == 0.0


def test_jerk_is_positive_for_a_zig_zag():
    zig_zag = [[0.125 * (-1) ** k] for k in range(20)]
    assert mean_sq_jerk_of(zig_zag, dt=DT) > 0.0
    # Third difference = 8 * 0.125 = 1, so the jerk is 1 / 0.5**3 = 8 on every step.
    assert mean_sq_jerk_of(zig_zag, dt=0.5) == 64.0


def test_jerk_of_a_cubic_matches_its_third_derivative():
    # With action = k**3 the third difference is 6, so the jerk is 6 / 0.5**3 = 48.
    assert mean_sq_jerk_of([[float(k**3)] for k in range(10)], dt=0.5) == 48.0**2


def test_jerk_is_averaged_over_action_dimensions():
    actions = [[0.125 * (-1) ** k, 0.25 * k] for k in range(20)]
    assert mean_sq_jerk_of(actions, dt=0.5) == 32.0


def test_jerk_is_tracked_per_env_and_cleared_by_reset():
    scorer = EpisodeScorer(CFG, num_envs=2, dt=0.5, device="cpu")

    def feed(k: int) -> None:
        zig_zag, ramp = 0.125 * (-1) ** k, 0.25 * k
        step(scorer, [on_table()] * 2, action=torch.tensor([[zig_zag], [ramp]]))

    for k in range(8):
        feed(k)
    assert scorer.result()["mean_sq_jerk"].tolist() == [64.0, 0.0]

    scorer.reset([0])
    for k in range(8, 11):
        feed(k)
    jerk = scorer.result()["mean_sq_jerk"].tolist()
    assert math.isnan(jerk[0]) and jerk[1] == 0.0  # only three actions since the reset of env 0

    feed(11)
    assert scorer.result()["mean_sq_jerk"].tolist() == [64.0, 0.0]


def test_jerk_never_spans_a_step_without_an_action():
    scorer = EpisodeScorer(CFG, num_envs=1, dt=0.5, device="cpu")
    for k in range(4):  # one jerk sample of 8
        step(scorer, [on_table()], action=torch.tensor([[0.125 * (-1) ** k]]))
    step(scorer, [on_table()])  # no action on this step
    for k in range(3):
        step(scorer, [on_table()], action=torch.tensor([[0.25 * k]]))
    assert scorer.result()["mean_sq_jerk"].item() == 64.0  # still only the first sample

    step(scorer, [on_table()], action=torch.tensor([[0.75]]))  # fourth action in a row: one sample of 0
    assert scorer.result()["mean_sq_jerk"].item() == 32.0


def test_stored_actions_are_copies():
    scorer = EpisodeScorer(CFG, num_envs=1, dt=0.5, device="cpu")
    buffer = torch.zeros(1, 1)
    for k in range(20):
        buffer[:] = 0.125 * (-1) ** k  # the caller reuses one buffer, as simulators do
        step(scorer, [on_table()], action=buffer)
    assert scorer.result()["mean_sq_jerk"].item() == 64.0


# --------------------------------------------------------------------------- #
# Helper functions and configuration
# --------------------------------------------------------------------------- #


def test_wrap_to_180():
    angles = torch.tensor([0.0, 179.0, 180.0, 181.0, -180.0, -181.0, 340.0, -340.0, 360.0, 540.0, 765.0])
    expected = torch.tensor([0.0, 179.0, -180.0, -179.0, -180.0, 179.0, -20.0, 20.0, 0.0, -180.0, 45.0])
    torch.testing.assert_close(wrap_to_180(angles), expected, rtol=0.0, atol=1e-4)

    sweep = wrap_to_180(torch.linspace(-1000.0, 1000.0, 200_001))
    assert (sweep >= -180.0).all() and (sweep < 180.0).all()
    just_below = torch.nextafter(torch.tensor(-180.0), torch.tensor(-360.0))
    assert -180.0 <= wrap_to_180(just_below).item() < 180.0


def test_axes_of_a_rotated_frame():
    quats = torch.tensor([IDENTITY, quat_about("z", 90.0), quat_about("y", 90.0), quat_about("x", 90.0)])
    expected_x = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    expected_z = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    torch.testing.assert_close(quat_x_axis(quats), expected_x, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(quat_z_axis(quats), expected_z, rtol=0.0, atol=1e-6)


def test_tilt_deg():
    yaw_then_tilt = quat_mul(quat_about("z", 70.0), quat_about("x", 10.0))
    quats = torch.tensor(
        [
            IDENTITY,
            quat_about("z", 123.0),  # turning about the vertical does not tilt
            quat_about("y", 10.0),
            yaw_then_tilt,
            quat_about("x", 90.0),
            quat_about("x", 180.0),
            tuple(-c for c in yaw_then_tilt),  # q and -q are the same orientation
            tuple(3.0 * c for c in yaw_then_tilt),  # the length of the quaternion does not matter
        ]
    )
    expected = torch.tensor([0.0, 0.0, 10.0, 10.0, 90.0, 180.0, 10.0, 10.0])
    torch.testing.assert_close(tilt_deg(quats), expected, rtol=0.0, atol=1e-3)


def test_heading_and_horizontal_direction_error():
    def yaw(deg: float) -> torch.Tensor:
        return torch.tensor([quat_about("z", deg)])

    assert heading_deg(yaw(35.0)).item() == pytest.approx(35.0, abs=1e-3)
    assert horizontal_direction_error_deg(yaw(30.0), yaw(10.0)).item() == pytest.approx(20.0, abs=1e-3)
    assert horizontal_direction_error_deg(yaw(10.0), yaw(30.0)).item() == pytest.approx(-20.0, abs=1e-3)
    assert horizontal_direction_error_deg(yaw(170.0), yaw(-170.0)).item() == pytest.approx(-20.0, abs=1e-3)
    assert horizontal_direction_error_deg(yaw(-170.0), yaw(170.0)).item() == pytest.approx(20.0, abs=1e-3)

    # A small tilt about the handle axis does not change where the handle points.
    tilted = torch.tensor([quat_mul(quat_about("z", 30.0), quat_about("x", 10.0))])
    assert horizontal_direction_error_deg(tilted, yaw(0.0)).item() == pytest.approx(30.0, abs=1e-3)


def test_place_fraction():
    dists = torch.tensor([0.0, 0.01, 0.0184, 0.035, 0.06, 0.10])
    expected = torch.tensor([1.0, 1.0, 0.832, 0.5, 0.0, 0.0])
    torch.testing.assert_close(place_fraction(dists, 0.01, 0.06), expected, rtol=0.0, atol=1e-6)


def test_handle_fraction():
    errors = torch.tensor([0.0, 10.0, 27.5, 45.0, 90.0, 180.0])
    expected = torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0, 0.0])
    torch.testing.assert_close(handle_fraction(errors, 10.0, 45.0), expected, rtol=0.0, atol=1e-6)


def test_hold_steps():
    assert hold_steps(1.0, 1.0 / 30) == 30
    assert hold_steps(1.0, 1.0 / 60) == 60
    assert hold_steps(1.0, 0.01) == 100
    assert hold_steps(0.5, 1.0 / 30) == 15
    assert hold_steps(1.0, 0.03) == 34  # 33 steps are only 0.99 s
    assert hold_steps(1.0, 1.0 / 49) == 49  # 1.0 / (1.0 / 49) is 49.00000000000001 in floating point
    assert hold_steps(0.0, 1.0 / 30) == 1


def test_cfg_defaults_are_the_published_values():
    assert dataclasses.asdict(ScoringCfg()) == {
        "reach_dist": 0.02,
        "grasp_hold_s": 0.5,
        "lift_height": 0.05,
        "lift_hold_s": 1.0,
        "place_full_dist": 0.01,
        "place_zero_dist": 0.06,
        "place_hold_s": 1.0,
        "rest_lin_vel": 0.01,
        "rest_ang_vel": 0.10,
        "place_max_center_height": 0.06,
        "upright_tilt_deg": 15.0,
        "handle_full_deg": 10.0,
        "handle_zero_deg": 45.0,
        "time_full_s": 10.0,
        "time_zero_s": 30.0,
        "mug_height": 0.105,
        "coaster_thickness": 0.005,
        "w_reach": 0.15,
        "w_grasp": 0.25,
        "w_lift": 0.10,
        "w_place": 0.40,
        "w_upright": 0.10,
        "w_handle": 0.25,
        "w_time": 0.25,
    }
    assert ScoringCfg().max_score == pytest.approx(1.5)


@pytest.mark.parametrize(
    "overrides",
    [
        {"w_lift": -0.1, "w_place": 0.8},  # negative weight
        {"reach_dist": 0.0},
        {"grasp_hold_s": -0.1},
        {"time_full_s": 30.0},  # full-bonus time not below the zero-bonus time
        {"handle_full_deg": 45.0},  # full-score angle not below the zero-score angle
        {"handle_zero_deg": 5.0},
        {"upright_tilt_deg": 0.0},
        {"coaster_thickness": 0.05},  # resting on the coaster would count as lifted
        {"place_max_center_height": 0.04},  # an upright mug could not be placed
        {"lift_hold_s": -1.0},
        {"place_full_dist": 0.10, "place_zero_dist": 0.05},  # full-credit distance not below the zero-credit one
    ],
)
def test_cfg_rejects_inconsistent_values(overrides: dict[str, float]):
    with pytest.raises(ValueError):
        ScoringCfg(**overrides)


def test_cfg_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        CFG.lift_height = 0.1  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# Reach, grasp and the time bonus (default weights)
# --------------------------------------------------------------------------- #

DEFAULT = ScoringCfg()


def run_flags(samples: list[Sample], reached: list[bool], grasp: list[bool], cfg: ScoringCfg = DEFAULT):
    scorer = EpisodeScorer(cfg, num_envs=1, dt=DT, device="cpu")
    for s, r, g in zip(samples, reached, grasp, strict=True):
        scorer.update(
            mug_pos_w=torch.tensor([s.mug_pos]), mug_quat_w=torch.tensor([s.mug_quat]),
            mug_lin_vel_w=torch.tensor([s.lin_vel]), mug_ang_vel_w=torch.tensor([s.ang_vel]),
            coaster_pos_w=torch.tensor([(COASTER_XY[0], COASTER_XY[1], TABLE_Z)]),
            coaster_quat_w=torch.tensor([s.coaster_quat]), table_z=TABLE_Z,
            gripper_clear=torch.tensor([s.gripper_clear]), reached=torch.tensor([r]), grasp_contact=torch.tensor([g]),
        )
    return {k: v.item() for k, v in scorer.result().items()}


def test_reach_is_latched_after_one_step():
    n = 3 * ONE_S
    res = run_flags([on_table()] * n, [False] * 10 + [True] + [False] * (n - 11), [False] * n)
    assert res["reached"] and not res["grasped"]
    assert res["score"] == pytest.approx(DEFAULT.w_reach)


def test_grasp_needs_the_hold_time():
    hold = hold_steps(DEFAULT.grasp_hold_s, DT)
    short = run_flags([on_table()] * ONE_S, [True] * ONE_S, [True] * (hold - 1) + [False] * (ONE_S - hold + 1))
    assert short["reached"] and not short["grasped"]
    held_res = run_flags([on_table()] * ONE_S, [True] * ONE_S, [True] * hold + [False] * (ONE_S - hold))
    assert held_res["grasped"]
    assert held_res["score"] == pytest.approx(DEFAULT.w_reach + DEFAULT.w_grasp)


def test_full_episode_with_time_bonus():
    samples = lift_then(on_coaster())
    n = len(samples)
    res = run_flags(samples, [True] * n, [True] * ONE_S + [False] * (n - ONE_S))
    assert res["all_stages"]
    # placed after len(LIFT) + ONE_S steps, well before time_full_s: full bonus
    assert res["time_frac"] == pytest.approx(1.0)
    assert res["score"] == pytest.approx(DEFAULT.max_score)


@pytest.mark.parametrize(("place_s", "expected"), [(10.0, 1.0), (20.0, 0.5), (30.0, 0.0)])
def test_time_bonus_is_linear_between_full_and_zero(place_s: float, expected: float):
    # wait on the table, then lift for 1 s and place for 1 s: placed at place_s
    wait = int(round((place_s - 2.0) / DT))
    samples = [on_table()] * wait + lift_then(on_coaster())
    n = len(samples)
    res = run_flags(samples, [True] * n, [True] * n)
    assert res["time_to_place_s"] == pytest.approx(place_s, abs=DT)
    assert res["time_frac"] == pytest.approx(expected, abs=0.01)


def test_no_time_bonus_without_place():
    samples = lift_then(held())
    n = len(samples)
    res = run_flags(samples, [True] * n, [True] * n)
    assert res["time_frac"] == 0.0 and not res["all_stages"]
    assert res["score"] == pytest.approx(DEFAULT.w_reach + DEFAULT.w_grasp + DEFAULT.w_lift)
