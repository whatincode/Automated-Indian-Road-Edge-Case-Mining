"""Tests for modules/pedestrian_insertion/perspective.py. Run: python -m pytest tests"""
import math

import numpy as np
import pytest

from common.errors import PipelineError
from modules.pedestrian_insertion import perspective as P
from modules.pedestrian_insertion.compositing import estimate_horizon


def test_taller_when_lower_in_picture():
    K = P.scale_constant(y_feet=0.655, h_px=0.20, y_horizon=0.47)
    assert P.height_at(0.80, 0.47, K) > P.height_at(0.655, 0.47, K) > P.height_at(0.55, 0.47, K)


def test_height_is_zero_at_the_horizon_and_depth_grows_towards_it():
    assert P.height_at(0.47, 0.47, 1.0) == 0.0
    assert P.height_at(0.30, 0.47, 1.0) == 0.0
    assert P.relative_depth(0.55, 0.47) > P.relative_depth(0.80, 0.47)


def test_matches_the_team_run_final_numbers():
    # run_final.ps1: feet y 0.655 -> 0.635, height 0.20 -> 0.18 (horizon 0.47 is the stage default)
    r = P.plan_walk(0.47, 0.57, 0.655, 0.20, 0.95, 0.635, 0.18)
    assert r["end_height"] == pytest.approx(0.1784, abs=1e-3)
    assert r["note"] is None


def test_plan_walk_warns_when_end_height_disagrees():
    r = P.plan_walk(0.47, 0.5, 0.70, 0.25, 0.6, 0.60, end_height=0.25)
    assert r["note"] and "disagrees" in r["note"]


def test_feet_above_horizon_is_an_error():
    with pytest.raises(PipelineError):
        P.scale_constant(0.40, 0.2, 0.47)
    with pytest.raises(PipelineError):
        P.plan_walk(0.47, 0.5, 0.70, 0.25, 0.6, 0.45)


def test_horizon_from_two_heights_agrees_with_the_stage_estimate():
    yh = P.horizon_from_two_heights(0.70, 0.30, 0.55, 0.12)
    assert yh == pytest.approx(0.45, abs=1e-6)
    est = estimate_horizon((0.5 * 1000, 0.70 * 1000), 300, (0.6 * 1000, 0.55 * 1000), 120, 1000)
    assert est == pytest.approx(450, abs=1)
    assert P.horizon_from_two_heights(0.7, 0.2, 0.69, 0.2) is None          # same heights: no information


def test_ground_path_has_constant_ground_speed_and_consistent_scale():
    yh, K = 0.47, 0.2 / (0.70 - 0.47)
    pts = P.ground_path((0.3, 0.70), (0.7, 0.55), yh, K, 50)
    assert pts[0][1] == pytest.approx(0.70) and pts[-1][1] == pytest.approx(0.55)
    for x, y, h in pts:
        assert h == pytest.approx(K * (y - yh))
    # ground coordinates change by equal steps
    cx = 0.5
    Z = [1 / (y - yh) for _, y, _ in pts]
    X = [(x - cx) / (y - yh) for x, y, _ in pts]
    assert np.allclose(np.diff(Z), np.diff(Z)[0]) and np.allclose(np.diff(X), np.diff(X)[0])
    hs = [h for *_, h in pts]
    assert all(b < a for a, b in zip(hs, hs[1:]))                            # walking away: smoothly smaller


def test_ground_path_single_point_and_errors():
    assert len(P.ground_path((0.5, 0.7), (0.5, 0.7), 0.47, 1.0, 1)) == 1
    with pytest.raises(PipelineError):
        P.ground_path((0.5, 0.4), (0.5, 0.7), 0.47, 1.0, 5)


def test_smooth_series_keeps_trend_and_removes_jitter():
    rng = np.random.default_rng(1)
    base = np.linspace(100, 60, 60)
    noisy = base + rng.normal(0, 2, 60)
    sm = P.smooth_series(noisy, 3)
    assert len(sm) == 60
    assert np.abs(np.diff(sm)).mean() < np.abs(np.diff(noisy)).mean()
    assert abs(sm[30] - base[30]) < 2.5
    assert list(P.smooth_series([1.0, 2.0], 3)) == [1.0, 2.0]
