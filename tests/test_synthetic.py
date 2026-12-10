"""Synthetic sections: cut a thin, rotated, expanded, partly observed slice out of a random cell volume and
check that the blind search finds it, that warm starts work, and that a foreign volume is not accepted."""
import numpy as np
import pytest

from cellastrometry import Priors, localize, plane_normal, window_poses, window_search
from cellastrometry.core import _compose, codes, quads_2d

RNG = np.random.default_rng(1)


def poisson_volume(n, size, min_d=9.0, rng=RNG):
    """Cell-like points (hard-core exclusion) in a (z, y, x) box, volume um."""
    from scipy.spatial import cKDTree

    pts = rng.uniform(0, 1, (int(n * 1.5), 3)) * size
    pr = cKDTree(pts).query_pairs(min_d, output_type="ndarray")
    drop = np.zeros(len(pts), bool)
    drop[pr[:, 1]] = True
    return pts[~drop][:n]


def section(vol, z0, theta, scale, parity=1, half=150.0, thick=12.0, keep=0.7, noise=1.0, centre=(300, 300),
            rng=RNG):
    """Slice points (y, x) in slice um, and the true pose."""
    c, s = np.cos(theta), np.sin(theta)
    R = scale * np.array([[c, -s], [s, c]])
    coef = np.zeros((3, 3))
    coef[0] = [z0, *centre]
    coef[1:, 1:] = R.T
    coef[2] *= 1.0
    yx_vol = vol[:, 1:] - np.array(centre)
    yx = np.linalg.solve(R, yx_vol.T).T
    m = (np.abs(vol[:, 0] - z0) < thick / 2) & np.all(np.abs(yx) < half, axis=1)
    m &= rng.random(len(vol)) < keep
    P = yx[m] + rng.normal(0, noise / scale, (m.sum(), 2))
    if parity == -1:
        P[:, 1] *= -1
        coef[2] *= -1
    return P, coef


@pytest.fixture(scope="module")
def volume():
    return poisson_volume(7000, np.array([160.0, 600.0, 600.0]))


def test_quads_and_codes_invariant():
    pts = RNG.uniform(0, 100, (60, 2))
    q = quads_2d(pts, 20, 45)
    assert len(q) > 0
    c1, q1 = codes(pts, q)
    th = 0.7
    R = 1.8 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c2, q2 = codes(pts @ R.T + 50, q)
    assert np.allclose(c1, c2, atol=1e-9)


def test_compose_roundtrip():
    coef = RNG.normal(size=(3, 3))
    centre = np.array([3.0, -2.0])
    P = RNG.normal(size=(5, 2))
    for parity in (1, -1):
        X = np.column_stack([np.ones(5), P * np.array([1, parity]) - centre])
        Xo = np.column_stack([np.ones(5), P])
        assert np.allclose(X @ coef, Xo @ _compose(coef, parity, centre))


@pytest.mark.parametrize("parity", [1, -1])
def test_blind_localize_finds_section(volume, parity):
    P, truth = section(volume, z0=80, theta=2.9, scale=1.8, parity=parity)
    res = localize(P, volume, Priors(scale=(1.6, 2.0)))
    assert res.accepted, (res.llr, res.log_n, res.other_basin_llr)
    err = np.median(np.linalg.norm(res.place(P) - np.column_stack([np.ones(len(P)), P]) @ truth, axis=1))
    assert err < 4.0


def test_foreign_volume_not_accepted(volume):
    P, _ = section(volume, z0=80, theta=2.9, scale=1.8)
    other = poisson_volume(7000, np.array([160.0, 600.0, 600.0]), rng=np.random.default_rng(99))
    res = localize(P, other, Priors(scale=(1.6, 2.0)))
    assert not res.accepted


def test_window_search_recovers_offset(volume):
    P, truth = section(volume, z0=80, theta=2.9, scale=1.8, keep=0.5)
    P = P[:50]
    pred = truth.copy()
    pred[0] += [10.0, 25.0, -20.0]
    coefs = window_poses(pred, plane_normal(truth), np.arange(-18, 19, 6.0), 40.0, 4.0)
    r = window_search(P, volume, coefs)
    assert r["accepted"]
    err = np.median(np.linalg.norm((np.column_stack([np.ones(len(P)), P]) @ (r["best"] - truth)), axis=1))
    assert err < 5.0
