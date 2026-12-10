"""Fast algebra checks for the stack cascade (no synthetic volume)."""
import numpy as np

from cellastrometry.core import apply
from cellastrometry.stack import Window, anchor_order, lateral_delta, lateral_maps, predict

POSE = np.array([[500.0, 1000.0, 1200.0],      # FOV centre -> volume (z, y, x)
                 [0.05, 1.70, 0.20],           # d/dy
                 [-0.06, -0.20, 1.70]])        # d/dx


def test_anchor_order_prefers_mid_stack_then_points():
    offs = {"p0": 0.0, "p1": 50.0, "p2": 100.0, "p3": 150.0}
    n = {"p0": 40, "p1": 300, "p2": 200, "p3": 50}
    assert anchor_order(offs, n)[:2] == ["p1", "p2"]


def test_lateral_maps_rotate_and_scale_about_centroid():
    c = np.array([10.0, -20.0])
    maps, rs = lateral_maps(POSE, c, Window(rot_deg=6, rot_step=3, scale_frac=0.04, scale_step=0.04))
    assert len(maps) == 15
    for m, (r, s) in zip(maps, rs):
        assert np.allclose(apply(m, c[None]), apply(POSE, c[None]))          # centroid stays put
        rot, sc = lateral_delta(POSE, m)
        assert abs(abs(rot) - abs(r)) < 1e-6 and abs(sc - s) < 1e-9
    i0 = int(np.flatnonzero((rs[:, 0] == 0) & (rs[:, 1] == 1))[0])
    assert np.allclose(maps[i0], POSE)


def test_predict_axis_fit_interpolates_centre():
    a = POSE.copy()
    b = POSE.copy()
    b[0] = a[0] + np.array([130.0, 5.0, -3.0])                               # 50 offset units deeper
    base, unit, steps, mid, mode = predict([(a, 0.0), (b, 50.0)], 25.0, Window())
    assert mode.startswith("axis fit")
    assert np.allclose(base[0], (a[0] + b[0]) / 2)
    assert unit[0] > 0 and np.isclose(np.linalg.norm(unit), 1)


def test_predict_single_slice_scans_axial_ratio_range():
    w = Window(dz_um=0, z_step=1, axial_ratio=(2.0, 3.0))
    base, unit, steps, mid, mode = predict([(POSE, 0.0)], 40.0, w)
    assert np.isclose(steps.min(), 80) and np.isclose(steps.max(), 120)
    assert np.allclose(mid[0], POSE[0] + unit * 100)
