"""Warm-started search: place a slice near a predicted pose (another plane or session already solved).

Slices imaged through one objective share the lateral map (rotation, scale, anisotropy, tilt) and lie along one
optical axis; the same plane imaged on another day moves a little. So a solved slice predicts the target's pose up
to a translation. `window_search` scores a grid of translations around that prediction on every point, with the
lateral map frozen (translation-only refit), which is what makes sparse slices (~50 points) solvable.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .core import Config, VolumeIndex, apply, design, verify


def axis_from_solved(coefs: list[np.ndarray], offsets: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Optical axis from >= 2 solved slices: slice-centre position = a + b * offset. Returns (a, b)."""
    C = np.array([c[0] for c in coefs])
    A = np.column_stack([np.ones(len(offsets)), offsets])
    fit = np.linalg.lstsq(A, C, rcond=None)[0]
    return fit[0], fit[1]


def plane_normal(coef: np.ndarray) -> np.ndarray:
    """Unit normal of a posed slice in volume (z, y, x), pointing to larger z."""
    n = np.cross(coef[1], coef[2])
    return n / np.linalg.norm(n) * np.sign(n[0] or 1.0)


def window_poses(coef_pred: np.ndarray, axis_unit: np.ndarray, axial_steps: np.ndarray, lateral_half: float,
                 lateral_step: float) -> np.ndarray:
    """Poses (H, 3, 3): `coef_pred` translated along `axis_unit` by each step and laterally on a disk grid."""
    u = axis_unit / np.linalg.norm(axis_unit)
    e1 = np.cross(u, [1.0, 0, 0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(u, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    g = np.arange(-lateral_half, lateral_half + 1e-9, lateral_step)
    gy, gx = np.meshgrid(g, g, indexing="ij")
    disk = np.hypot(gy, gx) <= lateral_half
    lat = gy[disk, None] * e1 + gx[disk, None] * e2
    off = (np.asarray(axial_steps)[:, None, None] * u[None, None] + lat[None]).reshape(-1, 3)
    coef = np.repeat(coef_pred[None], len(off), axis=0)
    coef[:, 0] += off
    return coef


def window_search(P: np.ndarray, volume_xyz: np.ndarray, coefs: np.ndarray, cfg: Config | None = None,
                  freeze_lateral: bool = True, chunk: int = 20000, basin_um: float = 10.0) -> dict:
    """Score every pose in `coefs` on all slice points (no pruning) and refit.

    Returns dict(llr (H,), coef (H, 3, 3) refitted, best, best_llr, best_other_basin_llr, accepted, log_n).
    `basin_um`: poses whose median point placement differs from the best by >= this (volume um) count as another
    basin for the acceptance margin.
    """
    cfg = cfg or Config()
    if freeze_lateral:
        cfg = replace(cfg, ridge=(cfg.ridge[0], 1e12, 1e12))
    pad = np.ptp(coefs[:, 0], axis=0) / 2 + 300.0
    ref = apply(coefs[len(coefs) // 2], P)
    lo, hi = ref.min(0) - pad, ref.max(0) + pad
    ix = VolumeIndex(volume_xyz[np.all((volume_xyz >= lo) & (volume_xyz <= hi), axis=1)], cfg)
    order = np.argsort(np.linalg.norm(P - P.mean(0), axis=1))
    llr, out = [], []
    for s in range(0, len(coefs), chunk):
        c = coefs[s:s + chunk]
        l, _, cf, _, _ = verify(ix, P, order, np.zeros(0, int), np.zeros((len(c), 0, 3)), c, reject=-np.inf)
        llr.append(l)
        out.append(cf)
    llr, coef_f = np.concatenate(llr), np.concatenate(out)
    b = int(np.argmax(llr))
    fin = np.einsum("mi,hik->hmk", design(P), coef_f)
    dist = np.median(np.linalg.norm(fin - fin[b], axis=2), axis=1)
    other = llr[dist >= basin_um]
    log_n = float(np.log(len(coefs)))
    other_best = float(other.max()) if len(other) else None
    accepted = bool(llr[b] > log_n and (other_best is None or llr[b] - other_best > log_n))
    return dict(llr=llr, coef=coef_f, best=coef_f[b], best_llr=float(llr[b]), best_other_basin_llr=other_best,
                accepted=accepted, log_n=log_n)
