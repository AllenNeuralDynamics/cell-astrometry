"""High-level API: find where a 2D slice of points sits inside a 3D point volume, with no starting pose."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .core import Config, VolumeIndex, apply, design, search


@dataclass
class Priors:
    """Optional knowledge about the answer. Everything defaults to "unknown".

    scale: (min, max) volume um per slice um (tissue expansion x pixel-size mismatch).
    depth: (min, max) volume z to search; None = the whole volume.
    rotation_deg: (centre, half-width) of the in-plane rotation; None = any rotation.
    parity: 1 (no mirror), -1 (mirrored) or None (try both).
    tile_um: lateral tile size for the code index (bounds memory on large volumes); None = one tile.
    """
    scale: tuple[float, float] = (1.5, 2.2)
    depth: tuple[float, float] | None = None
    rotation_deg: tuple[float, float] | None = None
    parity: int | None = None
    tile_um: float | None = None


@dataclass
class Result:
    accepted: bool
    pose: np.ndarray | None          # (3, 3): [1, y, x] slice um -> (z, y, x) volume um
    llr: float | None                # evidence for the best pose (nats)
    other_basin_llr: float | None    # best pose in a different basin
    log_n: float                     # look-elsewhere penalty: log(#hypotheses verified)
    n_hypotheses: int
    seconds: float
    candidates: list = field(default_factory=list, repr=False)

    def place(self, slice_yx: np.ndarray) -> np.ndarray:
        """Volume (z, y, x) of slice points under the best pose."""
        return apply(self.pose, np.asarray(slice_yx, float))

    def pairs(self, slice_yx: np.ndarray, volume_zyx: np.ndarray, lat_tol: float = 8.0, z_tol: float = 25.0):
        """Nearest volume point for each slice point under the pose, or -1 outside the tolerance ellipsoid."""
        from scipy.spatial import cKDTree

        sc = np.array([1 / z_tol, 1 / lat_tol, 1 / lat_tol])
        d, j = cKDTree(np.asarray(volume_zyx) * sc).query(self.place(slice_yx) * sc, distance_upper_bound=1.0)
        return np.where(np.isfinite(d), j, -1)


def localize(slice_yx: np.ndarray, volume_zyx: np.ndarray, priors: Priors | None = None,
             config: Config | None = None, basin_um: float = 10.0, log=None) -> Result:
    """Blind localization of a 2D slice (N, 2) (y, x) um inside a 3D volume (M, 3) (z, y, x) um.

    Accepts the best pose only if its evidence exceeds log(#hypotheses) and beats every pose in another basin
    (placements differing by >= `basin_um`) by the same margin; otherwise returns accepted=False.
    """
    priors = priors or Priors()
    cfg = config or Config()
    cfg = replace(cfg, s_range=tuple(priors.scale), rot_prior_deg=priors.rotation_deg,
                  parities=(priors.parity,) if priors.parity else (1, -1))
    P = np.asarray(slice_yx, float)
    V = np.asarray(volume_zyx, float)
    if priors.depth is not None:
        V = V[(V[:, 0] >= priors.depth[0]) & (V[:, 0] <= priors.depth[1])]
    ix = VolumeIndex(V, cfg, tile_um=priors.tile_um)
    res = search(P, ix, log=log or (lambda *a: None))
    hyps = res["hypotheses"]
    log_n = float(np.log(max(res["n_hyp"], 1)))
    if not hyps:
        return Result(False, None, None, None, log_n, res["n_hyp"], res["seconds"])
    coefs = np.array([h.to_fov() for h in hyps])
    fin = np.einsum("mi,hik->hmk", design(P), coefs)
    dist = np.median(np.linalg.norm(fin - fin[0], axis=2), axis=1)
    other = [h.llr for h, d in zip(hyps, dist) if d >= basin_um]
    best, other_best = hyps[0].llr, (max(other) if other else None)
    accepted = bool(best > log_n and (other_best is None or best - other_best > log_n))
    return Result(accepted, coefs[0], best, other_best, log_n, res["n_hyp"], res["seconds"], hyps)
