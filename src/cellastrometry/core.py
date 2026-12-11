"""Core search: shape codes, hypotheses, sequential verification.

Terminology: the *slice* is the 2D point set (e.g. ROI centroids of an imaging plane, in slice um, (y, x));
the *volume* is the 3D point set (e.g. segmented cell centroids, in volume um, (z, y, x)). A pose `coef` is a
3 x 3 matrix mapping [1, y, x] (slice) -> (z, y, x) (volume): an affine lateral map plus a tilted plane.

Seeds are 4-point similarity-invariant shape codes (as in Astrometry.net) of slice points matched against
codes of volume points in overlapping depth slabs; each match gives a similarity pose. Every pose is scored
point by point, growing outward from its seed quad, with a log-likelihood ratio against the local volume
density (Wald SPRT), pruned at `llr_reject`, and refitted after every batch.
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# KD-tree query threads; containers often report the whole host in os.cpu_count(), so allow an override
WORKERS = int(os.environ.get("CELLASTROMETRY_THREADS") or os.environ.get("CO_CPUS") or os.cpu_count() or 1)


@dataclass
class Config:
    dedupe_um: float = 4.0
    slab_w: float = 64.0
    slab_step: float = 32.0
    quad_d_fov: tuple[float, float] = (25.0, 40.0)
    s_range: tuple[float, float] = (1.5, 2.2)
    code_tol: float = 0.12
    quad_resid_fov_um: float = 3.0
    n_fov_quads: int = 150
    lat_tol: float = 8.0
    z_tol: float = 25.0
    p_hit: float = 0.75
    dens_r: float = 4.0
    llr_reject: float = -7.0
    batch: int = 4
    ridge: tuple[float, float, float] = (0.5, 0.5 * 50 ** 2, 0.5 * 50 ** 2)
    parities: tuple[int, ...] = (1, -1)
    seed: int = 0
    keep_top: int = 64
    hcr_quad_d_um: tuple[float, float] | None = None   # volume quad sizes; None: quad_d_fov x s_range
    max_hyp_per_group: int = 200_000
    rot_prior_deg: tuple[float, float] | None = None   # (centre, half-width) on seed rotation, None = any

    @property
    def hcr_quad_d(self) -> tuple[float, float]:
        if self.hcr_quad_d_um is not None:
            return self.hcr_quad_d_um
        return self.quad_d_fov[0] * self.s_range[0], self.quad_d_fov[1] * self.s_range[1]

    @property
    def fov_quad_d(self) -> tuple[float, float]:
        """FOV quad sizes whose HCR image (x scale range) can fall inside the HCR quad sizes."""
        if self.hcr_quad_d_um is None:
            return self.quad_d_fov
        return self.hcr_quad_d_um[0] / self.s_range[1], self.hcr_quad_d_um[1] / self.s_range[0]

    @property
    def sc(self) -> np.ndarray:
        return np.array([1 / self.z_tol, 1 / self.lat_tol, 1 / self.lat_tol])

    def to_dict(self) -> dict:
        return asdict(self)


def dedupe(xyz: np.ndarray, r: float) -> np.ndarray:
    pr = cKDTree(xyz).query_pairs(r, output_type="ndarray")
    n = len(xyz)
    g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    cnt = np.bincount(lab)
    return np.column_stack([np.bincount(lab, xyz[:, k]) / cnt for k in range(3)])


def quads_2d(pts: np.ndarray, dmin: float, dmax: float) -> np.ndarray:
    """All 4-sets whose widest pair (A, B) is in [dmin, dmax] and whose C, D lie in the AB disk."""
    t = cKDTree(pts)
    pr = t.query_pairs(dmax, output_type="ndarray")
    if not len(pr):
        return np.zeros((0, 4), np.int32)
    d = np.linalg.norm(pts[pr[:, 0]] - pts[pr[:, 1]], axis=1)
    keep = d >= dmin
    pr, d = pr[keep], d[keep]
    inside = t.query_ball_point((pts[pr[:, 0]] + pts[pr[:, 1]]) / 2, d / 2 - 1e-6)
    lens = np.fromiter((len(x) for x in inside), int, len(inside))
    out = []
    for k in np.unique(lens[lens >= 2]):
        rows = np.flatnonzero(lens == k)
        M = np.array([inside[r] for r in rows], np.int32)
        iu, ju = np.triu_indices(k, 1)
        ab = np.repeat(pr[rows].astype(np.int32), len(iu), axis=0)
        cd = np.stack([M[:, iu].ravel(), M[:, ju].ravel()], 1)
        out.append(np.concatenate([ab, cd], 1))
    return np.concatenate(out) if out else np.zeros((0, 4), np.int32)


def codes(pts: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Similarity-invariant code (A -> 0, B -> 1+1j) with canonical ordering; returns codes, reordered q."""
    z = pts[:, 0] + 1j * pts[:, 1]
    a, b, c, d = (z[q[:, k]] for k in range(4))
    f = (1 + 1j) / (b - a)
    wc, wd = (c - a) * f, (d - a) * f
    flip = wc.real + wd.real > 1
    wc, wd = np.where(flip, (1 + 1j) - wc, wc), np.where(flip, (1 + 1j) - wd, wd)
    q = q.copy()
    q[flip, 0], q[flip, 1] = q[flip, 1], q[flip, 0].copy()
    sw = wc.real > wd.real
    wc, wd = np.where(sw, wd, wc), np.where(sw, wc, wd)
    q[sw, 2], q[sw, 3] = q[sw, 3], q[sw, 2].copy()
    return np.column_stack([wc.real, wc.imag, wd.real, wd.imag]), q


def seed_poses(Pq: np.ndarray, Hq: np.ndarray):
    """Vectorized complex least-squares similarity for many 4-point matches.

    Pq: (4, 2) FOV um; Hq: (M, 4, 3) HCR (z, y, x). Returns coef (M, 3, 3) mapping [1, u, v] -> (z, y, x),
    scale (M,), lateral RMS residual (M,).
    """
    p = Pq[:, 0] + 1j * Pq[:, 1]
    q = Hq[:, :, 1] + 1j * Hq[:, :, 2]
    pc, qc = p - p.mean(), q - q.mean(1, keepdims=True)
    a = (qc * np.conj(pc)).sum(1) / (np.abs(pc) ** 2).sum()
    b = q.mean(1) - a * p.mean()
    res = np.sqrt((np.abs(a[:, None] * p + b[:, None] - q) ** 2).mean(1))
    coef = np.zeros((len(a), 3, 3))
    coef[:, 0, 0] = Hq[:, :, 0].mean(1)
    coef[:, :, 1] = np.column_stack([b.real, a.real, -a.imag])
    coef[:, :, 2] = np.column_stack([b.imag, a.imag, a.real])
    return coef, np.abs(a), res


def design(P: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(P)), P])


class CodePart:
    """Quad-code index of the HCR cells in one lateral tile (indices refer to HcrIndex.hcr)."""

    def __init__(self, hq: np.ndarray, hcode: np.ndarray, bounds):
        self.hq = hq
        self.code_tree = cKDTree(hcode)
        self.bounds = bounds


def build_codes(hcr: np.ndarray, idx: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Quads (global indices, canonical order) and float32 codes of cells `idx`, in overlapping z slabs.

    A quad is kept in the first slab that contains it, so overlapping slabs never duplicate it.
    """
    dmin, dmax = cfg.hcr_quad_d
    sub = hcr[idx]
    if len(sub) < 4:                                   # empty or near-empty tile (e.g. thin tissue in a depth band)
        return np.zeros((0, 4), np.int32), np.zeros((0, 4), np.float32)
    hq, z0s = [], np.arange(sub[:, 0].min(), sub[:, 0].max(), cfg.slab_step)
    for k, z0 in enumerate(z0s):
        loc = np.flatnonzero((sub[:, 0] >= z0) & (sub[:, 0] < z0 + cfg.slab_w))
        if len(loc) < 4:
            continue
        q = loc[quads_2d(sub[loc, 1:], dmin, dmax)]
        if k > 0 and len(q):
            q = q[sub[q, 0].max(1) >= z0 - cfg.slab_step + cfg.slab_w]  # else it lies in the previous slab
        hq.append(idx[q].astype(np.int32))
    hq = np.concatenate(hq) if hq else np.zeros((0, 4), np.int32)
    hcode, hq = codes(hcr[:, 1:], hq)
    return hq, hcode.astype(np.float32)


class VolumeIndex:
    """Volume points of a search region: KD-tree for verification plus tiled quad-code indices."""

    def __init__(self, xyz: np.ndarray, cfg: Config, tile_um: float | None = None, cache_dir=None, cache_key=""):
        t0 = time.time()
        self.cfg = cfg
        self.n_raw = len(xyz)
        self.hcr = dedupe(xyz, cfg.dedupe_um)
        self.tree = cKDTree(self.hcr * cfg.sc)
        self.cache_dir, self.cache_key = cache_dir, cache_key
        lo, hi = self.hcr[:, 1:].min(0), self.hcr[:, 1:].max(0) + 1e-6
        if tile_um is None:
            self.tiles = [(lo, hi)]
        else:
            ny, nx = np.ceil((hi - lo) / tile_um).astype(int)
            ey, ex = np.linspace(lo[0], hi[0], ny + 1), np.linspace(lo[1], hi[1], nx + 1)
            self.tiles = [(np.array([ey[i], ex[j]]), np.array([ey[i + 1], ex[j + 1]]))
                          for i in range(ny) for j in range(nx)]
        self.n_quads = 0
        self.seconds = time.time() - t0
        self.build_seconds = 0.0

    def parts(self):
        """Yield one CodePart per tile. A quad belongs to the tile holding its A-B midpoint."""
        dmax = self.cfg.hcr_quad_d[1]
        for k, (lo, hi) in enumerate(self.tiles):
            t0 = time.time()
            f = None
            if self.cache_dir is not None:
                f = self.cache_dir / f"{self.cache_key}_tile{k}of{len(self.tiles)}.npz"
            if f is not None and f.exists():
                z = np.load(f)
                hq, hcode = z["hq"], z["hcode"]
            else:
                yx = self.hcr[:, 1:]
                idx = np.flatnonzero(np.all((yx >= lo - dmax) & (yx < hi + dmax), axis=1))
                hq, hcode = build_codes(self.hcr, idx, self.cfg)
                mid = (yx[hq[:, 0]] + yx[hq[:, 1]]) / 2
                own = np.all((mid >= lo) & (mid < hi), axis=1)
                hq, hcode = hq[own], hcode[own]
                if f is not None:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    # unique temp name: parallel workers may build the same tile at once
                    tmp = f.with_name(f"{f.stem}.{os.getpid()}.{time.time_ns()}.partial.npz")
                    np.savez(tmp, hq=hq, hcode=hcode)
                    tmp.replace(f)
            part = CodePart(hq, hcode, (lo, hi))
            self.build_seconds += time.time() - t0
            yield part


def verify(index: VolumeIndex, P, order, seed_idx, seed_xyz, coef, reject, trace=None):
    """Grow outward over `order`, SPRT-score each ROI, refit affine + plane every batch.

    trace: optional list; each batch appends dict(rois, live, ll, hit, llr, coef) for the live hypotheses
    (pose used for that batch, per-ROI log-likelihoods and hits, cumulative LLR, refitted pose). Keep H small.
    """
    cfg = index.cfg
    tree, hcr, SC = index.tree, index.hcr, cfg.sc
    ridge = np.array(cfg.ridge)
    H = len(coef)
    coef = coef.copy()
    llr = np.zeros(H)
    alive = np.ones(H, bool)
    used = np.zeros(H, int)
    hits = np.zeros(H, int)
    Xs = design(P[seed_idx])
    A0 = np.einsum("mi,mj->ij", Xs, Xs) + np.diag(ridge)
    A = np.broadcast_to(A0, (H, 3, 3)).copy()
    B = np.einsum("mi,hmk->hik", Xs, seed_xyz) + ridge[None, :, None] * coef
    lookups = 0
    for start in range(0, len(order), cfg.batch):
        live = np.flatnonzero(alive)
        if not len(live):
            break
        X = design(P[order[start:start + cfg.batch]])
        q = np.einsum("mi,hik->hmk", X, coef[live])
        qs = (q * SC).reshape(-1, 3)
        d, j = tree.query(qs, distance_upper_bound=1.0, workers=WORKERS)
        lam = tree.query_ball_point(qs, cfg.dens_r, return_length=True, workers=WORKERS) / cfg.dens_r ** 3
        p0 = np.clip(1 - np.exp(-lam), 0.01, 0.6)
        hit = np.isfinite(d)
        ll = np.where(hit, np.log(cfg.p_hit / p0), np.log((1 - cfg.p_hit) / (1 - p0))).reshape(len(live), -1)
        llr[live] += ll.sum(1)
        used[live] += len(X)
        lookups += 2 * len(qs)
        hit = hit.reshape(len(live), -1)
        hits[live] += hit.sum(1)
        Y = hcr[np.minimum(j, len(hcr) - 1)].reshape(len(live), -1, 3)
        W = hit.astype(float)
        A[live] += np.einsum("hm,mi,mj->hij", W, X, X)
        B[live] += np.einsum("hm,mi,hmk->hik", W, X, Y)
        coef_used = coef[live].copy() if trace is not None else None
        coef[live] = np.linalg.solve(A[live], B[live])
        if trace is not None:
            trace.append(dict(rois=order[start:start + cfg.batch].copy(), live=live.copy(), ll=ll.copy(),
                              hit=hit.copy(), llr=llr[live].copy(), coef_used=coef_used, coef=coef[live].copy()))
        alive[live[llr[live] < reject]] = False
    return llr, used, coef, lookups, hits


@dataclass
class Hypothesis:
    parity: int
    group: int
    llr: float
    coef: np.ndarray       # in the parity-flipped, seed-centred FOV frame
    centre: np.ndarray
    rois_used: int
    hits: int

    def to_fov(self) -> np.ndarray:
        """coef mapping [1, y, x] in the original FOV frame -> HCR (z, y, x)."""
        return _compose(self.coef, self.parity, self.centre)


def _compose(coef, parity, centre):
    """Seed-frame coef ([1, (y, parity * x) - centre]) -> original FOV frame coef ([1, y, x])."""
    out = coef.copy()
    out[0] = coef[0] - centre @ coef[1:]
    out[2] = coef[2] * parity
    return out


def apply(coef: np.ndarray, P: np.ndarray) -> np.ndarray:
    return design(P) @ coef


def seed_rotation_deg(coef_fov: np.ndarray) -> np.ndarray:
    """In-plane rotation of similarity poses (H, 3, 3), in the convention of run_bench.lateral_summary."""
    return np.degrees(np.arctan2(coef_fov[:, 2, 1], coef_fov[:, 1, 1]))


def search(P0: np.ndarray, index: VolumeIndex, truth_fn=None, log=print) -> dict:
    """Run shape-code seeding + verification over every code tile. Returns ranked survivors and stats.

    truth_fn(coefs_fov (H, 3, 3)) -> median errors (tissue um), used only for diagnostics.
    """
    cfg = index.cfg
    rng = np.random.default_rng(cfg.seed)
    t0 = time.time()
    best: list[Hypothesis] = []
    n_hyp = n_lookups = n_groups = n_quads = 0
    diag = dict(correct_seeds=0, fov_quads_with_correct_seed=0, correct_seeds_surviving=0,
                survivors_final_correct=0, survivors_final_wrong=0)
    rej: list[float] = []
    fov_q = {}
    for parity in cfg.parities:
        P = P0 * np.array([1.0, parity])
        fq = quads_2d(P, *cfg.fov_quad_d)
        if len(fq):
            fq = fq[rng.choice(len(fq), min(cfg.n_fov_quads, len(fq)), replace=False)]
            fcode, fq = codes(P, fq)
            fov_q[parity] = (P, fq, fcode.astype(np.float32))
    for ti, part in enumerate(index.parts()):
        n_quads += len(part.hq)
        for parity, (P, fq, fcode) in fov_q.items():
            matches = part.code_tree.query_ball_point(fcode, cfg.code_tol, workers=WORKERS)
            for qi, (fquad, mlist) in enumerate(zip(fq, matches)):
                if not mlist:
                    continue
                seed_xyz = index.hcr[part.hq[np.array(mlist)]]
                centre = P[fquad].mean(0)
                coef, s, res = seed_poses(P[fquad] - centre, seed_xyz)
                keep = (s >= cfg.s_range[0]) & (s <= cfg.s_range[1]) & (res <= cfg.quad_resid_fov_um * s)
                if cfg.rot_prior_deg is not None and keep.any():
                    ang = seed_rotation_deg(_compose_many(coef, parity, centre))
                    dev = (ang - cfg.rot_prior_deg[0] + 180) % 360 - 180
                    keep &= np.abs(dev) <= cfg.rot_prior_deg[1]
                if not keep.any():
                    continue
                n_groups += 1
                seed_xyz, coef = seed_xyz[keep], coef[keep]
                Pc = P - centre
                order = np.setdiff1d(np.arange(len(P)), fquad)
                order = order[np.argsort(np.linalg.norm(Pc[order], axis=1))]
                n_hyp += len(coef)
                for c0 in range(0, len(coef), cfg.max_hyp_per_group):
                    sx, cf = seed_xyz[c0:c0 + cfg.max_hyp_per_group], coef[c0:c0 + cfg.max_hyp_per_group]
                    llr, used, coef_f, lk, hits = verify(index, Pc, order, fquad, sx, cf, cfg.llr_reject)
                    n_lookups += lk
                    surv = llr > cfg.llr_reject
                    if truth_fn is not None:
                        ok0 = truth_fn(_compose_many(cf, parity, centre)) < 10
                        okf = truth_fn(_compose_many(coef_f[surv], parity, centre)) < 10
                        diag["correct_seeds"] += int(ok0.sum())
                        diag["fov_quads_with_correct_seed"] += int(ok0.any())
                        diag["correct_seeds_surviving"] += int((ok0 & surv).sum())
                        diag["survivors_final_correct"] += int(okf.sum())
                        diag["survivors_final_wrong"] += int((~okf).sum())
                        if (~ok0 & ~surv).any():
                            rej.append(float(np.median(used[~ok0 & ~surv])))
                    for h in np.flatnonzero(surv):
                        best.append(Hypothesis(parity, qi, float(llr[h]), coef_f[h], centre, int(used[h]),
                                               int(hits[h])))
                    if len(best) > 4 * cfg.keep_top:
                        best = sorted(best, key=lambda b: -b.llr)[:cfg.keep_top]
        log(f"  tile {ti + 1}/{len(index.tiles)}: {len(part.hq)} quads; {n_groups} seed groups, {n_hyp} hypotheses, "
            f"{len(best)} survivors, best llr {max((b.llr for b in best), default=float('nan')):.1f} "
            f"({time.time() - t0:.0f} s)")
        del part
    best = sorted(best, key=lambda b: -b.llr)[:cfg.keep_top]
    if truth_fn is not None:
        diag["median_rois_to_reject_wrong"] = float(np.median(rej)) if rej else None
    return dict(hypotheses=best, n_hyp=n_hyp, n_groups=n_groups, lookups=n_lookups, n_quads=n_quads,
                fov_quads={int(k): int(len(v[1])) for k, v in fov_q.items()},
                diag=diag if truth_fn is not None else None, seconds=time.time() - t0)


def _compose_many(coef, parity, centre):
    out = coef.copy()
    out[:, 0] = coef[:, 0] - np.einsum("i,hik->hk", centre, coef[:, 1:])
    out[:, 2] = coef[:, 2] * parity
    return out


# names used by the AIND capsule before the library split
HcrIndex = VolumeIndex
