"""Anchor-first localization of a stack of slices imaged through one objective (e.g. multi-plane 2-photon).

Slices of one session share the lateral map (rotation, scale, parity, tilt) and lie along one optical axis, at
known relative offsets (e.g. scanfield z). So one slice solved blind predicts the rest:

1. **Anchors.** Search blind only one or two slices, taken from the middle of the stack (the top is often sparse,
   the bottom may be cut off), ties broken by point count. If an anchor abstains, try the next candidate.
2. **Prediction.** From the solved slices: with 2+ slices the whole pose is fitted linearly against the offset (the
   centre follows the optical axis; the lateral map follows depth-dependent magnification); with one slice, its
   lateral map and its normal x an axial-ratio range x the offset.
3. **Window.** Score a grid of translations, small in-plane rotations and scales around the prediction, with the
   lateral map frozen per pose and early pruning, so a slice takes seconds instead of minutes. The best pose is then
   refitted with the lateral map loosely bound.
4. **Widen, then fall back.** If the window abstains, or its best pose lies on the window edge, a wider window is
   searched; if that abstains too, the slice is searched blind.
5. **Flags.** Poses that needed the wide window or the blind fallback, or that deviate from the prediction beyond
   the flag tolerances, are flagged for review and never used to predict other slices.

Acceptance is the same as the blind search: best LLR > log(#poses tried for this slice) and beats every other
basin by the same margin.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace
from typing import Callable

import numpy as np

from .core import Config, VolumeIndex, apply, design, verify
from .warm import plane_normal


@dataclass
class Window:
    """Pose grid around a prediction (volume um and degrees)."""
    lat_um: float = 100.0              # lateral disk radius
    lat_step: float = 4.0
    dz_um: float = 60.0                # axial half-range around the prediction (or around the ratio range)
    z_step: float = 6.0
    rot_deg: float = 4.0               # in-plane rotation half-range
    rot_step: float = 2.0
    scale_frac: float = 0.03           # relative scale half-range (magnification drifts with depth)
    scale_step: float = 0.015
    axial_ratio: tuple[float, float] = (1.5, 3.5)   # one solved slice: volume um per offset unit along the normal


def wide_window() -> Window:
    return Window(lat_um=200.0, lat_step=6.0, dz_um=150.0, z_step=8.0, rot_deg=12.0, rot_step=3.0, scale_frac=0.08,
                  scale_step=0.04, axial_ratio=(1.0, 4.5))


@dataclass
class StackConfig:
    n_anchors: int = 1                 # slices to solve blind (1 or 2)
    max_blind: int = 3                 # blind attempts for anchors before giving up
    window: Window = field(default_factory=Window)
    wide: Window = field(default_factory=wide_window)
    reject: float = -10.0              # SPRT pruning threshold inside windows (nats)
    polish_ridge: float = 1e5          # lateral ridge for the final refit (1e12 = frozen)
    fallback_blind: bool = True
    basin_um: float = 10.0             # other basin: median placement differs by >= this (axial scaled by lat/z tol)
    chunk: int = 50_000
    # flag tolerances: deviation of the accepted pose from the prediction (to be calibrated on the 95-plane batch)
    flag_lat_um: float = 40.0
    flag_axial_um: float = 50.0        # only with an axis fit (2+ solved slices)
    flag_rot_deg: float = 3.0
    flag_scale_frac: float = 0.04
    flag_anchor_rot_deg: float = 3.0   # two anchors whose lateral maps disagree
    flag_anchor_scale_frac: float = 0.05


@dataclass
class SliceResult:
    name: str
    role: str                          # anchor | warm | fallback | skipped
    accepted: bool
    pose: np.ndarray | None
    llr: float | None
    other_basin_llr: float | None
    log_n: float
    n_poses: int
    stage: str                         # blind | window | wide | fallback | none
    flags: list[str] = field(default_factory=list)
    predicted: np.ndarray | None = None
    predicted_from: list[str] = field(default_factory=list)
    mode: str = ""
    deviation: dict | None = None
    seconds: float = 0.0
    window_cells: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("pose", "predicted"):
            d[k] = None if d[k] is None else np.asarray(d[k]).tolist()
        return d


def anchor_order(offsets: dict[str, float], n_points: dict[str, int]) -> list[str]:
    """Slices ranked as anchor candidates: closest to the middle of the stack first, then most points."""
    vals = np.array(list(offsets.values()), float)
    mid = (vals.min() + vals.max()) / 2
    return sorted(offsets, key=lambda k: (round(abs(offsets[k] - mid), 6), -n_points[k], k))


def lateral_delta(ref: np.ndarray, pose: np.ndarray) -> tuple[float, float]:
    """In-plane rotation (deg) and scale ratio of `pose`'s lateral map relative to `ref`'s."""
    B, L = np.asarray(ref)[1:], np.asarray(pose)[1:]
    K = L @ B.T @ np.linalg.inv(B @ B.T)          # L ~ K B
    rot = np.degrees(np.arctan2(K[0, 1] - K[1, 0], K[0, 0] + K[1, 1]))
    return float(rot), float(np.sqrt(abs(np.linalg.det(K))))


def predict(sources: list[tuple[np.ndarray, float]], target_offset: float, win: Window,
            min_lat_spread: float = 50.0):
    """Predicted pose for a slice at `target_offset` from solved (pose, offset) pairs.

    With 2+ slices the whole pose is linear in the offset: the centre follows the optical axis, and the lateral map
    follows depth-dependent magnification (remote focusing), unless the slices span < `min_lat_spread` offset units.
    Returns (base pose, unit axis, axial steps relative to base, centre-of-range pose, mode).
    """
    coefs = [np.asarray(c, float) for c, _ in sources]
    offs = np.array([o for _, o in sources], float)
    lat = np.mean([c[1:] for c in coefs], axis=0)
    if len(sources) >= 2 and np.ptp(offs) > 1e-6:
        A = np.column_stack([np.ones(len(offs)), offs])
        fit = np.linalg.lstsq(A, np.array([c.ravel() for c in coefs]), rcond=None)[0].reshape(2, 3, 3)
        unit = fit[1, 0] / np.linalg.norm(fit[1, 0])
        unit = unit * np.sign(unit[0] or 1.0)
        base = fit[0] + fit[1] * target_offset
        if np.ptp(offs) < min_lat_spread:
            base[1:] = lat                               # too little spread to extrapolate the lateral map
        steps = np.arange(-win.dz_um, win.dz_um + 1e-9, win.z_step)
        return base, unit, steps, base, f"axis fit to {len(sources)} slices"
    k = int(np.argmin(np.abs(offs - target_offset)))
    c = coefs[k]
    unit = plane_normal(c)
    d = target_offset - offs[k]
    lo, hi = sorted([win.axial_ratio[0] * d, win.axial_ratio[1] * d])
    steps = np.arange(lo - win.dz_um, hi + win.dz_um + 1e-9, win.z_step)
    base = np.vstack([c[0], lat])
    mid = base.copy()
    mid[0] = c[0] + unit * (sum(win.axial_ratio) / 2) * d
    return base, unit, steps, mid, f"normal of one slice, {lo:.0f}..{hi:.0f} along axis"


def lateral_maps(base: np.ndarray, centroid: np.ndarray, win: Window) -> tuple[np.ndarray, np.ndarray]:
    """Poses (K, 3, 3) for each in-plane rotation x scale about the slice centroid, and their (rot deg, scale)."""
    rots = np.arange(-win.rot_deg, win.rot_deg + 1e-9, win.rot_step) if win.rot_deg > 0 else np.zeros(1)
    scales = 1 + (np.arange(-win.scale_frac, win.scale_frac + 1e-9, win.scale_step) if win.scale_frac > 0
                  else np.zeros(1))
    L0 = base[1:]
    out, rs = [], []
    for r in rots:
        t = np.radians(r)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        for s in scales:
            L = s * R.T @ L0
            out.append(np.vstack([base[0] + centroid @ L0 - centroid @ L, L]))
            rs.append((r, s))
    return np.array(out), np.array(rs, float)


def translations(unit: np.ndarray, steps: np.ndarray, win: Window) -> tuple[np.ndarray, np.ndarray]:
    """Offsets (T, 3): axial steps along `unit` x a lateral disk grid; and their (axial, lateral radius)."""
    u = unit / np.linalg.norm(unit)
    e1 = np.cross(u, [1.0, 0, 0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(u, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    g = np.arange(-win.lat_um, win.lat_um + 1e-9, win.lat_step)
    gy, gx = np.meshgrid(g, g, indexing="ij")
    disk = np.hypot(gy, gx) <= win.lat_um
    gy, gx = gy[disk], gx[disk]
    off = (steps[:, None, None] * u + (gy[:, None] * e1 + gx[:, None] * e2)[None]).reshape(-1, 3)
    par = np.column_stack([np.repeat(steps, len(gy)), np.tile(np.hypot(gy, gx), len(steps))])
    return off, par


def _on_edge(p: dict, steps: np.ndarray, win: Window) -> bool:
    return bool(p["lat"] > win.lat_um - 1.5 * win.lat_step
                or (len(steps) > 1 and (p["axial"] <= steps.min() + 1e-6 or p["axial"] >= steps.max() - 1e-6))
                or (win.rot_deg > 0 and abs(p["rot"]) >= win.rot_deg - 1e-6)
                or (win.scale_frac > 0 and abs(p["scale"] - 1) >= win.scale_frac - 1e-6))


def _with_cfg(ix: VolumeIndex, cfg: Config) -> VolumeIndex:
    """Shallow copy of an index with another Config (same points and KD-tree)."""
    new = object.__new__(VolumeIndex)
    new.__dict__.update(ix.__dict__)
    new.cfg = cfg
    return new


def score_window(P: np.ndarray, volume_zyx: np.ndarray, base: np.ndarray, unit: np.ndarray, steps: np.ndarray,
                 win: Window, cfg: Config, reject: float = -10.0, chunk: int = 50_000, basin_um: float = 10.0) -> dict:
    """SPRT-score every window pose with the lateral map frozen (translation-only refit), one lateral map at a time.

    Returns dict(pose, llr, other_basin_llr, n_poses, grid (best grid point), index).
    """
    c = P.mean(0)
    maps, rs = lateral_maps(base, c, win)
    off, tpar = translations(unit, steps, win)
    # crop the volume to every placement the window can produce
    centre = apply(base, c[None])[0]
    rad = np.linalg.norm(P - c, axis=1).max() * np.linalg.norm(base[1:], axis=1).max() * (1 + win.scale_frac)
    reach = np.abs(off).max(0) + rad + 60.0
    V = volume_zyx[np.all(np.abs(volume_zyx - centre) <= reach, axis=1)]
    ix = VolumeIndex(V, replace(cfg, ridge=(cfg.ridge[0], 1e12, 1e12)))
    order = np.argsort(np.linalg.norm(P - c, axis=1))
    keep_llr, keep_coef, keep_par = [], [], []
    for k, m in enumerate(maps):
        for s in range(0, len(off), chunk):
            o = off[s:s + chunk]
            coefs = np.repeat(m[None], len(o), axis=0)
            coefs[:, 0] += o
            llr, _, cf, _, _ = verify(ix, P, order, np.zeros(0, int), np.zeros((len(o), 0, 3)), coefs, reject=reject)
            alive = np.flatnonzero(llr > reject)
            if not len(alive):
                alive = np.array([int(np.argmax(llr))])
            keep_llr.append(llr[alive])
            keep_coef.append(cf[alive])
            keep_par.append(np.column_stack([tpar[s + alive], np.repeat(rs[k][None], len(alive), axis=0)]))
    llr, coef_f, par = np.concatenate(keep_llr), np.concatenate(keep_coef), np.concatenate(keep_par)
    b = int(np.argmax(llr))
    fin = np.einsum("mi,hik->hmk", design(P), coef_f)
    # basin distance in lateral-tolerance units: axial differences count lat_tol / z_tol as much
    w = np.array([cfg.lat_tol / cfg.z_tol, 1.0, 1.0])
    dist = np.median(np.linalg.norm((fin - fin[b]) * w, axis=2), axis=1)
    other = llr[(dist >= basin_um) & (llr > reject)]
    return dict(pose=coef_f[b], llr=float(llr[b]), other_basin_llr=float(other.max()) if len(other) else None,
                n_poses=len(maps) * len(off),
                grid=dict(axial=float(par[b, 0]), lat=float(par[b, 1]), rot=float(par[b, 2]), scale=float(par[b, 3])),
                index=ix)


def polish(P: np.ndarray, ix: VolumeIndex, pose: np.ndarray, ridge: float, basin_um: float = 10.0):
    """Refit the best pose with the lateral map loosely bound; keep it only if the evidence does not drop."""
    order = np.argsort(np.linalg.norm(P - P.mean(0), axis=1))
    z0, z3 = np.zeros(0, int), np.zeros((1, 0, 3))
    l0, *_ = verify(ix, P, order, z0, z3, pose[None], reject=-np.inf)
    loose = _with_cfg(ix, replace(ix.cfg, ridge=(ix.cfg.ridge[0], ridge, ridge)))
    l1, _, c1, _, _ = verify(loose, P, order, z0, z3, pose[None], reject=-np.inf)
    moved = float(np.median(np.linalg.norm(apply(c1[0], P) - apply(pose, P), axis=1)))
    if l1[0] >= l0[0] and moved < basin_um:
        return c1[0], float(l1[0]), True
    return pose, float(l0[0]), False


def deviation(pred_mid: np.ndarray, pose: np.ndarray, unit: np.ndarray, P: np.ndarray) -> dict:
    """How far an accepted pose is from the prediction, at the slice centroid (volume um, deg)."""
    c = P.mean(0)
    d = apply(pose, c[None])[0] - apply(pred_mid, c[None])[0]
    ax = float(d @ unit)
    rot, sc = lateral_delta(pred_mid, pose)
    return dict(axial_um=ax, lateral_um=float(np.linalg.norm(d - ax * unit)), rotation_deg=rot, scale_ratio=sc,
                median_point_um=float(np.median(np.linalg.norm(apply(pose, P) - apply(pred_mid, P), axis=1))))


def warm_slice(name: str, P: np.ndarray, volume_zyx: np.ndarray, sources: list[tuple[np.ndarray, float]],
               offset: float, cfg: Config, st: StackConfig, log=print) -> SliceResult:
    """Window, then (if it abstains or hits the edge) wide window, around the prediction from `sources`."""
    t0 = time.time()
    n_tot, stages = 0, []
    for stage, win in (("window", st.window), ("wide", st.wide)):
        base, unit, steps, mid, mode = predict(sources, offset, win)
        w = score_window(P, volume_zyx, base, unit, steps, win, cfg, st.reject, st.chunk, st.basin_um)
        n_tot += w["n_poses"]
        pose, llr, polished = polish(P, w["index"], w["pose"], st.polish_ridge, st.basin_um)
        log_n = float(np.log(n_tot))
        other = w["other_basin_llr"]
        acc = bool(llr > log_n and (other is None or llr - other > log_n))
        edge = _on_edge(w["grid"], steps, win)
        r = SliceResult(name, "warm", acc, pose, llr, other, log_n, n_tot, stage, predicted=mid, mode=mode,
                        window_cells=len(w["index"].hcr),
                        extra=dict(polished=polished, grid=w["grid"], on_edge=edge, unit=unit.tolist()))
        stages.append(r)
        log(f"  {name} {stage}: {w['n_poses']} poses, llr {llr:.1f}, other {other}, logN {log_n:.1f}, "
            f"accepted={acc}, edge={edge} ({time.time() - t0:.1f} s)")
        if acc and not edge:
            break
    acc = [r for r in stages if r.accepted]
    r = acc[-1] if acc else stages[-1]
    if r.stage == "wide":
        r.flags.append("needed_wide_window")
    if r.accepted and r.extra["on_edge"]:
        r.flags.append(f"{r.stage}_edge")
    r.seconds = time.time() - t0
    return r


def flag_deviation(r: SliceResult, P: np.ndarray, st: StackConfig) -> None:
    unit = np.asarray(r.extra.get("unit", plane_normal(r.predicted)))
    dev = deviation(r.predicted, r.pose, unit, P)
    r.deviation = dev
    if dev["lateral_um"] > st.flag_lat_um:
        r.flags.append(f"lateral_shift {dev['lateral_um']:.0f}")
    if r.mode.startswith("axis fit") and abs(dev["axial_um"]) > st.flag_axial_um:
        r.flags.append(f"axial_shift {dev['axial_um']:.0f}")
    if abs(dev["rotation_deg"]) > st.flag_rot_deg:
        r.flags.append(f"rotation {dev['rotation_deg']:.1f}")
    if abs(dev["scale_ratio"] - 1) > st.flag_scale_frac:
        r.flags.append(f"scale {dev['scale_ratio']:.3f}")


def localize_stack(slices: dict[str, np.ndarray], offsets: dict[str, float], volume_zyx: np.ndarray,
                   blind: Callable[[str], dict], config: Config | None = None, stack: StackConfig | None = None,
                   log=print) -> dict[str, SliceResult]:
    """Localize every slice of a stack: blind anchors, then warm-started windows.

    slices: name -> (N, 2) (y, x) slice um. offsets: name -> position along the optical axis in the slice's own
    units (e.g. scanfield z um; larger = deeper, i.e. larger volume z, unless `Window.axial_ratio` is negative).
    blind(name) -> dict(accepted, pose (3, 3) or None, llr, other_basin_llr, log_n, n_poses, ...) runs the blind
    search for one slice (e.g. `api.localize` with priors); other keys are kept in `SliceResult.extra`.
    """
    cfg = config or Config()
    st = stack or StackConfig()
    V = np.asarray(volume_zyx, float)
    res: dict[str, SliceResult] = {}
    tried_blind: set[str] = set()

    def run_blind(name: str, role: str) -> SliceResult:
        t0 = time.time()
        b = blind(name)
        tried_blind.add(name)
        core = ("accepted", "pose", "llr", "other_basin_llr", "log_n", "n_poses")
        return SliceResult(name, role, bool(b["accepted"]), None if b.get("pose") is None else np.asarray(b["pose"]),
                           b.get("llr"), b.get("other_basin_llr"), float(b.get("log_n", 0.0)),
                           int(b.get("n_poses", 0)), "blind" if role == "anchor" else "fallback",
                           seconds=time.time() - t0, extra={k: v for k, v in b.items() if k not in core})

    # 1. anchors from the middle of the stack
    order = anchor_order(offsets, {k: len(v) for k, v in slices.items()})
    anchors: list[str] = []
    for name in order[:st.max_blind]:
        if len(anchors) >= st.n_anchors:
            break
        r = run_blind(name, "anchor")
        res[name] = r
        log(f"anchor {name}: accepted={r.accepted} llr={r.llr} ({r.seconds:.0f} s)")
        if r.accepted:
            anchors.append(name)
    if len(anchors) == 2:
        rot, sc = lateral_delta(res[anchors[0]].pose, res[anchors[1]].pose)
        if abs(rot) > st.flag_anchor_rot_deg or abs(sc - 1) > st.flag_anchor_scale_frac:
            for a in anchors:
                res[a].flags.append(f"anchor_disagreement rot={rot:.1f} scale={sc:.3f}")
    sources = {a: res[a].pose for a in anchors}
    if not sources:
        for name in slices:
            res.setdefault(name, SliceResult(name, "skipped", False, None, None, None, 0.0, 0, "none",
                                             flags=["no_anchor"]))
        return res

    # 2.-5. remaining slices, nearest to a solved slice first, re-predicted as sources accumulate
    todo = [n for n in slices if n not in sources]
    while todo:
        name = min(todo, key=lambda n: (min(abs(offsets[n] - offsets[s]) for s in sources), n))
        todo.remove(name)
        P = np.asarray(slices[name], float)
        src = sorted(sources)
        r = warm_slice(name, P, V, [(sources[s], offsets[s]) for s in src], offsets[name], cfg, st, log)
        r.predicted_from = src
        if name in res:                                # an anchor candidate that abstained blind
            r.extra["blind_llr"] = res[name].llr
        if not r.accepted and st.fallback_blind and name not in tried_blind:
            fb = run_blind(name, "fallback")
            fb.predicted, fb.predicted_from, fb.mode = r.predicted, src, r.mode
            fb.extra.update(window_llr=r.llr, unit=r.extra["unit"])
            fb.n_poses += r.n_poses
            fb.seconds += r.seconds
            r = fb
            if r.accepted:
                r.flags.append("fallback_blind")
        if r.accepted and r.pose is not None and r.predicted is not None:
            flag_deviation(r, P, st)
        res[name] = r
        log(f"{name}: {r.role}/{r.stage} accepted={r.accepted} flags={r.flags} ({r.seconds:.1f} s)")
        if r.accepted and not r.flags:
            sources[name] = r.pose
    return res
