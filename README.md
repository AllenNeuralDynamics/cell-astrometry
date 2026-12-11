# cell-astrometry

**cell-astrometry: blind slice-to-volume localization of cells, using the Astrometry.net approach. It finds where a
2D imaging plane sits inside a 3D cell volume, with no starting pose.**

You have a 2D slice of cell positions: for example, ROI centroids from an in vivo 2-photon imaging plane. You also have a
3D volume of cell positions from the same tissue: for example, segmented somata from an expanded ex vivo
spatial-transcriptomics block. `cell-astrometry` finds the pose of the slice inside the volume. It needs no z-stack,
no landmarks and no initial guess of position, depth, rotation or mirror.

```python
from cellastrometry import localize, Priors

res = localize(slice_yx_um, volume_zyx_um, Priors(scale=(1.5, 2.2)))
if res.accepted:
    placed = res.place(slice_yx_um)           # (z, y, x) of every slice point in the volume
    partner = res.pairs(slice_yx_um, volume_zyx_um)
```

## How it works

1. **Shape codes.**
   - Any four nearby points are described by a code that does not change with translation, rotation or scale: the two
     farthest points go to (0, 0) and (1, 1), and the other two give the code.
   - The volume's codes are indexed once, in overlapping depth slabs. This is the same idea that Astrometry.net uses
     to solve star fields with no pointing information.
2. **Hypotheses.** Each slice code that matches a volume code proposes a full pose: position, depth, rotation, scale
   and mirror.
3. **Sequential verification.**
   - Each hypothesis is checked point by point. A hit scores against the local point density, and the pose is refit
     as an affine lateral map plus a tilted plane.
   - It is dropped at 1000:1 odds against (Wald's sequential test).
4. **Acceptance.** The best pose must beat log(#hypotheses) and every pose in another basin by the same margin.
   Otherwise the result is "not found", never a confident wrong answer.

`window_search` handles sparse slices. It searches a small window around a pose predicted from another solved slice
(e.g. another plane of the same session), with the lateral map frozen.

### Stacks of slices (`localize_stack`)

Multi-plane imaging gives several slices that share one lateral map and lie along one optical axis at known offsets.
`localize_stack` solves them anchor first:

1. Search one or two **anchor** slices blind, chosen from the middle of the stack (the top is often sparse and the
   bottom may be cut off), ties broken by point count.
2. **Predict** the other slices from the solved ones: the shared lateral map, plus an axis fit (2+ solved slices) or
   the solved slice's normal times an axial-ratio range (one slice).
3. Score a **window** of translations, small rotations and scales around each prediction, with early pruning. This
   takes seconds per slice.
4. If the window abstains or its best pose is on the window edge, search a **wide window**, then fall back to a
   **blind** search.
5. **Flag** poses that needed the wide window or the fallback, or that deviate from the prediction beyond set
   tolerances. Flagged slices are never used to predict others.

```python
from cellastrometry import StackConfig, localize, localize_stack

def blind(name):
    r = localize(slices[name], volume)
    return dict(accepted=r.accepted, pose=r.pose, llr=r.llr, other_basin_llr=r.other_basin_llr,
                log_n=r.log_n, n_poses=r.n_hypotheses)

res = localize_stack(slices, offsets_um, volume, blind, stack=StackConfig(n_anchors=1))
```

## Priors (all optional)

| Prior | Default | Note |
|---|---|---|
| `scale` | 1.5–2.2 | volume µm per slice µm; a wide range costs more search |
| `depth` | whole volume | a depth band speeds the search 2–3× |
| `rotation_deg` | any | codes are rotation-invariant, so this only prunes |
| `parity` | both | mirror |
| `tile_um` | one tile | bounds memory on large volumes |

## Results on real data

On four mice (in vivo 2-photon planes → HCR spatial-transcriptomics volumes of ~100,000 cells), the AIND benchmark
capsule ([hcr-fov-blind-localize](https://github.com/AllenNeuralDynamics/hcr-fov-blind-localize)) gives:
- every session-plane searched blind: 86/94 correct, 0 wrong (all misses are slices with < 100 cells);
- `localize_stack`, one blind slice per session and the rest predicted: **95/95 correct, 0 wrong**, 27 s per
  predicted slice; wrong slices (rotated, mirrored, other animal) searched in the same windows: 0/30 accepted;
- whole-volume searches with no location prior solved;
- negative controls (a slice searched in another animal's volume) never accepted.

## Install and test

```
pip install "cell-astrometry @ git+https://github.com/AllenNeuralDynamics/cell-astrometry@v0.1.0"
uv run --group dev pytest
```

Dependencies: numpy and scipy only. Use `CELLASTROMETRY_THREADS` to cap KD-tree threads (containers often report
the whole host's CPUs).

## Related work

- Astrometry.net (Lang et al. 2010)
- NucleiSky (Hidalgo-Cenalmor et al. 2026)
- TRU-FACT / SomaPrint (Wang et al. 2026)
- a-contrario / AC-RANSAC (Moisan et al. 2012)
- Wald's sequential probability ratio test (1945)
