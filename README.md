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
- 13/14 first sessions solved blind;
- 91/95 session-planes accepted with warm starts, 0 wrong;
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
