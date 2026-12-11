"""Fast edge-case checks for the search core."""
import numpy as np

from cellastrometry.core import Config, VolumeIndex, build_codes, search


def test_build_codes_handles_empty_and_tiny_tiles():
    for n in (0, 3):
        hq, hc = build_codes(np.random.rand(n, 3) * 100, np.arange(n), Config())
        assert hq.shape == (0, 4) and hc.shape == (0, 4)


def test_search_skips_empty_tiles():
    rng = np.random.default_rng(0)
    V = np.vstack([rng.uniform([0, 0, 0], [60, 150, 150], (60, 3)),
                   rng.uniform([0, 900, 900], [60, 1050, 1050], (60, 3))])     # tiles in between are empty
    ix = VolumeIndex(V, Config(n_fov_quads=5), tile_um=300)
    r = search(rng.uniform(-40, 40, (15, 2)), ix, log=lambda *a: None)
    assert len(ix.tiles) == 16 and r["n_hyp"] >= 0
