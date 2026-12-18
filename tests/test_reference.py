"""
Compare gmrtbeam with the original GMRT pipeline in refs/at (skipped if refs/ is absent).

refs/ is gitignored and read-only: these tests only import it.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from gmrtbeam.core import ARCSEC, GMRTANTS
from gmrtbeam.fit import BeamEllipse
from gmrtbeam.mosaic import GMRTMosaic

REFS = Path(__file__).parents[1] / "refs" / "at"
pytestmark = pytest.mark.skipif(not REFS.is_dir(), reason="refs/at is not available")


@pytest.fixture(scope="module")
def at(request):
    """Import the reference modules, stubbing their plotting-only optional imports."""
    stubs = {}
    for name in ("astroquery", "astroquery.skyview", "astroquery.vizier"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                module = types.ModuleType(name)
                module.SkyView = module.Vizier = None  # type: ignore[attr-defined]
                stubs[name] = sys.modules[name] = module
    sys.path.insert(0, str(REFS))
    try:
        import gmrt_par
        import make_beam
        import make_tile
        import set_obs_par

        yield types.SimpleNamespace(par=gmrt_par, beam=make_beam, tile=make_tile, obs=set_obs_par)
    finally:
        sys.path.remove(str(REFS))
        for name in stubs:
            sys.modules.pop(name, None)


def test_antenna_table(at):
    for name, xyz in GMRTANTS.items():
        assert at.par.antenna_table[name]["xyz"] == pytest.approx(list(xyz))
    assert at.par.antenna_names[:30] == tuple(GMRTANTS)


def test_mask_decoding(at):
    from gmrtbeam.core import mask2ants

    for mask in (17334271, 121176063, 51970047, 1073741823):
        assert mask2ants(mask) == at.obs.ant_mask2str(mask).split(",")


def test_uvw_and_beam(at, beam):
    table = {a: {"xyz": list(GMRTANTS[a]), "uvw": [0, 0, 0]} for a in beam.gac}
    at.obs.xyz2uvw(table, beam.ha, beam.hadec_dec, beam.f0 * 1e6)
    uvw = np.asarray([table[a]["uvw"] for a in beam.gac])
    assert uvw == pytest.approx(beam.uvw, rel=1e-12)
    assert at.obs.beamsize(table) == pytest.approx(np.deg2rad(beam.size))
    L = np.array([0.0, 3.0, -7.5, 20.0]) / ARCSEC
    M = np.array([0.0, -4.0, 2.5, 11.0]) / ARCSEC
    ref = np.array(
        [
            at.beam.pc_beam(len(uvw), uvw, l, m, np.sqrt(1 - l * l - m * m))
            for l, m in zip(L, M, strict=True)
        ]
    )
    assert beam.response(L * ARCSEC, M * ARCSEC) == pytest.approx(ref / ref[0], abs=1e-10)


@pytest.mark.parametrize("nbeams", [100, 160, 480])
@pytest.mark.parametrize("theta", [0.0, 30.0, 75.0])
def test_tiling_radius(at, beam, nbeams, theta):
    a, b = 42.7, 21.3
    at.tile.Tile_Recentre = True
    _, _, rref, nref, _ = at.tile.optimise_tiling(a, b, theta, nbeams)
    mosaic = GMRTMosaic(
        nbeams=nbeams,
        beam=beam,
        ellipse=BeamEllipse(a=a, b=b, theta=np.deg2rad(theta)),
    )
    mosaic.tile()
    assert nref == nbeams == len(mosaic.grid[0])
    # NOTE: The reference stops once ≥ 95% of the beams fit with ≥ 85% filling, so its
    # radius is a little looser than ours, which is the tightest circle holding N beams.
    assert mosaic.radius == pytest.approx(rref, rel=0.1)
    assert mosaic.radius <= rref * 1.02
