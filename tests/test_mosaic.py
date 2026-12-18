"""Tests for the tiling."""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits

from gmrtbeam.core import lm2sky, make_wcs
from gmrtbeam.fit import BeamEllipse, BeamFitter
from gmrtbeam.mosaic import (
    Annulus,
    Circle,
    Ellipse,
    GMRTMosaic,
    Hexagon,
    Polygon,
    Region,
    lattice,
)


@pytest.fixture
def mosaic(beam):
    return GMRTMosaic(nbeams=160, beam=beam, fitter=BeamFitter(beam, model="elliptical"))


def _unique(X, Y):
    return len({(round(x, 6), round(y, 6)) for x, y in zip(X, Y, strict=True)})


@pytest.mark.parametrize("nbeams", [1, 7, 100, 160, 480])
def test_exactly_n_unique_beams(beam, nbeams):
    mosaic = GMRTMosaic(nbeams=nbeams, beam=beam)
    X, Y = mosaic.tile()
    assert len(X) == nbeams and _unique(X, Y) == nbeams
    ellipse = mosaic.ellipse
    assert np.hypot(X.mean(), Y.mean()) < ellipse.a
    assert mosaic.region.contains(X, Y).all()


def test_recenter(mosaic):
    X, Y = mosaic.tile(recenter=True)
    assert np.hypot(X, Y).min() == pytest.approx(0.0, abs=1e-9)
    X, Y = mosaic.tile(recenter=False)
    assert np.hypot(X, Y).min() > 0.1 * mosaic.ellipse.b


def test_neighbours_touch(mosaic):
    """Nearest neighbours sit one lattice spacing apart, i.e. touching at the isophote."""
    X, Y = mosaic.tile()
    e = mosaic.ellipse
    d = np.hypot(X[:, None] - X[None], Y[:, None] - Y[None])
    np.fill_diagonal(d, np.inf)
    assert d.min() == pytest.approx(min(e.b, np.hypot(np.sqrt(3) / 2 * e.a, e.b / 2)), rel=1e-6)


def test_filling_factor_and_radius(mosaic):
    mosaic.tile()
    e = mosaic.ellipse
    assert mosaic.farea == pytest.approx(160 * e.a * e.b / (4 * mosaic.radius**2))
    # NOTE: Hexagonal packing of touching ellipses fills π/(2√3) ≈ 0.91 of the plane.
    assert 0.8 < mosaic.farea < 1.0


@pytest.mark.parametrize(
    "template",
    [Circle(1.0), Hexagon(size=1.0, theta=0.3), Ellipse(1.0, 0.5, 0.4), Polygon()],
)
def test_size_mode_shapes(mosaic, template):
    X, Y = mosaic.tile(region=template)
    assert len(X) == 160 and mosaic.region.contains(X, Y).all()
    assert type(mosaic.region) is type(template)
    assert 0.8 < mosaic.farea < 1.05


def test_fixed_mode(mosaic):
    X, Y = mosaic.tile(region=Circle(400.0), mode="fixed")
    assert np.all(np.hypot(X, Y) <= 400.0) and len(X) == 160
    mosaic.nbeams = None
    X, Y = mosaic.tile(region=Circle(400.0), mode="fixed")
    assert len(X) > 160
    X, Y = mosaic.tile(region=Annulus(100.0, 400.0), mode="fixed")
    r = np.hypot(X, Y)
    assert len(X) > 0 and np.all((r >= 100.0) & (r <= 400.0))


def test_overlap_mode(mosaic):
    X, Y = mosaic.tile(region=Circle(100.0), mode="overlap")
    assert len(X) == 160 and np.all(np.hypot(X, Y) <= 100.0)
    # NOTE: More beams in the same area means more overlap: smaller tiled ellipses.
    assert mosaic.tiled.a < mosaic.ellipse.a
    assert mosaic.overlap > 0.5
    X, Y = mosaic.tile(region=Annulus(30.0, 100.0), mode="overlap")
    assert len(X) == 160


def test_size_mode_rejects_annulus(mosaic):
    with pytest.raises(NotImplementedError):
        mosaic.tile(region=Annulus(0.5, 1.0))


def test_regions():
    assert Polygon().gauge(np.array([0.5, 1.0, 0.0]), np.array([0.0, 0.0, 2.0])) == pytest.approx(
        [0.5, 1.0, 2.0]
    )
    hexagon = Hexagon(size=2.0)
    assert hexagon.area == pytest.approx(3 * np.sqrt(3) / 2 * 4)
    assert hexagon.contains(np.array([1.9]), np.array([0.0]))[0]
    assert not hexagon.contains(np.array([0.0]), np.array([1.9]))[0]
    for region in (Circle(2.0), hexagon, Ellipse(2.0, 0.5, 1.0), Annulus(1.0, 2.0), Polygon()):
        assert Region.from_dict(region.to_dict()) == region


def test_lattice_spacing():
    e = BeamEllipse(a=2.0, b=1.0, theta=0.0)
    X, _ = lattice(e, 10.0)
    assert np.unique(np.round(X, 9)).size > 1
    dx = np.diff(np.unique(np.round(X, 9)))
    assert dx == pytest.approx(np.sqrt(3) / 2 * 2.0)


def test_sky_outputs(mosaic):
    mosaic.tile()
    coords = mosaic.coords
    assert len(coords) == 160
    assert coords[0].separation(mosaic.beam.coords).arcsec == pytest.approx(0.0, abs=1e-6)
    table = mosaic.table()
    assert len(table) == 160 and table.meta["NBEAMS"] == 160
    assert np.rad2deg(table["ra_rad"]) == pytest.approx(table["ra"].value)


def test_wcs_scale(mosaic):
    mosaic.tile()
    wcs = mosaic.wcs
    cdelt = abs(wcs.wcs.cdelt[1]) * 3600
    assert cdelt == pytest.approx(2.2 * (mosaic.radius + mosaic.ellipse.a) / mosaic.NPIX)
    assert wcs.wcs.cdelt[0] < 0
    with pytest.raises(RuntimeError):
        GMRTMosaic(nbeams=10, beam=mosaic.beam).wcs


def test_coverage(mosaic):
    mosaic.nbeams = 19
    mosaic.tile()
    stats = mosaic.stats(npix=41)
    assert stats["fraction"] > 0.6 and stats["mean"] > 0.5
    resp = mosaic.response(*mosaic.grid)
    assert resp == pytest.approx(1.0)
    hits = mosaic.hits(41)
    assert hits.max() >= 1


def test_coverage_over_time(mosaic):
    mosaic.nbeams = 7
    mosaic.tile()
    t0 = mosaic.beam.time
    with pytest.warns(UserWarning, match="Coverage"):
        table = mosaic.over_time([t0, t0 + 3 * u.hour], npix=25, threshold=1.0)
    assert len(table) == 2
    assert table["fraction"][0] == pytest.approx(mosaic.stats(npix=25)["fraction"])
    assert table["fraction"][1] != pytest.approx(table["fraction"][0])


def test_fits_ds9_and_json(mosaic, tmp_path):
    mosaic.nbeams = 19
    mosaic.tile()
    mosaic.to_fits(tmp_path / "tiling.fits", npix=33)
    with fits.open(tmp_path / "tiling.fits") as hdul:
        assert hdul[0].data.shape == (33, 33)
        assert hdul[0].header["NBEAMS"] == 19
        assert len(hdul["BEAMS"].data) == 19
    mosaic.to_fits(tmp_path / "hits.fits", npix=33, coverage=False)
    mosaic.to_ds9(tmp_path / "tiling.reg")
    lines = (tmp_path / "tiling.reg").read_text().splitlines()
    assert sum(line.startswith("ellipse(") for line in lines) == 19
    assert lines[3].endswith("# text={0}")
    mosaic.save(tmp_path / "run.json")
    loaded = GMRTMosaic.load(tmp_path / "run.json")
    assert loaded.grid[0] == pytest.approx(mosaic.grid[0])
    assert loaded.ellipse == mosaic.ellipse and loaded.region == mosaic.region
    assert loaded.beam.to_dict() == mosaic.beam.to_dict()


def test_ellipse_only(beam):
    """A mosaic can be built from an ellipse alone, without a fitter."""
    mosaic = GMRTMosaic(nbeams=10, beam=beam, ellipse=BeamEllipse(a=10.0, b=5.0, theta=0.3))
    X, _ = mosaic.tile()
    assert len(X) == 10 and mosaic.fitter is None


def test_plot(mosaic, tmp_path):
    from astropy.coordinates import SkyCoord

    mosaic.nbeams = 19
    mosaic.tile()
    targets = SkyCoord([180.001], [30.001], unit="deg")
    mosaic.plot(show=False, save=str(tmp_path / "tiling.png"), targets=targets, sources=targets)
    assert (tmp_path / "tiling.png").exists()


def test_maxradius(mosaic):
    mosaic.nbeams = 5000
    with pytest.warns(UserWarning, match="HWHM"):
        X, _ = mosaic.tile(maxradius=0.05)
    assert mosaic.radius == pytest.approx(0.05 * mosaic.beam.hwhm * 60)
    assert 0 < len(X) < 5000


@pytest.mark.parametrize("fmt", ["ds9", "crtf"])
@pytest.mark.parametrize("frame", ["icrs", "apparent"])
def test_region_files_parse_with_the_right_orientation(beam, tmp_path, fmt, frame):
    """Read the region files back with astropy-regions, and check sizes and orientation."""
    regions = pytest.importorskip("regions")
    from gmrtbeam.core import GMRTBeam

    beam = GMRTBeam(
        f0=beam.f0,
        rastr=beam.rastr,
        decstr=beam.decstr,
        datestr=beam.datestr,
        timestr=beam.timestr,
        gac=beam.gac,
        frame=frame,
    )
    ellipse = BeamEllipse(a=40.0, b=10.0, theta=np.deg2rad(30.0))
    mosaic = GMRTMosaic(nbeams=7, beam=beam, ellipse=ellipse)
    mosaic.tile()
    path = tmp_path / f"tiling.{fmt}"
    getattr(mosaic, f"to_{fmt}")(path)
    parsed = regions.Regions.read(path, format=fmt)
    ellipses = [r for r in parsed if isinstance(r, regions.EllipseSkyRegion)]
    assert len(ellipses) == 7
    first = ellipses[0]
    sizes = sorted([first.width.to_value(u.arcsec), first.height.to_value(u.arcsec)])
    assert sizes == pytest.approx([10.0, 40.0], rel=1e-3)
    # NOTE: Points along the major axis (θ = 30° from East towards North) must fall inside the
    # parsed ellipse, and points along the minor axis at the same distance must not.
    wcs = make_wcs(SkyCoord(beam.coords.transform_to("icrs")), beam.cellsize, beam.npix)
    center = mosaic.coords[0]
    along = lm2sky(beam.coords, *(15.0 * np.array([np.cos(ellipse.theta), np.sin(ellipse.theta)])))
    across = lm2sky(
        beam.coords, *(15.0 * np.array([-np.sin(ellipse.theta), np.cos(ellipse.theta)]))
    )
    assert center.separation(beam.coords).arcsec < 1e-6
    assert first.contains(SkyCoord(along.transform_to("icrs")), wcs)
    assert not first.contains(SkyCoord(across.transform_to("icrs")), wcs)


def test_region_segments_and_annulus_regions(beam, tmp_path):
    assert len(Circle(1.0).segments()) == 1
    pieces = Annulus(1.0, 2.0).segments(90)
    assert len(pieces) == 2
    assert np.hypot(*pieces[0]) == pytest.approx(2.0) and np.hypot(*pieces[1]) == pytest.approx(1.0)
    mosaic = GMRTMosaic(nbeams=None, beam=beam, ellipse=BeamEllipse(a=20.0, b=10.0))
    mosaic.tile(region=Annulus(30.0, 80.0), mode="fixed")
    mosaic.to_ds9(tmp_path / "a.reg")
    mosaic.to_crtf(tmp_path / "a.crtf")
    assert (tmp_path / "a.reg").read_text().count("polygon(") == 2
    assert (tmp_path / "a.crtf").read_text().count("ann poly[") == 2
