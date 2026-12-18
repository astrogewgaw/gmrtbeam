"""Tests for beam simulation, orientation and the WCS."""

import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from gmrtbeam import core
from gmrtbeam.core import (
    ARCSEC,
    BeamMode,
    GMRTBeam,
    band,
    firstnull,
    lm2sky,
    make_wcs,
    pbradius,
    primarybeam,
    sky2lm,
    xyz2uvw,
)


def test_xyz2uvw_hand_computed():
    # NOTE: At H = 0, u is the East (Y) component; at δ = 90°, v = −X and w = Z.
    lam = core.CLIGHT / 1e6  # metres per wavelength at 1 MHz
    assert xyz2uvw(np.array([0.0, lam, 0.0]), 0.0, 0.3, 1.0) == pytest.approx([1.0, 0.0, 0.0])
    assert xyz2uvw(np.array([lam, 0.0, 0.0]), 0.0, np.pi / 2, 1.0) == pytest.approx(
        [0, -1, 0], abs=1e-12
    )
    assert xyz2uvw(np.array([0.0, 0.0, lam]), 0.0, np.pi / 2, 1.0) == pytest.approx(
        [0, 0, 1], abs=1e-12
    )
    # NOTE: At H = 6h the East-West baseline is foreshortened to zero in u.
    assert xyz2uvw(np.array([0.0, lam, 0.0]), np.pi / 2, 0.0, 1.0)[0] == pytest.approx(0, abs=1e-12)
    many = xyz2uvw(np.eye(3) * lam, 0.4, 0.2, 1.0)
    for row in range(3):
        assert many[row] == pytest.approx(xyz2uvw(np.eye(3)[row] * lam, 0.4, 0.2, 1.0))


def test_grid_is_odd_and_centred(beam):
    data = beam.compute()
    assert beam.npix % 2 == 1
    center = (beam.npix - 1) // 2
    assert np.unravel_index(np.argmax(data), data.shape) == (center, center)
    assert data[center, center] == pytest.approx(1.0)
    col, row = beam.wcs.world_to_pixel(beam.coords)
    assert (float(row), float(col)) == pytest.approx((center, center))


def test_fovsize_depends_on_dec():
    north = GMRTBeam(f0=650.0, rastr="12h", decstr="-19d59m", obstime=0.0, gac=["C00", "C01"])
    south = GMRTBeam(f0=650.0, rastr="12h", decstr="-20d01m", obstime=0.0, gac=["C00", "C01"])
    assert north.fovsize / north.size == pytest.approx(10)
    assert south.fovsize / south.size == pytest.approx(30)


def _naive_pc(beam, L, M):
    """The original double loop over baselines (PC mode)."""
    uvw = beam.uvw
    out = np.zeros(L.shape)
    for idx in np.ndindex(L.shape):
        l, m = L[idx] / ARCSEC, M[idx] / ARCSEC
        n = np.sqrt(1 - l * l - m * m)
        for i in range(len(uvw)):
            for j in range(i + 1, len(uvw)):
                du, dv, dw = uvw[i] - uvw[j]
                out[idx] += np.cos(2 * np.pi * (du * l + dv * m + dw * (n - 1)))
    return out


def test_vectorised_kernel_matches_double_loop(beam):
    L, M = beam.lmgrid
    L, M = L[::10, ::10], M[::10, ::10]
    naive = _naive_pc(beam, L, M)
    assert beam.response(L, M) == pytest.approx(naive / naive.max(), abs=1e-9)


def test_pixels_map_to_wcs(beam):
    data = beam.compute()
    rng = np.random.default_rng(1)
    rows, cols = rng.integers(0, beam.npix, 20), rng.integers(0, beam.npix, 20)
    L, M = beam.pix2lm(rows, cols)
    world = beam.wcs.pixel_to_world(cols, rows)
    sky = lm2sky(beam.coords, L, M)
    assert np.all(world.separation(sky).arcsec < 1e-6)
    assert data[rows, cols] == pytest.approx(beam.response(L, M))
    # NOTE: Columns increase westward, i.e. towards smaller RA.
    center = (beam.npix - 1) // 2
    west = beam.wcs.pixel_to_world(center + 10, center)
    assert west.ra.deg < beam.ra.deg
    assert beam.pix2lm(center, center + 10)[0] < 0


def test_lm_sky_roundtrip(beam):
    L = np.array([0.0, 100.0, -500.0, 3000.0])
    M = np.array([0.0, -200.0, 400.0, -2500.0])
    sky = lm2sky(beam.coords, L, M)
    l2, m2 = sky2lm(beam.coords, sky)
    assert l2 == pytest.approx(L, abs=1e-6) and m2 == pytest.approx(M, abs=1e-6)
    # NOTE: +l is East, i.e. larger RA; +m is North.
    assert sky[1].ra.deg > beam.ra.deg and sky[1].dec.deg < beam.dec.deg


def test_psf_orientation_on_the_sky(monkeypatch):
    """An array elongated NE–SW gives a PSF elongated NW–SE."""
    from gmrtbeam.fit import BeamFitter

    dec = np.deg2rad(60.0)
    d = 3000.0
    # NOTE: At H = 0 and Z = 0: u = Y and v = −sin(δ) X. These (u, v) lie along NE–SW, with
    # a short NW–SE baseline to close the array.
    uv = [(0, 0), (1, 1), (2, 2), (-1, -1), (-2, -2), (-0.3, 0.3)]
    for i, (uu, vv) in enumerate(uv):
        monkeypatch.setitem(core.GMRTANTS, f"T{i}", (-vv * d / np.sin(dec), uu * d, 0.0))
    beam = GMRTBeam(
        f0=650.0,
        rastr="12h",
        decstr="60d",
        obstime=0.0,
        gac=[f"T{i}" for i in range(len(uv))],
        fovscale=20,
    )
    beam.__dict__["ha"], beam.__dict__["hadec_dec"] = 0.0, dec
    beam.__dict__["hadecs"] = (np.array([0.0]), np.array([dec]))
    beam.compute()
    ellipse = BeamFitter(beam, model="elliptical", fallback=False, maxratio=1e3).fit()
    assert np.rad2deg(ellipse.theta) == pytest.approx(135.0, abs=2.0)
    assert ellipse.pa_deg == pytest.approx(135.0, abs=2.0)
    # NOTE: Follow the long axis on the image, through the WCS, to the sky.
    row, col = beam.lm2pix(*np.array([-1.0, 1.0]) * ellipse.a / 4 / np.sqrt(2))
    end = beam.wcs.pixel_to_world(col, row)
    assert end.ra.deg < beam.ra.deg and end.dec.deg > beam.dec.deg


def test_modes_are_related(beam):
    L, M = beam.lmgrid
    L, M = L[::7, ::7], M[::7, ::7]
    pc = beam._power(L / ARCSEC, M / ARCSEC)
    beam.mode = BeamMode.PA
    pa = beam._power(L / ARCSEC, M / ARCSEC)
    peak = beam._power(np.zeros(1), np.zeros(1))[0]
    beam.mode = BeamMode.IA
    ia = beam._power(L / ARCSEC, M / ARCSEC)
    N = len(beam.gac)
    assert pa == pytest.approx(N + 2 * pc)
    assert peak == pytest.approx(N**2) and pa.max() < peak
    # NOTE: IA is the primary beam, nearly flat over the synthesised beam's field.
    assert ia == pytest.approx(N * primarybeam(np.hypot(L, M).ravel() / 60, beam.f0))
    data = beam.compute()
    assert data.max() == pytest.approx(1.0) and data.min() > 0.99


def test_unknown_mode_raises(beam):
    beam.__dict__["mode"] = "bogus"
    with pytest.raises(NotImplementedError):
        beam.compute()


def test_weights(beam):
    weights = {a: 1.0 for a in beam.gac}
    weighted = GMRTBeam(**{**_inputs(beam), "weights": weights}).compute()
    assert weighted == pytest.approx(beam.compute())
    # NOTE: A zero weight flags an antenna.
    flagged = GMRTBeam(**{**_inputs(beam), "weights": {"W01": 0.0}}).compute()
    dropped = GMRTBeam(**{**_inputs(beam), "gac": beam.gac[:-1]})
    assert flagged == pytest.approx(dropped.response(*beam.lmgrid))
    with pytest.raises(ValueError):
        GMRTBeam(**{**_inputs(beam), "weights": {"E06": 1.0}})


def _inputs(beam):
    return {
        "f0": beam.f0,
        "rastr": beam.rastr,
        "decstr": beam.decstr,
        "datestr": beam.datestr,
        "timestr": beam.timestr,
        "gac": list(beam.gac),
    }


def test_averaging_smears_the_beam(beam):
    snap = beam.compute()
    smeared = GMRTBeam(**{**_inputs(beam), "bandwidth": 200.0, "nchan": 8}).compute()
    timed = GMRTBeam(**{**_inputs(beam), "duration": 3600.0, "ntime": 8}).compute()
    center = (beam.npix - 1) // 2
    for other in (smeared, timed):
        assert other[center, center] == pytest.approx(1.0)
        assert not np.allclose(other, snap)
        # NOTE: Averaging washes out distant sidelobes.
        assert np.abs(other).mean() < np.abs(snap).mean()


def test_primary_beam():
    for f0 in (200.0, 400.0, 650.0, 1200.0):
        hwhm = pbradius(f0)
        assert primarybeam(hwhm, f0) == pytest.approx(0.5)
        assert primarybeam(0.0, f0) == pytest.approx(1.0)
    # NOTE: About 43' FWHM at 650 MHz, roughly λ/D.
    assert 2 * pbradius(650.0) == pytest.approx(43.4, abs=1.0)
    assert np.all(np.diff(primarybeam(np.linspace(0, 200, 50), 650.0)) <= 1e-12)
    assert firstnull(650.0) == pytest.approx(np.rad2deg(1.22 * core.CLIGHT / 650e6 / 45))


def test_band_lookup():
    assert band(650.0) == 4 and band(300.0) == 3
    with pytest.warns(UserWarning):
        assert band(520.0) in (3, 4)
    with pytest.warns(UserWarning):
        assert band(900.0) == 4
    with pytest.raises(ValueError, match="MHz"):
        band(50.0)


def test_pbcorr_tapers(beam):
    tapered = GMRTBeam(**{**_inputs(beam), "pbcorr": True, "fovscale": 200, "oversample": 2})
    plain = GMRTBeam(**{**_inputs(beam), "fovscale": 200, "oversample": 2})
    L, M = np.array([0.0, 1300.0]), np.array([0.0, 0.0])
    ratio = tapered.response(L, M) / plain.response(L, M)
    assert ratio[0] == pytest.approx(1.0)
    assert ratio[1] == pytest.approx(primarybeam(1300.0 / 60, beam.f0), rel=1e-6)


def test_apparent_frame(beam):
    app = GMRTBeam(**{**_inputs(beam), "frame": "apparent"})
    assert app.wcs.wcs.radesys == "GAPPT"
    # NOTE: The same numbers in the apparent frame are ~0.3° from the ICRS position, which
    # moves the hour angle by about that much.
    assert np.rad2deg(abs(app.ha - beam.ha)) == pytest.approx(0.33, abs=0.1)
    icrs = SkyCoord(app.coords.transform_to("icrs"))
    assert icrs.separation(beam.coords).deg == pytest.approx(0.3, abs=0.15)


def test_from_tgc():
    beam = GMRTBeam.from_tgc(
        antmask=17334271,
        ra=4.916352,
        dec=-0.168204,
        f0=400.0,
        unixtime=1732980548,
        scanlen=600,
    )
    assert len(beam.gac) == 17 and beam.frame == "apparent"
    assert beam.time.unix == pytest.approx(1732980548 + 300)
    assert beam.rarad == pytest.approx(4.916352)


def test_dict_roundtrip(beam):
    beam.weights = {"C00": 0.5 + 0.5j}
    other = GMRTBeam.from_dict(beam.to_dict())
    assert other.to_dict() == beam.to_dict()
    assert other.compute() == pytest.approx(beam.compute())


def test_fits_output(tmp_path, beam):
    from astropy.io import fits

    beam.to_fits(tmp_path / "beam.fits")
    with fits.open(tmp_path / "beam.fits") as hdul:
        assert hdul[0].data.shape == (beam.npix, beam.npix)
        assert hdul[0].header["CDELT1"] < 0
        assert hdul[0].header["CRPIX1"] == (beam.npix + 1) / 2
        assert "PC1_1 " not in hdul[0].header


def test_uvcoverage_and_plots(beam, tmp_path):
    u, v = beam.uvcoverage
    n = len(beam.gac)
    assert len(u) == n * (n - 1)
    assert np.hypot(u, v).max() == pytest.approx(1 / np.deg2rad(beam.size))
    beam.plotuv(show=False, save=str(tmp_path / "uv.png"))
    assert beam.data is None
    beam.plot(show=False, save=str(tmp_path / "beam.png"))
    beam.plotsky(show=False, save=str(tmp_path / "sky.png"))


def test_make_wcs_is_centred(beam):
    wcs = make_wcs(beam.coords, 0.01, 101)
    assert wcs.wcs.crpix.tolist() == [51.0, 51.0]
    col, row = wcs.world_to_pixel(beam.coords)
    assert (float(col), float(row)) == pytest.approx((50.0, 50.0))
