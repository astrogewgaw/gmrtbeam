"""Tests for the beam fitters."""

import numpy as np
import pytest

from gmrtbeam.fit import BeamEllipse, BeamFitError, BeamFitter, fitconic, gaussian, uvellipse

ANGLES = [0, 30, 60, 90, 120, 150]


def _inject(beam, theta_deg, sx=1.5, sy=0.6, x0=0.3, y0=-0.2):
    """Replace the beam's data with a rotated Gaussian; return the expected ellipse."""
    s = beam.size * 3600
    L, M = beam.lmgrid
    t = np.deg2rad(theta_deg)
    beam.data = gaussian((L, M), 1.0, sx * s, sy * s, t, x0 * s, y0 * s)
    k = 2 * np.sqrt(-2 * np.log(0.5))
    return BeamEllipse(a=k * sx * s, b=k * sy * s, theta=t, x0=x0 * s, y0=y0 * s)


def _dangle(a, b):
    """Difference between two axis angles (radians, modulo π), in degrees."""
    return abs(np.rad2deg((a - b + np.pi / 2) % np.pi - np.pi / 2))


@pytest.mark.parametrize("model", ["gaussian", "elliptical", "moments"])
@pytest.mark.parametrize("theta", ANGLES)
def test_roundtrip_on_synthetic_gaussians(fullbeam, model, theta):
    expected = _inject(fullbeam, theta)
    got = BeamFitter(fullbeam, model=model, fallback=False, maxratio=100).fit()
    tol = 0.02 if model != "moments" else 0.03
    assert got.a == pytest.approx(expected.a, rel=tol)
    assert got.b == pytest.approx(expected.b, rel=tol)
    assert _dangle(got.theta, expected.theta) < 1.0
    cell = fullbeam.cellsize * 3600
    assert got.x0 == pytest.approx(expected.x0, abs=0.2 * cell)
    assert got.y0 == pytest.approx(expected.y0, abs=0.2 * cell)


@pytest.mark.parametrize("level", [0.4, 0.5, 0.6])
def test_gaussian_levels(fullbeam, level):
    expected = _inject(fullbeam, 30)
    got = BeamFitter(fullbeam, model="gaussian", fallback=False, maxratio=100).fit(isophot=level)
    k = np.sqrt(np.log(level) / np.log(0.5))
    assert got.a == pytest.approx(expected.a * k, rel=0.01)
    assert got.level == level


def test_fixcenter_holds_the_centre(fullbeam):
    _inject(fullbeam, 30, x0=0.0, y0=0.0)
    fitter = BeamFitter(fullbeam, model="gaussian", fallback=False)
    got = fitter.fit(fixcenter=True)
    assert (got.x0, got.y0) == (0.0, 0.0)
    assert not fitter.result.params["x0"].vary
    fitter.fit(fixcenter=False)
    assert fitter.result.params["x0"].vary


@pytest.mark.parametrize("model", ["gaussian", "elliptical", "moments"])
def test_fitted_ellipse_follows_the_psf(fullbeam, model):
    """The fitted ellipse should trace the PSF's own isophote (orientation round trip)."""
    fullbeam.compute()
    ellipse = BeamFitter(fullbeam, model=model, fallback=False).fit(isophot=0.5)
    x, y = ellipse.outline(90)
    response = fullbeam.response(x, y)
    tol = 0.02 if model != "gaussian" else 0.1
    assert response.mean() == pytest.approx(0.5, abs=tol)
    # NOTE: Rotating the ellipse by 90° must make it a much worse match.
    rotated = BeamEllipse(a=ellipse.a, b=ellipse.b, theta=ellipse.theta + np.pi / 2)
    assert np.abs(fullbeam.response(*rotated.outline(90)) - 0.5).mean() > 0.1


def test_fitted_ellipse_follows_the_psf_on_the_sky(fullbeam):
    """Draw the fitted ellipse via the sky and the WCS, and read the beam image there."""
    from scipy.ndimage import map_coordinates

    from gmrtbeam.core import lm2sky

    data = fullbeam.compute()
    ellipse = BeamFitter(fullbeam, model="elliptical", fallback=False).fit()
    sky = lm2sky(fullbeam.coords, *ellipse.outline(90))
    col, row = fullbeam.wcs.world_to_pixel(sky)
    values = map_coordinates(data, [row, col], order=3)
    assert values.mean() == pytest.approx(0.5, abs=0.02)


def test_zoom_agrees(fullbeam):
    fullbeam.compute()
    coarse = BeamFitter(fullbeam, model="elliptical").fit()
    fine = BeamFitter(fullbeam, model="elliptical").fit(zoom=True)
    assert fine.a == pytest.approx(coarse.a, rel=0.03)
    assert fine.b == pytest.approx(coarse.b, rel=0.03)


def test_field_is_widened_when_the_lobe_runs_off(beam):
    beam.oversample, beam.fovscale = 8, 1.0
    beam.compute()
    fitter = BeamFitter(beam, model="elliptical", fallback=False)
    ellipse = fitter.fit()
    assert fitter.quality["fovscale"] > 1.0
    assert beam.response(*ellipse.outline(60)).mean() == pytest.approx(0.5, abs=0.06)


def test_fallback_to_uv(beam):
    beam.data = np.zeros((beam.npix, beam.npix))
    beam.data[0, 0] = 1.0
    with pytest.raises(BeamFitError):
        BeamFitter(beam, model="elliptical", fallback=False).fit()
    fitter = BeamFitter(beam, model="elliptical")
    with pytest.warns(UserWarning, match="u, v"):
        ellipse = fitter.fit()
    assert fitter.used == "uv"
    assert ellipse == uvellipse(beam)


def test_implausible_fits_are_rejected(fullbeam):
    _inject(fullbeam, 30, sx=4.0, sy=0.5)
    with pytest.raises(BeamFitError, match="Implausible"):
        BeamFitter(fullbeam, model="elliptical", fallback=False, maxratio=1.0).fit()


def test_uv_estimate_matches_size(beam):
    ellipse = uvellipse(beam)
    assert ellipse.b == pytest.approx(beam.size * 3600)
    assert ellipse.a >= ellipse.b


def test_fit_levels(beam):
    beam.compute()
    fits = BeamFitter(beam, model="elliptical", fallback=False, maxratio=10).fit_levels()
    assert list(fits) == [0.4, 0.5, 0.6]
    assert fits[0.4].a > fits[0.5].a > fits[0.6].a


def test_bad_level():
    with pytest.raises(ValueError):
        BeamFitter(None, model="uv").fit(isophot=1.5)  # type: ignore[arg-type]


def test_ellipse_conventions():
    e = BeamEllipse(a=2.0, b=4.0, theta=0.0)
    assert (e.a, e.b) == (4.0, 2.0)
    assert np.rad2deg(e.theta) == pytest.approx(90.0)
    # NOTE: Major axis along North: PA 0. Along East: PA 90.
    assert e.pa_deg == pytest.approx(0.0)
    assert BeamEllipse(a=4.0, b=2.0, theta=0.0).pa_deg == pytest.approx(90.0)
    assert BeamEllipse(a=4.0, b=2.0, theta=-np.pi / 4).theta == pytest.approx(3 * np.pi / 4)
    x, y = BeamEllipse(a=4.0, b=2.0, theta=np.pi / 6).outline(4)
    assert np.hypot(x[0], y[0]) == pytest.approx(2.0)
    assert np.arctan2(y[0], x[0]) == pytest.approx(np.pi / 6)
    assert e.contains(0.0, 1.9) and not e.contains(1.9, 0.0)
    with pytest.raises(ValueError):
        BeamEllipse(a=1.0, b=-1.0)
    assert BeamEllipse.from_dict(e.to_dict()) == e


@pytest.mark.parametrize("theta", ANGLES)
def test_fitconic(theta):
    p = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    t = np.deg2rad(theta)
    x0, y0 = 1.0, -2.0
    x = x0 + 3 * np.cos(p) * np.cos(t) - 1 * np.sin(p) * np.sin(t)
    y = y0 + 3 * np.cos(p) * np.sin(t) + 1 * np.sin(p) * np.cos(t)
    cx, cy, a, b, th = fitconic(x, y)
    assert (cx, cy, a, b) == pytest.approx((x0, y0, 6.0, 2.0))
    assert _dangle(th, t) < 1e-6
    with pytest.raises(BeamFitError):
        fitconic(x[:4], y[:4])


def test_lookup_table(fullbeam):
    fullbeam.compute()
    fitter = BeamFitter(fullbeam, model="elliptical")
    table = fitter.lookup(levels=[0.5, 0.6, 0.7])
    assert list(table["level"]) == [0.5, 0.6, 0.7]
    assert np.all(np.diff(table["a"]) < 0)
    assert fitter.contour is None and fitter.fallback
    assert len(BeamFitter(fullbeam, model="moments").lookup()) > 20
