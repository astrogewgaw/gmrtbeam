"""
Fit ellipses to GMRT beams.

Every fitter works in (l, m) offsets (arcsec, l East, m North), obtained from pixels only
through `GMRTBeam.pix2lm`, and returns a `BeamEllipse`.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal, cast

import numpy as np
import ultraplot as uplt
from astropy.table import Table
from lmfit import Model
from matplotlib.axes import Axes
from skimage.measure import find_contours, label, points_in_poly
from ultraplot.axes import Axes as uAxes

from gmrtbeam.core import ARCSEC, GMRTBeam

FitModel = Literal["gaussian", "elliptical", "moments", "uv"]


class BeamFitError(RuntimeError):
    """Raised when a beam cannot be fitted."""


def gaussian(
    xy: tuple[np.ndarray, np.ndarray],
    A: float,
    Wx: float,
    Wy: float,
    theta: float,
    x0: float = 0.0,
    y0: float = 0.0,
) -> np.ndarray:
    """
    A rotated 2D Gaussian, evaluated at the points ``xy = (x, y)``.

    `Wx` and `Wy` are the standard deviations along the Gaussian's own axes, and `theta`
    (radians) is the angle of the `Wx` axis, counter-clockwise from +x towards +y.
    """
    x, y = xy
    dx, dy = x - x0, y - y0
    xr = dx * np.cos(theta) + dy * np.sin(theta)
    yr = -dx * np.sin(theta) + dy * np.cos(theta)
    return A * np.exp(-0.5 * ((xr / Wx) ** 2 + (yr / Wy) ** 2))


def fitconic(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float]:
    """
    Fit an ellipse to points (x, y) by direct least squares (Halíř & Flusser 1998).

    Returns ``(x0, y0, a, b, theta)``: the centre, the **full** axes ``a ≥ b``, and the angle
    (radians) of the major axis, counter-clockwise from +x towards +y.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < 5:
        raise BeamFitError("At least five points are needed to fit an ellipse.")
    # NOTE: Shift and scale for numerical stability; undone at the end.
    xm, ym = x.mean(), y.mean()
    scale = max(float(np.std(x)), float(np.std(y)), 1e-12)
    xs, ys = (x - xm) / scale, (y - ym) / scale
    D1 = np.column_stack([xs * xs, xs * ys, ys * ys])
    D2 = np.column_stack([xs, ys, np.ones_like(xs)])
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    try:
        T = -np.linalg.solve(S3, S2.T)
    except np.linalg.LinAlgError as err:
        raise BeamFitError("Degenerate points; cannot fit an ellipse.") from err
    M = S1 + S2 @ T
    M = np.vstack([M[2] / 2, -M[1], M[0] / 2])
    _, vecs = np.linalg.eig(M)
    vecs = np.real(vecs)
    cond = 4 * vecs[0] * vecs[2] - vecs[1] ** 2
    if not np.any(cond > 0):
        raise BeamFitError("The points do not describe an ellipse.")
    a1 = vecs[:, np.argmax(cond)]
    A, B, C, D, E, F = np.concatenate([a1, T @ a1])
    Q = np.asarray([[A, B / 2], [B / 2, C]])
    try:
        cx, cy = np.linalg.solve(2 * Q, [-D, -E])
    except np.linalg.LinAlgError as err:
        raise BeamFitError("The fitted conic has no centre.") from err
    Fc = F + 0.5 * (D * cx + E * cy)
    lams, evecs = np.linalg.eigh(Q)
    semi2 = -Fc / lams
    if np.any(semi2 <= 0):
        raise BeamFitError("The fitted conic is not an ellipse.")
    semi = np.sqrt(semi2) * scale
    imaj = int(np.argmax(semi))
    theta = float(np.arctan2(evecs[1, imaj], evecs[0, imaj]))
    return (
        float(cx * scale + xm),
        float(cy * scale + ym),
        float(2 * semi.max()),
        float(2 * semi.min()),
        theta % np.pi,
    )


@dataclass
class BeamEllipse:
    """
    An elliptical beam (or beam isophote) on the sky.

    Attributes
    ----------
    a, b:
        **Full** major and minor axes, in arcsec, with ``a ≥ b``.
    theta:
        Angle of the major axis, in radians, counter-clockwise from +l (East) towards +m
        (North), normalised to [0, π). See `pa_deg` for the astronomical position angle.
    x0, y0:
        Centre, as (l, m) offsets in arcsec.
    level:
        The power level (isophote) the ellipse describes, if known.
    """

    a: float
    b: float
    theta: float = 0.0
    x0: float = 0.0
    y0: float = 0.0
    level: float | None = None

    def __post_init__(self) -> None:
        if not (np.isfinite(self.a) and np.isfinite(self.b)) or self.a <= 0 or self.b <= 0:
            raise ValueError(f"Invalid ellipse axes ({self.a}, {self.b}).")
        a, b, theta = float(self.a), float(self.b), float(self.theta)
        if b > a:
            a, b, theta = b, a, theta + np.pi / 2
        self.a, self.b, self.theta = a, b, float(theta % np.pi)
        self.x0, self.y0 = float(self.x0), float(self.y0)

    @property
    def pa_deg(self) -> float:
        """Astronomical position angle of the major axis (North through East), in degrees."""
        return float((90.0 - np.rad2deg(self.theta)) % 180.0)

    @property
    def e(self) -> float:
        """Eccentricity."""
        return float(np.sqrt(1.0 - (self.b / self.a) ** 2))

    @property
    def area(self) -> float:
        """Area, in square arcsec."""
        return float(np.pi * self.a * self.b / 4.0)

    def outline(self, npts: int = 360) -> tuple[np.ndarray, np.ndarray]:
        """Return `npts` points (l, m) in arcsec along the ellipse."""
        p = np.linspace(0, 2 * np.pi, npts)
        ct, st = np.cos(self.theta), np.sin(self.theta)
        x = self.x0 + 0.5 * self.a * np.cos(p) * ct - 0.5 * self.b * np.sin(p) * st
        y = self.y0 + 0.5 * self.a * np.cos(p) * st + 0.5 * self.b * np.sin(p) * ct
        return x, y

    @cached_property
    def x(self) -> np.ndarray:
        """l coordinates (arcsec) of 360 points along the ellipse."""
        return self.outline()[0]

    @cached_property
    def y(self) -> np.ndarray:
        """m coordinates (arcsec) of 360 points along the ellipse."""
        return self.outline()[1]

    def contains(self, l: np.ndarray | float, m: np.ndarray | float) -> np.ndarray:
        """Whether the points (l, m) (arcsec) lie inside the ellipse."""
        dx, dy = np.asarray(l) - self.x0, np.asarray(m) - self.y0
        ct, st = np.cos(self.theta), np.sin(self.theta)
        xr, yr = dx * ct + dy * st, -dx * st + dy * ct
        return (xr / (0.5 * self.a)) ** 2 + (yr / (0.5 * self.b)) ** 2 <= 1.0

    def scaled(self, k: float) -> BeamEllipse:
        """Return a copy with both axes scaled by `k`."""
        return dataclasses.replace(self, a=self.a * k, b=self.b * k)

    def to_dict(self) -> dict[str, Any]:
        """Return the ellipse as a JSON-serialisable dictionary."""
        return {
            "a": self.a,
            "b": self.b,
            "theta": self.theta,
            "x0": self.x0,
            "y0": self.y0,
            "level": self.level,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BeamEllipse:
        """Create an ellipse from a dictionary written by `to_dict`."""
        return cls(**d)


def uvellipse(beam: GMRTBeam, isophot: float = 0.5) -> BeamEllipse:
    """
    Estimate the beam from the extent of the (u, v) coverage.

    The beam is narrowest along the longest baseline, with a full width of 1/B_max, and
    widest perpendicular to it. This estimate always exists, although it is not necessarily
    the best one (`refs/at/fit_beam.py::beam_uvestimate`). It roughly matches the 0.5 level.
    """
    maxbsl, minbsl, maxphz = beam.uvparams
    return BeamEllipse(
        a=ARCSEC / minbsl,
        b=ARCSEC / maxbsl,
        theta=maxphz + np.pi / 2,
        level=isophot,
    )


@dataclass
class BeamFitter:
    """
    Fit an ellipse to a `GMRTBeam` at a chosen power level.

    Parameters
    ----------
    beam:
        The beam to fit. It is computed first if needed.
    contour:
        The fitted ellipse, filled by `fit`.
    model:
        ``"gaussian"`` (a 2D Gaussian fit near the peak, converted to the isophote),
        ``"elliptical"`` (an ellipse fitted to the isophote contour around the peak),
        ``"moments"`` (second moments of the main lobe above the isophote), or ``"uv"``
        (the estimate from the (u, v) coverage; see `uvellipse`).
    fallback:
        If an image-plane fit fails, or its major axis exceeds `maxratio` times that of the
        (u, v) estimate, use the (u, v) estimate instead (with a warning). Otherwise raise
        `BeamFitError`.
    maxratio:
        See `fallback`.
    """

    beam: GMRTBeam
    contour: BeamEllipse | None = None
    model: FitModel = "gaussian"
    fallback: bool = True
    maxratio: float = 2.5
    result: Any = None
    quality: dict[str, Any] = field(default_factory=dict)
    used: FitModel | None = None

    def fit(
        self,
        box: float = 0.5,
        fixcenter: bool = False,
        isophot: float = 0.5,
        zoom: bool = False,
    ) -> BeamEllipse:
        """
        Fit the beam at power level `isophot`, store the result in `contour` and return it.

        Parameters
        ----------
        box:
            Half-size of the Gaussian fitting box, in units of the beam's `size`. It is
            enlarged if needed to cover the main lobe above `isophot`.
        fixcenter:
            Hold the Gaussian's centre fixed at the peak pixel.
        isophot:
            The power level, between 0 and 1.
        zoom:
            Recompute the beam on a finer grid around the main lobe before fitting. Useful
            for compact or strongly elongated beams.
        """
        if not 0.0 < isophot < 1.0:
            raise ValueError(f"isophot must be between 0 and 1, not {isophot}.")
        beam = self.beam
        if beam.data is None:
            beam.compute()
        self.quality, self.result = {}, None

        try:
            if self.model == "uv":
                contour, used = uvellipse(beam, isophot), "uv"
            else:
                beam = self._widened(beam, isophot)
                if zoom:
                    beam = self._zoomed(beam, isophot)
                contour = self._fit(beam, self.model, box, fixcenter, isophot)
                used = self.model
                uv = uvellipse(self.beam, isophot)
                if contour.a > self.maxratio * uv.a:
                    raise BeamFitError(
                        f"Implausible {self.model} fit: major axis {contour.a:.2f}″ exceeds "
                        f"{self.maxratio} × the (u, v) estimate ({uv.a:.2f}″)."
                    )
        except BeamFitError as err:
            if not self.fallback:
                raise
            warnings.warn(f"{err} Using the (u, v) estimate instead.", stacklevel=2)
            contour, used = uvellipse(self.beam, isophot), "uv"

        self.contour, self.used = contour, cast(FitModel, used)
        return contour

    def fit_levels(
        self,
        levels: tuple[float, ...] | list[float] = (0.4, 0.5, 0.6),
        **kwargs,
    ) -> dict[float, BeamEllipse]:
        """Fit the beam at several power levels. Leaves `contour` at the last level."""
        return {level: self.fit(isophot=level, **kwargs) for level in levels}

    def lookup(
        self,
        levels: np.ndarray | list[float] | None = None,
        **kwargs,
    ) -> Table:
        """
        Fit the beam at many levels and tabulate the ellipses: an overlap → (a, b, θ) lookup
        table, like the one MOSAIC builds from 33 contour levels. Levels at which the fit
        fails are left out. Leaves `contour` as it was.
        """
        levels = np.linspace(0.1, 0.9, 33) if levels is None else np.asarray(levels)
        contour, fallback = self.contour, self.fallback
        rows = []
        self.fallback = False
        try:
            for level in levels:
                try:
                    e = self.fit(isophot=float(level), **kwargs)
                except BeamFitError:
                    continue
                rows.append((float(level), e.a, e.b, e.theta, e.pa_deg))
        finally:
            self.contour, self.fallback = contour, fallback
        return Table(rows=rows, names=("level", "a", "b", "theta", "pa"))

    def _widened(self, beam: GMRTBeam, isophot: float, maxtries: int = 4) -> GMRTBeam:
        """
        Return `beam`, or a recomputed copy with a larger field if the main lobe at `isophot`
        runs off the edge of the image. The field is doubled up to `maxtries` times, with
        fewer pixels per beam if needed to keep the grid below ~481 pixels. Data set by hand
        is never recomputed.
        """
        if not beam.computed:
            return beam
        for _ in range(maxtries):
            try:
                _mainlobe(cast(np.ndarray, beam.data), isophot)
                return beam
            except BeamFitError as err:
                if "edge" not in str(err):
                    return beam
            fovscale = 2.0 * beam.fovsize / beam.size
            oversample = max(4, min(beam.oversample, int(481 // fovscale)))
            beam = dataclasses.replace(beam, data=None, fovscale=fovscale, oversample=oversample)
            beam.compute()
            self.quality["fovscale"] = fovscale
        return beam

    def _zoomed(self, beam: GMRTBeam, isophot: float) -> GMRTBeam:
        """Recompute the beam on a finer grid that just covers the main lobe."""
        coarse = self._fit(beam, "moments", 0.5, False, isophot)
        size = beam.size * 3600
        fovscale = max(3.0 * coarse.a / size, 1.0)
        oversample = int(np.clip(np.ceil(40 * size / coarse.b), 8, 64))
        while fovscale * oversample > 401 and oversample > 8:
            oversample -= 1
        zoomed = dataclasses.replace(
            beam,
            data=None,
            fovscale=fovscale,
            oversample=oversample,
        )
        zoomed.compute()
        return zoomed

    def _fit(
        self,
        beam: GMRTBeam,
        model: FitModel,
        box: float,
        fixcenter: bool,
        isophot: float,
    ) -> BeamEllipse:
        """Dispatch to the image-plane fitters."""
        data = cast(np.ndarray, beam.data)
        match model:
            case "moments":
                return _moments(beam, data, isophot)
            case "elliptical":
                return _isophote(beam, data, isophot)
            case "gaussian":
                contour, result, quality = _gaussian(beam, data, isophot, box, fixcenter)
                self.result = result
                self.quality.update(quality)
                return contour
        raise ValueError(f"Unknown model {model!r}.")

    def plot(
        self,
        show: bool = True,
        plotbeam: bool = True,
        save: str | None = None,
        ax: uAxes | Axes | None = None,
        color: str = "red",
        **kwargs,
    ) -> None:
        """Plot the fitted ellipse (in `color`), over the beam if `plotbeam` is set."""

        def plotter(ax):
            if self.contour is None:
                self.fit()
            contour = cast(BeamEllipse, self.contour)
            if plotbeam:
                self.beam.plot(ax=ax, show=False)
            ax.plot(contour.x, contour.y, lw=2, color=color, label=self.model.capitalize())

        if ax is None:
            fig = uplt.figure(width=3.5, height=3.5)
            ax = cast(uAxes, fig.subplot())
            plotter(ax)
            ax.legend(loc="upper right", ncol=1)
            if save is not None:
                fig.savefig(save, dpi=kwargs.get("dpi", 150))
            if show:
                uplt.show()
        else:
            plotter(ax)


def _peak(data: np.ndarray) -> tuple[int, int]:
    """(row, col) of the brightest pixel."""
    row, col = np.unravel_index(np.argmax(data), data.shape)
    return int(row), int(col)


def _mainlobe(data: np.ndarray, isophot: float) -> np.ndarray:
    """Boolean mask of the connected region above `isophot` that contains the peak."""
    row, col = _peak(data)
    labels = label(data >= isophot, connectivity=1)
    lobe = cast(np.ndarray, labels) == cast(np.ndarray, labels)[row, col]
    if lobe[0, :].any() or lobe[-1, :].any() or lobe[:, 0].any() or lobe[:, -1].any():
        raise BeamFitError(f"The main lobe at level {isophot} touches the edge of the image.")
    return lobe


def _moments(beam: GMRTBeam, data: np.ndarray, isophot: float) -> BeamEllipse:
    """
    Ellipse with the same second moments as the main lobe above `isophot`.

    For a uniformly filled ellipse the variance along an axis is (semi-axis)²/4, so the full
    axes are 4√λ for the eigenvalues λ of the covariance matrix.
    """
    lobe = _mainlobe(data, isophot)
    if lobe.sum() < 5:
        raise BeamFitError(f"The main lobe at level {isophot} spans fewer than 5 pixels.")
    rows, cols = np.nonzero(lobe)
    L, M = beam.pix2lm(rows, cols)
    cov = np.cov(np.vstack([L, M]))
    lams, vecs = np.linalg.eigh(cov)
    # NOTE: Add the variance of a single pixel (cell²/12) so tiny lobes are not underestimated.
    lams = lams + (beam.cellsize * 3600) ** 2 / 12
    theta = float(np.arctan2(vecs[1, 1], vecs[0, 1]))
    return BeamEllipse(
        a=4 * np.sqrt(lams[1]),
        b=4 * np.sqrt(lams[0]),
        theta=theta,
        x0=float(np.mean(L)),
        y0=float(np.mean(M)),
        level=isophot,
    )


def _isophote(beam: GMRTBeam, data: np.ndarray, isophot: float) -> BeamEllipse:
    """
    Ellipse fitted to the contour at `isophot` that encloses the peak.

    If several closed contours enclose the peak, the innermost is used.
    """
    row, col = _peak(data)
    best, bestarea = None, np.inf
    for contour in find_contours(data, isophot):
        if len(contour) < 5 or not np.allclose(contour[0], contour[-1]):
            continue
        if not points_in_poly([[row, col]], contour)[0]:
            continue
        r, c = contour[:, 0], contour[:, 1]
        area = 0.5 * abs(np.dot(r, np.roll(c, 1)) - np.dot(c, np.roll(r, 1)))
        if area < bestarea:
            best, bestarea = contour, area
    if best is None:
        raise BeamFitError(f"No closed contour at level {isophot} encloses the peak.")
    L, M = beam.pix2lm(best[:, 0], best[:, 1])
    x0, y0, a, b, theta = fitconic(L, M)
    return BeamEllipse(a=a, b=b, theta=theta, x0=x0, y0=y0, level=isophot)


def _gaussian(
    beam: GMRTBeam,
    data: np.ndarray,
    isophot: float,
    box: float,
    fixcenter: bool,
) -> tuple[BeamEllipse, Any, dict[str, Any]]:
    """
    Fit a rotated 2D Gaussian near the peak, and convert it to the ellipse at `isophot`.

    The fit starts from the moments of the main lobe, and uses a box that covers at least
    the main lobe above `isophot`.
    """
    row, col = _peak(data)
    npix = data.shape[0]
    try:
        guess = _moments(beam, data, isophot)
    except BeamFitError:
        guess = BeamEllipse(a=beam.size * 3600, b=beam.size * 3600, level=isophot)
    # NOTE: Fit only the main lobe above the isophote, so that the Gaussian matches the
    # beam's shape near that level and sidelobes do not drag it wider.
    try:
        core = _mainlobe(data, isophot)
    except BeamFitError:
        core = np.ones_like(data, dtype=bool)
    side = int(np.ceil(box * beam.oversample))
    if core.any():
        rows, cols = np.nonzero(core)
        side = max(side, int(max(np.abs(rows - row).max(), np.abs(cols - col).max())) + 1)
    side = max(side, 3)
    r0, r1 = max(row - side, 0), min(row + side + 1, npix)
    c0, c1 = max(col - side, 0), min(col + side + 1, npix)
    rows, cols = np.mgrid[r0:r1, c0:c1]
    sel = core[r0:r1, c0:c1]
    if sel.sum() < 7:
        sel = np.ones_like(sel)
    cutout = data[r0:r1, c0:c1][sel]
    L, M = beam.pix2lm(rows[sel], cols[sel])
    lpk, mpk = beam.pix2lm(row, col)

    # NOTE: Convert the isophote's full axes to σ, inverting a = 2σ√(−2 ln L).
    k = 2 * np.sqrt(-2 * np.log(isophot))
    model = Model(gaussian, independent_vars=["xy"])
    params = model.make_params(
        A={"value": float(data[row, col]), "min": 0.0},
        Wx={"value": guess.a / k, "min": 1e-6},
        Wy={"value": guess.b / k, "min": 1e-6},
        theta={"value": guess.theta},
        x0={"value": float(lpk), "vary": not fixcenter},
        y0={"value": float(mpk), "vary": not fixcenter},
    )
    try:
        result = model.fit(
            cutout,
            params,
            xy=(L, M),
            method="least_squares",
        )
    except Exception as err:
        raise BeamFitError(f"Gaussian fit failed: {err}") from err
    if not result.success:
        raise BeamFitError(f"Gaussian fit failed: {result.message}")

    best = result.best_values
    Wx, Wy, theta = abs(best["Wx"]), abs(best["Wy"]), best["theta"]
    contour = BeamEllipse(
        a=k * Wx,
        b=k * Wy,
        theta=theta,
        x0=best["x0"],
        y0=best["y0"],
        level=isophot,
    )
    quality: dict[str, Any] = {
        "redchi": float(cast(float, result.redchi)),
        "rms": float(np.sqrt(np.mean(np.asarray(result.residual) ** 2))),
        "npoints": int(cutout.size),
        "amplitude": float(best["A"]),
        "stderr": {
            name: (None if p.stderr is None else float(p.stderr))
            for name, p in result.params.items()
        },
        "box": (r0, r1, c0, c1),
    }
    return contour, result, quality
