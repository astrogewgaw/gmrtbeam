"""
Tile a region of the sky with GMRT beams.

The beams sit on a hexagonal lattice stretched to the beam ellipse, so that neighbouring
beams touch at the fitted isophote: the spacing is ``√3/2·a`` along the major axis and ``b``
along the minor axis, with alternate columns offset by ``b/2``. The lattice is rotated by the
beam's angle. All offsets are (l, m) in arcsec, with l East and m North.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import ultraplot as uplt
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.visualization.wcsaxes import SphericalCircle
from astropy.wcs import WCS
from matplotlib.axes import Axes
from ultraplot.axes import Axes as uAxes

from gmrtbeam.core import GMRTBeam, lm2sky, lonlat, make_wcs, sky2lm
from gmrtbeam.fit import BeamEllipse, BeamFitter

TileMode = Literal["size", "overlap", "fixed"]


@dataclass(frozen=True)
class Region(ABC):
    """
    A region of the sky to tile, centred on the pointing, in (l, m) arcsec.

    A region that is star-shaped about the centre has a *gauge*: the factor by which it must
    be scaled for a point to lie on its boundary. Points with gauge ≤ 1 lie inside.
    """

    kind: ClassVar[str] = "region"

    @abstractmethod
    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether the points (x, y) lie inside the region."""

    @abstractmethod
    def scaled(self, k: float) -> Region:
        """Return a copy of the region, scaled by `k` about the centre."""

    @property
    @abstractmethod
    def area(self) -> float:
        """Area, in square arcsec."""

    @property
    @abstractmethod
    def extent(self) -> float:
        """Largest distance of the boundary from the centre, in arcsec."""

    @property
    def radius(self) -> float:
        """A characteristic radius (arcsec): the radius of a circle of the same area."""
        return float(np.sqrt(self.area / np.pi))

    def gauge(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The gauge of each point (see `Region`). Not every region has one."""
        raise NotImplementedError(f"A {self.kind} cannot be scaled to fit a number of beams.")

    @abstractmethod
    def outline(self, npts: int = 360) -> tuple[np.ndarray, np.ndarray]:
        """Points (x, y) along the boundary, in arcsec. NaNs separate disjoint pieces."""

    def segments(self, npts: int = 360) -> list[tuple[np.ndarray, np.ndarray]]:
        """The boundary as a list of closed pieces (x, y), e.g. both circles of an annulus."""
        x, y = self.outline(npts)
        breaks = np.flatnonzero(~np.isfinite(x))
        pieces = np.split(np.arange(len(x)), breaks)
        return [(x[i], y[i]) for i in (p[np.isfinite(x[p])] for p in pieces) if len(i) > 1]

    def to_dict(self) -> dict[str, Any]:
        """Return the region as a JSON-serialisable dictionary."""
        d: dict[str, Any] = {"kind": self.kind}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            d[f.name] = [list(v) for v in value] if f.name == "vertices" else value
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Region:
        """Create a region from a dictionary written by `to_dict`."""
        d = dict(d)
        cls = {c.kind: c for c in (Circle, Ellipse, Hexagon, Polygon, Annulus)}[d.pop("kind")]
        if "vertices" in d:
            d["vertices"] = tuple(tuple(v) for v in d["vertices"])
        return cls(**d)


@dataclass(frozen=True)
class Circle(Region):
    """A circle of `radius` arcsec."""

    kind: ClassVar[str] = "circle"
    radius: float = 1.0  # type: ignore[assignment]

    def contains(self, x, y):
        """Whether the points (x, y) lie inside the circle."""
        return np.hypot(x, y) <= self.radius

    def gauge(self, x, y):
        """Distance from the centre, in units of the radius."""
        return np.hypot(x, y) / self.radius

    def scaled(self, k):
        """Return a copy with the radius scaled by `k`."""
        return Circle(radius=self.radius * k)

    @property
    def area(self):
        """Area, in square arcsec."""
        return float(np.pi * self.radius**2)

    @property
    def extent(self):
        """The radius."""
        return float(self.radius)

    def outline(self, npts=360):
        """Points along the circle."""
        p = np.linspace(0, 2 * np.pi, npts)
        return self.radius * np.cos(p), self.radius * np.sin(p)


@dataclass(frozen=True)
class Ellipse(Region):
    """An ellipse: semi-major axis `semimajor` (arcsec), axis ratio `ratio`, angle `theta`."""

    kind: ClassVar[str] = "ellipse"
    semimajor: float = 1.0
    ratio: float = 1.0
    theta: float = 0.0

    def _rotate(self, x, y):
        ct, st = np.cos(self.theta), np.sin(self.theta)
        return x * ct + y * st, -x * st + y * ct

    def contains(self, x, y):
        """Whether the points (x, y) lie inside the ellipse."""
        return self.gauge(x, y) <= 1.0

    def gauge(self, x, y):
        """Elliptical radius, in units of the ellipse's size."""
        xr, yr = self._rotate(np.asarray(x), np.asarray(y))
        return np.hypot(xr / self.semimajor, yr / (self.semimajor * self.ratio))

    def scaled(self, k):
        """Return a copy with both axes scaled by `k`."""
        return dataclasses.replace(self, semimajor=self.semimajor * k)

    @property
    def area(self):
        """Area, in square arcsec."""
        return float(np.pi * self.semimajor**2 * self.ratio)

    @property
    def extent(self):
        """The semi-major axis."""
        return float(self.semimajor * max(1.0, self.ratio))

    def outline(self, npts=360):
        """Points along the ellipse."""
        p = np.linspace(0, 2 * np.pi, npts)
        x, y = self.semimajor * np.cos(p), self.semimajor * self.ratio * np.sin(p)
        ct, st = np.cos(self.theta), np.sin(self.theta)
        return x * ct - y * st, x * st + y * ct


@dataclass(frozen=True)
class Polygon(Region):
    """A polygon, star-shaped about the centre, with `vertices` ((x, y) arcsec) in order."""

    kind: ClassVar[str] = "polygon"
    vertices: tuple[tuple[float, float], ...] = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))

    @property
    def _xy(self) -> np.ndarray:
        return np.asarray(self.vertices, dtype=np.float64)

    def contains(self, x, y):
        """Whether the points (x, y) lie inside the polygon."""
        return self.gauge(x, y) <= 1.0

    def gauge(self, x, y):
        """Distance from the centre, in units of the boundary's distance along the same ray."""
        x, y = np.atleast_1d(np.asarray(x, dtype=np.float64)), np.asarray(y, dtype=np.float64)
        shape = np.broadcast(x, y).shape
        x, y = np.broadcast_to(x, shape).ravel(), np.broadcast_to(y, shape).ravel()
        r = np.hypot(x, y)
        dx, dy = (
            np.where(r > 0, x / np.where(r > 0, r, 1), 1.0),
            np.where(r > 0, y / np.where(r > 0, r, 1), 0.0),
        )
        v = self._xy
        w = np.roll(v, -1, axis=0)
        boundary = np.full(r.shape, np.inf)
        for (x1, y1), (x2, y2) in zip(v, w, strict=True):
            ex, ey = x2 - x1, y2 - y1
            det = dx * (-ey) - dy * (-ex)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (x1 * (-ey) - y1 * (-ex)) / det
                s = (dx * y1 - dy * x1) / det
            hit = (np.abs(det) > 1e-12) & (t > 0) & (s >= -1e-12) & (s <= 1 + 1e-12)
            boundary = np.where(hit, np.minimum(boundary, t), boundary)
        return (r / boundary).reshape(shape)

    def scaled(self, k):
        """Return a copy with every vertex scaled by `k`."""
        return Polygon(vertices=tuple((x * k, y * k) for x, y in self.vertices))

    @property
    def area(self):
        """Area (shoelace formula), in square arcsec."""
        x, y = self._xy.T
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @property
    def extent(self):
        """Distance of the farthest vertex."""
        return float(np.hypot(*self._xy.T).max())

    def outline(self, npts=360):
        """The vertices, closed."""
        xy = np.vstack([self._xy, self._xy[:1]])
        return xy[:, 0], xy[:, 1]


@dataclass(frozen=True)
class Hexagon(Polygon):
    """A regular hexagon with circumradius `size` (arcsec), rotated by `theta` (radians)."""

    kind: ClassVar[str] = "hexagon"
    size: float = 1.0
    theta: float = 0.0
    vertices: tuple[tuple[float, float], ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        p = self.theta + np.arange(6) * np.pi / 3
        vertices = tuple((float(self.size * np.cos(a)), float(self.size * np.sin(a))) for a in p)
        object.__setattr__(self, "vertices", vertices)

    def scaled(self, k):
        """Return a copy with the circumradius scaled by `k`."""
        return Hexagon(size=self.size * k, theta=self.theta)

    def to_dict(self) -> dict[str, Any]:
        """Return the hexagon as a JSON-serialisable dictionary."""
        return {"kind": self.kind, "size": self.size, "theta": self.theta}


@dataclass(frozen=True)
class Annulus(Region):
    """An annulus between radii `inner` and `outer` (arcsec)."""

    kind: ClassVar[str] = "annulus"
    inner: float = 0.5
    outer: float = 1.0

    def contains(self, x, y):
        """Whether the points (x, y) lie inside the annulus."""
        r = np.hypot(x, y)
        return (r >= self.inner) & (r <= self.outer)

    def scaled(self, k):
        """Return a copy with both radii scaled by `k`."""
        return Annulus(inner=self.inner * k, outer=self.outer * k)

    @property
    def area(self):
        """Area, in square arcsec."""
        return float(np.pi * (self.outer**2 - self.inner**2))

    @property
    def extent(self):
        """The outer radius."""
        return float(self.outer)

    def outline(self, npts=360):
        """Points along both circles, separated by NaN."""
        p = np.linspace(0, 2 * np.pi, npts)
        x = np.concatenate([self.outer * np.cos(p), [np.nan], self.inner * np.cos(p)])
        y = np.concatenate([self.outer * np.sin(p), [np.nan], self.inner * np.sin(p)])
        return x, y


def lattice(
    ellipse: BeamEllipse,
    extent: float,
    recenter: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Every point of the beam's hexagonal lattice within `extent` arcsec of the centre.

    With `recenter`, one lattice point sits on the centre. Otherwise the lattice is shifted
    by half a cell along each axis.
    """
    dx, dy = np.sqrt(3) / 2 * ellipse.a, ellipse.b
    ni = int(np.ceil(extent / dx)) + 2
    nj = int(np.ceil(extent / dy)) + 2
    i, j = np.mgrid[-ni : ni + 1, -nj : nj + 1]
    xp = i * dx
    yp = (j + 0.5 * (i % 2)) * dy
    if not recenter:
        xp, yp = xp + 0.5 * dx, yp + 0.5 * dy
    ct, st = np.cos(ellipse.theta), np.sin(ellipse.theta)
    X, Y = xp * ct - yp * st, xp * st + yp * ct
    keep = np.hypot(X, Y) <= extent
    return X[keep], Y[keep]


@dataclass
class GMRTMosaic:
    """
    A tiling of the sky with copies of a GMRT beam.

    Parameters
    ----------
    nbeams:
        Number of beams. Optional in ``"fixed"`` mode, where it caps the number of beams.
    beam:
        The beam being tiled.
    fitter:
        The fitter that gives the beam ellipse. Not needed if `ellipse` is given.
    ellipse:
        The beam ellipse to tile with. Filled from `fitter` if not given.
    grid:
        Beam centres, (l, m) offsets in arcsec. Filled by `tile`.
    region:
        The region that was tiled. Filled by `tile`.
    radius:
        Characteristic radius of the tiled region (its radius, if it is a circle), arcsec.
    farea:
        Filling factor: the area of the beam ellipses over the area of the region.
    """

    nbeams: int | None
    beam: GMRTBeam
    fitter: BeamFitter | None = None
    farea: float = 0.0
    radius: float = 0.0
    ellipse: BeamEllipse | None = None
    center: tuple[float, float] = (0.0, 0.0)
    grid: tuple[np.ndarray, np.ndarray] | None = None
    region: Region | None = None
    tiled: BeamEllipse | None = None
    mode: TileMode = "size"

    NPIX: ClassVar[int] = 257

    def tile(
        self,
        region: Region | None = None,
        mode: TileMode = "size",
        recenter: bool = True,
        isophot: float = 0.5,
        maxradius: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Tile a region with beams, store the beam centres in `grid` and return them.

        Parameters
        ----------
        region:
            The region to tile. In ``"size"`` mode only its shape matters (default: a
            circle). Required in the other modes.
        mode:
            - ``"size"``: tile exactly `nbeams` beams, and scale the region until it just
              holds them (MOSAIC's "variable size" mode).
            - ``"overlap"``: tile exactly `nbeams` beams inside the fixed `region`, by scaling
              the beam ellipse, i.e. changing the level at which neighbours overlap.
            - ``"fixed"``: tile the fixed `region` with as many beams as fit (at most
              `nbeams`, if given).
        recenter:
            Put one beam on the phase centre.
        isophot:
            The level at which to fit the beam, if `ellipse` is not given.
        maxradius:
            In ``"size"`` mode, the largest the region may grow, as a fraction of the primary
            beam's HWHM. If `nbeams` beams need a larger region, the region is capped at this
            size and filled with as many beams as fit (with a warning).
        """
        ellipse = self._ellipse(isophot)
        self.mode = mode
        match mode:
            case "size":
                template = region or Circle(1.0)
                X, Y, region, tiled = self._tile_size(ellipse, template, recenter)
                limit = None if maxradius is None else maxradius * self.beam.hwhm * 60
                if limit is not None and region.radius > limit:
                    region = template.scaled(limit / template.radius)
                    X, Y = self._fill(ellipse, region, recenter, self.nbeams)
                    warnings.warn(
                        f"Only {len(X)} of {self.nbeams} beams fit within {maxradius} × the "
                        f"primary beam's HWHM.",
                        stacklevel=2,
                    )
            case "overlap":
                if region is None:
                    raise ValueError("The 'overlap' mode needs a region.")
                X, Y, region, tiled = self._tile_overlap(ellipse, region, recenter)
            case "fixed":
                if region is None:
                    raise ValueError("The 'fixed' mode needs a region.")
                X, Y, tiled = (*self._fill(ellipse, region, recenter, self.nbeams), ellipse)
            case _:
                raise ValueError(f"Unknown tiling mode {mode!r}.")

        self.grid, self.region, self.tiled = (X, Y), region, tiled
        self.radius = float(region.radius)
        self.farea = float(len(X) * tiled.area / region.area)
        self.center = (0.0, 0.0)
        return X, Y

    def _ellipse(self, isophot: float) -> BeamEllipse:
        """The beam ellipse, fitting it first if needed."""
        if self.ellipse is None:
            if self.fitter is None:
                self.fitter = BeamFitter(self.beam, model="elliptical")
            self.ellipse = self.fitter.fit(isophot=isophot)
        if self.ellipse is None:
            raise RuntimeError("No beam ellipse is available to tile with.")
        return self.ellipse

    def _need(self) -> int:
        """The number of beams to tile, which must be given."""
        if self.nbeams is None or self.nbeams < 1:
            raise ValueError("nbeams must be a positive number in this mode.")
        return int(self.nbeams)

    def _tile_size(
        self,
        ellipse: BeamEllipse,
        template: Region,
        recenter: bool,
    ) -> tuple[np.ndarray, np.ndarray, Region, BeamEllipse]:
        """Keep the `nbeams` lattice points of smallest gauge, and scale the region to fit."""
        N = self._need()
        cell = np.sqrt(3) / 2 * ellipse.a * ellipse.b
        scale = np.sqrt(N * cell / template.area)
        while True:
            extent = 1.5 * scale * template.extent + ellipse.a
            X, Y = lattice(ellipse, extent, recenter)
            g = template.gauge(X, Y)
            order = np.argsort(g, kind="stable")
            if len(X) > N and g[order[N]] * template.extent <= extent:
                break
            scale *= 1.5
        keep = order[:N]
        # NOTE: Scale the region to midway between the last beam kept and the next one, so
        # that every kept beam is strictly inside.
        s = 0.5 * (g[order[N - 1]] + g[order[N]])
        return X[keep], Y[keep], template.scaled(float(s)), ellipse

    def _fill(
        self,
        ellipse: BeamEllipse,
        region: Region,
        recenter: bool,
        cap: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Every lattice point inside `region`, keeping at most `cap` nearest the centre."""
        X, Y = lattice(ellipse, region.extent + ellipse.a, recenter)
        inside = region.contains(X, Y)
        X, Y = X[inside], Y[inside]
        if cap is not None and len(X) > cap:
            try:
                g = region.gauge(X, Y)
            except NotImplementedError:
                g = np.hypot(X, Y)
            keep = np.argsort(g, kind="stable")[:cap]
            X, Y = X[keep], Y[keep]
        return X, Y

    def _tile_overlap(
        self,
        ellipse: BeamEllipse,
        region: Region,
        recenter: bool,
    ) -> tuple[np.ndarray, np.ndarray, Region, BeamEllipse]:
        """Find the largest scale of the beam ellipse at which `nbeams` beams fit."""
        N = self._need()

        def count(k: float) -> int:
            return len(self._fill(ellipse.scaled(k), region, recenter)[0])

        # NOTE: Start from the scale at which N hexagonal cells have the region's area.
        k0 = float(np.sqrt(region.area / (N * np.sqrt(3) / 2 * ellipse.a * ellipse.b)))
        lo, hi = 0.5 * k0, 2.0 * k0
        for _ in range(20):
            if count(hi) < N:
                break
            hi *= 2.0
        for _ in range(20):
            if count(lo) >= N:
                break
            lo /= 2.0
        else:
            raise ValueError(f"Cannot fit {N} beams in the region.")
        for _ in range(60):
            mid = np.sqrt(lo * hi)
            if len(self._fill(ellipse.scaled(mid), region, recenter)[0]) >= N:
                lo = mid
            else:
                hi = mid
            if hi / lo < 1 + 1e-6:
                break
        tiled = ellipse.scaled(lo)
        if ellipse.level is not None:
            # NOTE: For a Gaussian beam, scaling the isophote at L by k gives the isophote at
            # L**(k²). This is only an estimate for other beam shapes.
            tiled = dataclasses.replace(tiled, level=float(ellipse.level ** (lo**2)))
        X, Y = self._fill(tiled, region, recenter, N)
        return X, Y, region, tiled

    @property
    def overlap(self) -> float | None:
        """The level at which neighbouring beams touch (an estimate in ``"overlap"`` mode)."""
        return None if self.tiled is None else self.tiled.level

    def _grid(self) -> tuple[np.ndarray, np.ndarray]:
        if self.grid is None:
            raise RuntimeError("Call tile() first.")
        return self.grid

    @property
    def coords(self) -> SkyCoord:
        """Sky coordinates of the beam centres, in the beam's frame (exact SIN projection)."""
        X, Y = self._grid()
        return lm2sky(self.beam.coords, X, Y)

    def table(self) -> Table:
        """A table of the beam centres: index, RA and Dec (deg and rad), and (l, m) offsets."""
        X, Y = self._grid()
        ra, dec = np.atleast_2d(lonlat(self.coords).T).T
        table = Table(
            {
                "index": np.arange(len(X)),
                "ra": np.rad2deg(ra) * u.deg,
                "dec": np.rad2deg(dec) * u.deg,
                "ra_rad": ra,
                "dec_rad": dec,
                "l": X * u.arcsec,
                "m": Y * u.arcsec,
            }
        )
        cast(dict, table.meta).update(self._meta())
        return table

    def _meta(self) -> dict[str, Any]:
        """Header metadata describing the tiling."""
        tiled = self.tiled or self.ellipse
        meta: dict[str, Any] = {
            "NBEAMS": len(self._grid()[0]),
            "RADIUS": (self.radius, "arcsec"),
            "FAREA": self.farea,
            "TILEMODE": self.mode,
            "FRAME": self.beam.frame,
            "DATE-OBS": self.beam.isot,
            "FREQ": (self.beam.f0 * 1e6, "Hz"),
        }
        if tiled is not None:
            meta.update(
                {
                    "BMAJ": (tiled.a, "arcsec"),
                    "BMIN": (tiled.b, "arcsec"),
                    "BPA": (tiled.pa_deg, "deg, North through East"),
                    "BLEVEL": tiled.level if tiled.level is not None else -1.0,
                }
            )
        return meta

    @property
    def wcs(self) -> WCS:
        """A WCS covering the tiled region with `NPIX` pixels (SIN, centred on the pointing)."""
        if self.region is None or self.grid is None:
            raise RuntimeError("Call tile() first.")
        tiled = self.tiled or self.ellipse
        extent = self.region.extent + (tiled.a if tiled is not None else 0.0)
        cdelt = 2.2 * extent / 3600 / self.NPIX
        return make_wcs(self.beam.coords, cdelt, self.NPIX)

    def lmgrid(self, npix: int | None = None) -> tuple[np.ndarray, np.ndarray, WCS]:
        """(L, M) offsets (arcsec) of every pixel of the mosaic image, and its WCS."""
        wcs = self.wcs
        if npix is not None and npix != self.NPIX:
            cdelt = abs(float(wcs.wcs.cdelt[1])) * self.NPIX / npix
            wcs = make_wcs(self.beam.coords, cdelt, npix)
        n = int(cast(tuple, wcs.pixel_shape)[0])
        cell = abs(float(wcs.wcs.cdelt[1])) * 3600
        center = (n - 1) / 2
        rows, cols = np.mgrid[0:n, 0:n]
        return -(cols - center) * cell, (rows - center) * cell, wcs

    def response(
        self,
        l: np.ndarray,
        m: np.ndarray,
        beam: GMRTBeam | None = None,
    ) -> np.ndarray:
        """
        Tiled-beam response at offsets (l, m) (arcsec): the maximum over beams of each beam's
        response, computed from the actual steered PSFs (not ellipses).
        """
        X, Y = self._grid()
        beam = beam or self.beam
        best = np.full(np.shape(l), -np.inf)
        for x, y in zip(X, Y, strict=True):
            best = np.maximum(best, beam.response(l, m, steer=(float(x), float(y))))
        return best

    def coverage(self, npix: int = 129, beam: GMRTBeam | None = None) -> np.ndarray:
        """The tiled-beam response map on the mosaic's WCS, with `npix` pixels per side."""
        L, M, _ = self.lmgrid(npix)
        return self.response(L, M, beam=beam)

    def hits(self, npix: int | None = None) -> np.ndarray:
        """Number of tiled beam ellipses covering each pixel of the mosaic image."""
        X, Y = self._grid()
        tiled = cast(BeamEllipse, self.tiled or self.ellipse)
        L, M, _ = self.lmgrid(npix)
        counts = np.zeros(L.shape, dtype=np.int32)
        for x, y in zip(X, Y, strict=True):
            counts += dataclasses.replace(tiled, x0=float(x), y0=float(y)).contains(L, M)
        return counts

    def stats(
        self, level: float | None = None, npix: int = 129, beam: GMRTBeam | None = None
    ) -> dict[str, float]:
        """
        Coverage statistics inside the tiled region: the fraction of its area where the tiled
        response is at least `level` (default: the tiling level), and the minimum and mean
        response.
        """
        region = cast(Region, self.region)
        tiled = self.tiled or self.ellipse
        level = level if level is not None else (tiled.level if tiled and tiled.level else 0.5)
        L, M, _ = self.lmgrid(npix)
        inside = region.contains(L, M)
        resp = self.response(L[inside], M[inside], beam=beam)
        return {
            "level": float(level),
            "fraction": float(np.mean(resp >= level)),
            "min": float(resp.min()),
            "mean": float(resp.mean()),
        }

    def over_time(
        self,
        times: list[Any] | Time,
        level: float | None = None,
        threshold: float = 0.9,
        npix: int = 65,
    ) -> Table:
        """
        Re-evaluate the coverage at other `times`, with the tiling held fixed.

        Returns a table of the time, the covered fraction and the minimum and mean response.
        Warns when the covered fraction drops below `threshold`.
        """
        rows = []
        for t in times:
            beam = dataclasses.replace(self.beam, data=None, obstime=t, datestr=None, timestr=None)
            stats = self.stats(level=level, npix=npix, beam=beam)
            rows.append({"time": beam.isot, **stats})
            if stats["fraction"] < threshold:
                warnings.warn(
                    f"Coverage at {beam.isot} is {stats['fraction']:.0%} (below {threshold:.0%}).",
                    stacklevel=2,
                )
        return Table(rows=rows)

    def to_fits(self, fn: str | Path, npix: int = 129, coverage: bool = True) -> None:
        """
        Write the tiling to a FITS file.

        The primary HDU holds the tiled-beam response map (or the ellipse hit counts, if
        `coverage` is False) on the mosaic's WCS. The ``BEAMS`` extension holds the table of
        beam centres.
        """
        L, M, wcs = self.lmgrid(npix)
        data = self.response(L, M) if coverage else self.hits(npix).astype(np.float32)
        header = wcs.to_header()
        header["BUNIT"] = "" if coverage else "count"
        for key, value in self._meta().items():
            header[key] = value
        primary = fits.PrimaryHDU(data=data, header=header)
        beams = fits.table_to_hdu(self.table())
        beams.name = "BEAMS"
        fits.HDUList([primary, beams]).writeto(fn, overwrite=True)

    def _regionsky(self) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """
        ICRS RA and Dec (deg) of the beam centres, and of each piece of the region's outline.

        Region files are always written in ICRS, so that they overlay on images. Beams computed
        in apparent coordinates are transformed; the tiny change of position angle that
        precession causes across the field is ignored.
        """
        coords = SkyCoord(self.coords.transform_to("icrs"))
        ra, dec = np.rad2deg(np.atleast_2d(lonlat(coords).T).T)
        pieces = []
        for x, y in [] if self.region is None else self.region.segments(181):
            outline = SkyCoord(lm2sky(self.beam.coords, x, y).transform_to("icrs"))
            px, py = np.rad2deg(lonlat(outline))
            pieces.append((px, py))
        return ra, dec, pieces

    def to_ds9(self, fn: str | Path) -> None:
        """
        Write the tiled beam ellipses (and the region) as a DS9 region file, in ICRS.

        DS9 takes semi-axes, and measures ellipse angles counter-clockwise from West, i.e.
        ``PA + 90°``.
        """
        tiled = cast(BeamEllipse, self.tiled or self.ellipse)
        ra, dec, pieces = self._regionsky()
        angle = (tiled.pa_deg + 90.0) % 360.0
        lines = ["# Region file format: DS9", f"# gmrtbeam tiling of {len(ra)} beams", "icrs"]
        for i, (r, d) in enumerate(zip(ra, dec, strict=True)):
            lines.append(
                f'ellipse({r:.8f},{d:.8f},{tiled.a / 2:.4f}",{tiled.b / 2:.4f}",{angle:.4f})'
                f" # text={{{i}}}"
            )
        for px, py in pieces:
            pts = ",".join(f"{a:.8f},{b:.8f}" for a, b in zip(px, py, strict=True))
            lines.append(f"polygon({pts}) # color=red")
        Path(fn).write_text("\n".join(lines) + "\n")

    def to_crtf(self, fn: str | Path) -> None:
        """
        Write the tiled beam ellipses (and the region) as a CASA region text file, in ICRS.

        A CRTF ellipse is ``ellipse[[x, y], [bmaj, bmin], pa]``, with semi-axes, and ``pa`` the
        position angle of the first (major) axis, North through East. This is the convention of
        the CASA documentation and of astropy-regions' CRTF reader and writer.
        """
        tiled = cast(BeamEllipse, self.tiled or self.ellipse)
        ra, dec, pieces = self._regionsky()
        lines = [
            "#CRTFv0",
            "global coord=ICRS, color=green",
            f"# gmrtbeam tiling of {len(ra)} beams",
        ]
        for i, (r, d) in enumerate(zip(ra, dec, strict=True)):
            lines.append(
                f"ellipse[[{r:.8f}deg, {d:.8f}deg], [{tiled.a / 2:.4f}arcsec, "
                f"{tiled.b / 2:.4f}arcsec], {tiled.pa_deg:.4f}deg] label='{i}'"
            )
        for px, py in pieces:
            pts = ", ".join(f"[{a:.8f}deg, {b:.8f}deg]" for a, b in zip(px, py, strict=True))
            lines.append(f"ann poly[{pts}] color=red")
        Path(fn).write_text("\n".join(lines) + "\n")

    def to_dict(self) -> dict[str, Any]:
        """Return the whole run (beam, fit and tiling) as a JSON-serialisable dictionary."""
        X, Y = self._grid()
        return {
            "beam": self.beam.to_dict(),
            "model": None if self.fitter is None else self.fitter.model,
            "ellipse": None if self.ellipse is None else self.ellipse.to_dict(),
            "tiled": None if self.tiled is None else self.tiled.to_dict(),
            "region": None if self.region is None else self.region.to_dict(),
            "mode": self.mode,
            "nbeams": self.nbeams,
            "radius": self.radius,
            "farea": self.farea,
            "grid": {"l": X.tolist(), "m": Y.tolist()},
        }

    def save(self, fn: str | Path) -> None:
        """Save the whole run (beam, fit and tiling) as JSON."""
        Path(fn).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GMRTMosaic:
        """Recreate a run from a dictionary written by `to_dict`. The beam is not computed."""
        beam = GMRTBeam.from_dict(d["beam"])
        ellipse = None if d["ellipse"] is None else BeamEllipse.from_dict(d["ellipse"])
        fitter = None
        if d.get("model"):
            fitter = BeamFitter(beam, model=d["model"], contour=ellipse)
        return cls(
            nbeams=d["nbeams"],
            beam=beam,
            fitter=fitter,
            ellipse=ellipse,
            tiled=None if d["tiled"] is None else BeamEllipse.from_dict(d["tiled"]),
            region=None if d["region"] is None else Region.from_dict(d["region"]),
            mode=d["mode"],
            radius=d["radius"],
            farea=d["farea"],
            grid=(np.asarray(d["grid"]["l"]), np.asarray(d["grid"]["m"])),
        )

    @classmethod
    def load(cls, fn: str | Path) -> GMRTMosaic:
        """Load a run saved by `save`."""
        return cls.from_dict(json.loads(Path(fn).read_text()))

    def plot(
        self,
        show: bool = True,
        save: str | None = None,
        ax: uAxes | Axes | None = None,
        primarybeam: bool = True,
        targets: SkyCoord | None = None,
        sources: SkyCoord | None = None,
        **kwargs,
    ) -> None:
        """
        Plot the tiling on the sky (East to the left).

        Optionally overlay the primary beam's half-power circle, in-field `targets` and other
        `sources` (e.g. from a catalogue).
        """

        def sky(x, y) -> tuple[np.ndarray, np.ndarray]:
            lon, lat = np.rad2deg(lonlat(lm2sky(self.beam.coords, x, y)))
            return lon, lat

        def plotter(ax):
            X, Y = self._grid()
            tiled = cast(BeamEllipse, self.tiled or self.ellipse)
            transform = ax.get_transform("world")
            ex, ey = tiled.outline(90)
            for i, (x, y) in enumerate(zip(X, Y, strict=True)):
                ax.plot(
                    *sky(ex + x, ey + y),
                    color="black",
                    lw=0.8,
                    transform=transform,
                    label="Tiled beams" if i == 0 else "_nolegend_",
                )
            ax.scatter(*sky(X, Y), s=4, color="red", transform=transform)
            if self.region is not None:
                for k, (rx, ry) in enumerate(self.region.segments()):
                    ax.plot(
                        *sky(rx, ry),
                        lw=2,
                        color="r",
                        transform=transform,
                        label=(
                            rf"Tiled region, $R =$ {self.radius / 60:.2f}'"
                            if k == 0
                            else "_nolegend_"
                        ),
                    )
            if primarybeam:
                circle = SphericalCircle(
                    (self.beam.ra, self.beam.dec),
                    (self.beam.hwhm * u.arcmin).to(u.deg),
                    lw=1.5,
                    ls="--",
                    edgecolor="tab:blue",
                    facecolor="none",
                    transform=transform,
                    label=f"Primary beam HWHM ({self.beam.hwhm:.1f}')",
                )
                ax.add_patch(circle)
            overlays = (
                (sources, {"marker": "+", "color": "gray", "label": "Sources"}),
                (targets, {"marker": "*", "color": "gold", "mec": "black", "label": "Targets"}),
            )
            for coords, style in overlays:
                if coords is not None and coords.size > 0:
                    lx, ly = sky2lm(self.beam.coords, coords)
                    ax.plot(*sky(lx, ly), ls="none", ms=10, transform=transform, **style)
            ax.plot(
                float(cast(Any, self.beam.ra).deg),
                float(cast(Any, self.beam.dec).deg),
                ".",
                mfc="blue",
                mec="black",
                markersize=15,
                transform=transform,
                label="Phase center",
            )
            ax.set_title("Tiling")
            ax.set_ylabel("Declination (Dec)")
            ax.set_xlabel("Right ascension (RA)")

        if ax is None:
            fig = plt.figure(figsize=(7.5, 7.5))
            ax = fig.add_subplot(projection=self.wcs)
            plotter(ax)
            ax.set_xlim(-0.5, self.NPIX - 0.5)
            ax.set_ylim(-0.5, self.NPIX - 0.5)
            ax.legend(loc="upper right", ncol=1)
            if save is not None:
                fig.savefig(save, dpi=kwargs.get("dpi", 150))
            if show:
                uplt.show()
        else:
            plotter(ax)
