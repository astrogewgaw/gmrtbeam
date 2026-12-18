"""
Simulate the tied-array beams of the GMRT.

Conventions used throughout `gmrtbeam`:

- ``l`` points East and ``m`` points North. Offsets on the sky are given as ``(l, m)`` in
  arcseconds, i.e. direction cosines scaled by ``206264.8``.
- Images are stored in standard FITS orientation: the row index increases towards North
  and the column index increases towards **West** (``CDELT1 < 0``). The phase centre sits on
  the central pixel of an odd-sized grid.
- Convert pixels to offsets only through `GMRTBeam.pix2lm` and `GMRTBeam.lm2pix`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum, auto
from functools import cached_property
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import ultraplot as uplt
from astropy.coordinates import (
    TETE,
    EarthLocation,
    HADec,
    Latitude,
    Longitude,
    SkyCoord,
    UnitSphericalRepresentation,
)
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from numpy.polynomial import Polynomial
from ultraplot.axes import Axes as uAxes

# NOTE: GMRT's antennas. The (X, Y, Z) coordinates are in metres, relative to C02, in the
# local equatorial frame: Z points to the celestial pole, X to the local meridian at the
# equator, and Y to the East. Only the 30 real antennas are listed here.
GMRTANTS: dict[str, tuple[float, float, float]] = {
    "C00": (6.95, 687.88, -20.04),
    "C01": (13.25, 326.45, -40.35),
    "C02": (0.00, 0.00, 0.00),
    "C03": (-51.20, -372.71, 133.59),
    "C04": (-51.01, -565.96, 123.43),
    "C05": (79.12, 67.81, -246.59),
    "C06": (71.25, -31.43, -220.58),
    "C08": (130.80, 280.68, -400.33),
    "C09": (48.61, 41.95, -151.65),
    "C10": (191.35, -164.87, -587.49),
    "C11": (102.49, -603.25, -321.56),
    "C12": (209.28, 174.85, -635.54),
    "C13": (368.67, -639.50, -1117.92),
    "C14": (207.37, -473.69, -628.63),
    "E02": (-348.18, 2814.55, 953.67),
    "E03": (-707.56, 4576.04, 1932.46),
    "E04": (-1037.59, 7780.57, 2903.29),
    "E05": (-1177.96, 10199.90, 3343.20),
    "E06": (-1572.05, 12073.32, 4543.13),
    "S01": (942.99, 633.96, -2805.93),
    "S02": (1452.91, -367.22, -4279.16),
    "S03": (2184.63, 333.10, -6404.96),
    "S04": (3072.95, 947.79, -8979.50),
    "S06": (4592.83, -369.09, -13382.48),
    "W01": (-201.35, -1591.95, 591.32),
    "W02": (-482.34, -3099.44, 1419.39),
    "W03": (-991.46, -5200.01, 2899.11),
    "W04": (-1733.91, -7039.06, 5067.53),
    "W05": (-2705.69, -8103.26, 7817.14),
    "W06": (-3101.52, -11245.77, 8916.26),
}

# NOTE: Names of the 30 real GMRT antennas. A tuple, so that it cannot be mutated.
GMRTANTNAMES: tuple[str, ...] = tuple(GMRTANTS)

# NOTE: Number of real antennas at the GMRT.
GMRTNUMANT = len(GMRTANTS)

# NOTE: Antenna names in the bit order of TGC's 32-bit antenna masks. Bits 30 and 31 are
# historical placeholders (C07 and S05 do not exist), named with an "X" so that they can
# never be selected by mistake.
GMRTMASKORDER: tuple[str, ...] = (*GMRTANTNAMES, "C07X", "S05X")

# NOTE: Names that look like antennas but are not.
GMRTPLACEHOLDERS = frozenset({"C07", "S05", "C07X", "S05X"})

# NOTE: GMRT's latitude and longitude, as provided online and confirmed by Mekhala and
# Sanjay. The height (588 m) is that of the reference antenna C02, from the GMRT Observer's
# Manual (https://www.gmrt.ncra.tifr.res.in/doc/obs_manual.pdf).
GMRTLOC = EarthLocation.from_geodetic(lat="19:05:47", lon="74:02:59", height=588 * u.m)

# NOTE: Diameter of a GMRT dish, in metres.
GMRTDISH = 45.0

# NOTE: The GMRT's local timezone.
IST = ZoneInfo("Asia/Kolkata")

# NOTE: uGMRT bands and the frequency range (MHz) over which each band's primary-beam
# polynomial applies.
GMRTBANDS: dict[int, tuple[float, float]] = {
    2: (120.0, 250.0),
    3: (250.0, 500.0),
    4: (550.0, 850.0),
    5: (1000.0, 1460.0),
}

# NOTE: GMRT primary-beam polynomials for each band, as defined in AIPS PBCOR:
#
#   1.0
#   + X*PBPARM(3)/(10**3)
#   + X*X*PBPARM(4)/(10**7)
#   + X*X*X*PBPARM(5)/(10**10)
#   + X*X*X*X*PBPARM(6)/(10**13)
#
# where X = (distance from the pointing position in arcmin times the frequency in GHz)**2.
# The coefficients are from Santaji's note dated 29 November 2023.
GMRTPBPOLYS: dict[int, Polynomial] = {
    2: Polynomial([1.0, -3.089e-3, 39.314e-7, -23.011e-10, 5.037e-13]),
    3: Polynomial([1.0, -3.129e-3, 38.816e-7, -21.608e-10, 4.483e-13]),
    4: Polynomial([1.0, -3.263e-3, 42.618e-7, -25.580e-10, 5.823e-13]),
    5: Polynomial([1.0, -2.614e-3, 27.594e-7, -13.268e-10, 2.395e-13]),
}

# NOTE: Number of arcseconds in a radian.
ARCSEC = float(np.rad2deg(1.0) * 3600.0)

# NOTE: Speed of light, in m/s.
CLIGHT = 299792458.0


def band(f0: float) -> int:
    """
    Return the uGMRT band whose primary-beam polynomial applies at `f0` (MHz).

    Frequencies between two bands use the nearest band, with a warning. Frequencies outside
    every band raise `ValueError`.
    """
    for key, (lo, hi) in GMRTBANDS.items():
        if lo <= f0 < hi:
            return key
    lo, hi = min(b[0] for b in GMRTBANDS.values()), max(b[1] for b in GMRTBANDS.values())
    if not (lo <= f0 <= hi):
        raise ValueError(f"Frequency = {f0} MHz is outside the uGMRT bands ({lo}-{hi} MHz)!")
    nearest = min(GMRTBANDS, key=lambda k: min(abs(f0 - edge) for edge in GMRTBANDS[k]))
    warnings.warn(
        f"Frequency = {f0} MHz lies between bands; using the band {nearest} primary beam.",
        stacklevel=2,
    )
    return nearest


def _smallestroot(poly: Polynomial) -> float | None:
    """Return the smallest positive real root of `poly`, or None."""
    roots = poly.roots()
    real = roots[np.isclose(roots.imag, 0.0) & (roots.real > 0.0)].real
    return float(real.min()) if real.size else None


def pbradius(f0: float, level: float = 0.5) -> float:
    """
    Return the radius (arcmin) at which the primary beam falls to `level` at `f0` (MHz).

    With the default `level`, this is the half width at half maximum (HWHM).
    """
    poly = GMRTPBPOLYS[band(f0)]
    x = _smallestroot(poly - level)
    if x is None:
        raise ValueError(f"The primary beam never reaches {level} at {f0} MHz.")
    return float(np.sqrt(x) / (f0 / 1e3))


def primarybeam(r: np.ndarray | float, f0: float) -> np.ndarray:
    """
    Evaluate the GMRT primary-beam power pattern at radius `r` (arcmin) and `f0` (MHz).

    The polynomial is only valid inside its first null (or its first minimum, if it has no
    null). The beam is set to zero beyond that.
    """
    poly = GMRTPBPOLYS[band(f0)]
    x = (np.asarray(r, dtype=np.float64) * (f0 / 1e3)) ** 2
    xmax = _smallestroot(poly)
    if xmax is None:
        xmax = _smallestroot(poly.deriv()) or np.inf
    pb = np.where(x < xmax, poly(x), 0.0)
    return np.clip(pb, 0.0, 1.0)


def firstnull(f0: float) -> float:
    """
    Return the radius (deg) of the primary beam's first null, as ``1.22 λ/D``.

    This is the radius within which `refs/at/ang_cal.py` looks for in-field targets.
    """
    return float(np.rad2deg(1.22 * CLIGHT / (f0 * 1e6) / GMRTDISH))


def mask2ants(mask: int) -> list[str]:
    """
    Convert a TGC 32-bit antenna mask into a list of antenna names.

    The placeholder bits 30 and 31 (C07X and S05X) are ignored.
    """
    names = [name for i, name in enumerate(GMRTMASKORDER) if int(mask) & (1 << i)]
    return [name for name in names if name not in GMRTPLACEHOLDERS]


def ants2mask(names: list[str] | tuple[str, ...]) -> int:
    """Convert a list of antenna names into a TGC 32-bit antenna mask."""
    mask = 0
    for name in names:
        mask |= 1 << GMRTMASKORDER.index(name)
    return mask


def parsetime(
    obstime: Time | datetime | float | str | None = None,
    datestr: str | None = None,
    timestr: str | None = None,
) -> Time:
    """
    Convert an observation time into an `astropy.time.Time`, located at the GMRT.

    `obstime` may be:

    - an `astropy.time.Time`;
    - a `datetime`. A naive `datetime` is taken to be in IST;
    - a number, taken to be a Unix timestamp (what TGC provides);
    - a string, parsed by `astropy.time.Time` and taken to be UTC.

    If `obstime` is None, `datestr` (``dd/mm/yy`` or ``dd-mm-yy``) and `timestr`
    (``HH:MM:SS``) give the time in IST.
    """
    match obstime:
        case Time():
            return Time(obstime, location=GMRTLOC)
        case datetime():
            dt = obstime if obstime.tzinfo is not None else obstime.replace(tzinfo=IST)
            return Time(dt.astimezone(timezone.utc), scale="utc", location=GMRTLOC)
        case int() | float() | np.integer() | np.floating():
            return Time(float(obstime), format="unix", scale="utc", location=GMRTLOC)
        case str():
            return Time(obstime, scale="utc", location=GMRTLOC)
        case None:
            if datestr is None or timestr is None:
                raise ValueError("Either obstime, or both datestr and timestr, must be given.")
            datestr = datestr.replace("-", "/")
            dt = datetime.strptime(f"{datestr} {timestr}", "%d/%m/%y %H:%M:%S")
            return parsetime(dt.replace(tzinfo=IST))
    raise TypeError(f"Cannot interpret {obstime!r} as a time.")


def xyz2uvw(xyz: np.ndarray, ha: float, dec: float, f0: float) -> np.ndarray:
    """
    Convert antenna (X, Y, Z) coordinates (metres) into (u, v, w) coordinates (wavelengths).

    This is the standard (H, δ) rotation (Thompson, Moran & Swenson, eq. 4.1). `xyz` may be
    a single (3,) vector or an (N, 3) array; the result has the same shape. `ha` and `dec`
    are in radians, and `f0` is in MHz.
    """
    rotation = np.asarray(
        [
            (np.sin(ha), np.cos(ha), 0.0),
            (-np.sin(dec) * np.cos(ha), np.sin(dec) * np.sin(ha), np.cos(dec)),
            (np.cos(dec) * np.cos(ha), -np.cos(dec) * np.sin(ha), np.sin(dec)),
        ]
    )
    return np.asarray(xyz, dtype=np.float64) @ rotation.T * (f0 * 1e6 / CLIGHT)


def lonlat(coords: SkyCoord) -> Any:
    """Return the longitude and latitude of `coords`, in radians, in its own frame."""
    sph = cast(Any, coords).represent_as(UnitSphericalRepresentation)
    lon = np.asarray(cast(Any, sph.lon).to_value(u.rad), dtype=np.float64)
    lat = np.asarray(cast(Any, sph.lat).to_value(u.rad), dtype=np.float64)
    return np.stack([lon, lat]) if lon.ndim else np.asarray([float(lon), float(lat)])


def lm2sky(center: SkyCoord, l: np.ndarray | float, m: np.ndarray | float) -> SkyCoord:
    """
    Convert (l, m) offsets (arcsec) from `center` into sky coordinates.

    This is the exact inverse SIN projection (AIPS Memo 27). The result is in the same frame
    as `center`.
    """
    l, m = np.asarray(l, dtype=np.float64) / ARCSEC, np.asarray(m, dtype=np.float64) / ARCSEC
    ra0, dec0 = lonlat(center)
    n = np.sqrt(1.0 - l * l - m * m)
    dec = np.arcsin(m * np.cos(dec0) + n * np.sin(dec0))
    ra = ra0 + np.arctan2(l, n * np.cos(dec0) - m * np.sin(dec0))
    frame = center.frame.replicate_without_data()
    data = UnitSphericalRepresentation(lon=ra * u.rad, lat=dec * u.rad)
    return SkyCoord(frame.realize_frame(data))


def sky2lm(center: SkyCoord, coords: SkyCoord) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert sky coordinates into (l, m) offsets (arcsec) from `center` (SIN projection).

    `coords` is first transformed into the frame of `center`.
    """
    coords = coords.transform_to(center.frame)
    ra0, dec0 = lonlat(center)
    ra, dec = lonlat(coords)
    l = np.cos(dec) * np.sin(ra - ra0)
    m = np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(ra - ra0)
    return l * ARCSEC, m * ARCSEC


def make_wcs(center: SkyCoord, cdelt: float, npix: int) -> WCS:
    """
    Build a SIN-projected celestial WCS of `npix` × `npix` pixels of `cdelt` degrees.

    The reference pixel is the centre of the image (the central pixel when `npix` is odd), and
    RA increases to the left (``CDELT1 < 0``).
    """
    ra, dec = np.rad2deg(lonlat(center))
    header: dict[str, Any] = {
        "NAXIS": 2,
        "CTYPE1": "RA---SIN",
        "CTYPE2": "DEC--SIN",
        "CUNIT1": "deg",
        "CUNIT2": "deg",
        "CDELT1": -cdelt,
        "CDELT2": cdelt,
        "NAXIS1": npix,
        "NAXIS2": npix,
        "CRPIX1": (npix + 1) / 2,
        "CRPIX2": (npix + 1) / 2,
        "CRVAL1": float(ra),
        "CRVAL2": float(dec),
    }
    if isinstance(center.frame, TETE):
        # NOTE: TETE (true equator, true equinox) is FITS's geocentric apparent system.
        header["RADESYS"] = "GAPPT"
        obstime = cast(Any, center.frame).obstime
        header["MJD-OBS"] = float(obstime.mjd)
        header["DATE-OBS"] = str(obstime.utc.isot)
    else:
        header["RADESYS"] = "ICRS"
    wcs = WCS(header)
    wcs.pixel_shape = (npix, npix)
    return wcs


class BeamMode(Enum):
    """
    Beam modes at the GMRT.

    1. IA: Incoherent array, where voltages are added incoherently during beamforming,
       ``I_IA = |V_1|² + |V_2|² + ... + |V_N|²``. Its pattern is that of the primary beam.
    2. PA: Phased array, where voltages are added in phase during beamforming,
       ``I_PA = |V_1 + V_2 + ... + V_N|²``. This is the coherent tied-array power beam.
    3. PC: Post-correlation phased array, which keeps only the cross terms,
       ``I_PC = Σ_{j<k} Re(V_j V_k*) = (I_PA − I_IA) / 2``. GMRT observations form it by
       subtracting an IA beam from a PA beam; SPOTLIGHT forms it from visibilities.

    `GMRTBeam.data` is always a power pattern.
    """

    IA = auto()
    PA = auto()
    PC = auto()


@dataclass
class GMRTBeam:
    """
    The tied-array beam of the GMRT for a given antenna set, frequency, pointing and time.

    Parameters
    ----------
    f0:
        Observing frequency, in MHz. With a `bandwidth`, this is the band centre.
    rastr, decstr:
        Pointing centre. Strings are parsed as hours and degrees (e.g. ``"12h00m00s"``,
        ``"30d00m00s"``); `astropy.units.Quantity` values are used as they are.
    datestr, timestr:
        Observation time in IST, as ``dd/mm/yy`` and ``HH:MM:SS``. Ignored if `obstime`
        is given.
    mode:
        The beam mode (see `BeamMode`).
    data:
        The computed beam, filled by `compute`.
    gac:
        The antennas to use. Defaults to all 30 real antennas.
    obstime:
        Observation time; see `parsetime`. With a `duration`, this is the middle of the scan.
    frame:
        ``"icrs"`` if the pointing is in ICRS (J2000), or ``"apparent"`` if it is in apparent
        coordinates of date (TETE), as TGC provides them.
    weights:
        Optional complex weights per antenna; missing antennas get weight 1. A weight of 0 is
        equivalent to flagging the antenna.
    bandwidth, nchan:
        Average the beam over `nchan` channels spanning `bandwidth` MHz.
    duration, ntime:
        Average the beam over `ntime` snapshots spanning `duration` seconds.
    pbcorr:
        Multiply the beam by the primary beam.
    fovscale:
        Field of view, in units of `size`. Defaults to 10, or 30 for Dec < −20°.
    oversample:
        Number of pixels per `size`.
    """

    f0: float
    rastr: str | u.Quantity
    decstr: str | u.Quantity
    datestr: str | None = None
    timestr: str | None = None
    mode: BeamMode = BeamMode.PC
    data: np.ndarray | None = None
    gac: list[str] = field(default_factory=lambda: list(GMRTANTNAMES))
    obstime: Time | datetime | float | str | None = None
    frame: Literal["icrs", "apparent"] = "icrs"
    weights: dict[str, complex] | None = None
    bandwidth: float = 0.0
    nchan: int = 1
    duration: float = 0.0
    ntime: int = 1
    pbcorr: bool = False
    fovscale: float | None = None
    oversample: int = 8

    def __post_init__(self) -> None:
        self._validate()
        self.__dict__["_ready"] = True

    def __setattr__(self, name: str, value: Any) -> None:
        # NOTE: Changing an input invalidates every cached property and the computed beam.
        if name == "data":
            # NOTE: Data set by hand (e.g. a synthetic beam) must not be recomputed.
            self.__dict__["_computed"] = False
        if not (self.__dict__.get("_ready", False) and name in _INPUTS):
            super().__setattr__(name, value)
            return
        old = self.__dict__.get(name)
        super().__setattr__(name, value)
        try:
            self._validate()
        except ValueError:
            super().__setattr__(name, old)
            raise
        for key in _CACHED:
            self.__dict__.pop(key, None)
        self.__dict__["data"] = None

    def _validate(self) -> None:
        """Check the inputs, raising `ValueError` on anything invalid."""
        if self.f0 <= 0:
            raise ValueError(f"Frequency must be positive, not {self.f0} MHz.")
        if self.nchan < 1 or self.ntime < 1:
            raise ValueError("nchan and ntime must be at least 1.")
        if self.oversample < 2:
            raise ValueError("oversample must be at least 2.")
        if self.frame not in ("icrs", "apparent"):
            raise ValueError(f"Unknown frame {self.frame!r}; use 'icrs' or 'apparent'.")
        if self.obstime is None and (self.datestr is None or self.timestr is None):
            raise ValueError("Either obstime, or both datestr and timestr, must be given.")
        placeholders = [a for a in self.gac if a in GMRTPLACEHOLDERS]
        if placeholders:
            raise ValueError(f"{placeholders} are placeholders, not real GMRT antennas.")
        unknown = [a for a in self.gac if a not in GMRTANTS]
        if unknown:
            raise ValueError(f"Unknown antennas: {unknown}.")
        if len(set(self.gac)) != len(self.gac):
            warnings.warn("Duplicate antennas in gac have been removed.", stacklevel=3)
            self.__dict__["gac"] = list(dict.fromkeys(self.gac))
        if len(self.gac) < 2:
            raise ValueError("At least two antennas are needed to form a beam.")
        if self.weights is not None:
            unknown = [a for a in self.weights if a not in self.gac]
            if unknown:
                raise ValueError(f"Weights given for antennas not in gac: {unknown}.")

    @classmethod
    def from_tgc(
        cls,
        antmask: int,
        ra: float,
        dec: float,
        f0: float,
        unixtime: float,
        scanlen: float = 0.0,
        frame: Literal["icrs", "apparent"] = "apparent",
        **kwargs,
    ) -> GMRTBeam:
        """
        Create a beam from the inputs TGC provides for each scan.

        `antmask` is the 32-bit antenna mask, `ra` and `dec` are in radians, `f0` is in MHz
        and `unixtime` is the scan's start time. The beam is computed at the middle of the
        scan, `scanlen` seconds long.
        """
        return cls(
            f0=f0,
            rastr=ra * u.rad,
            decstr=dec * u.rad,
            gac=mask2ants(antmask),
            obstime=float(unixtime) + 0.5 * float(scanlen),
            frame=frame,
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the beam's inputs as a JSON-serialisable dictionary."""
        return {
            "f0": self.f0,
            "ra": float(cast(Any, self.ra).deg),
            "dec": float(cast(Any, self.dec).deg),
            "obstime": self.isot,
            "frame": self.frame,
            "mode": self.mode.name,
            "gac": list(self.gac),
            "weights": (
                None
                if self.weights is None
                else {k: [complex(v).real, complex(v).imag] for k, v in self.weights.items()}
            ),
            "bandwidth": self.bandwidth,
            "nchan": self.nchan,
            "duration": self.duration,
            "ntime": self.ntime,
            "pbcorr": self.pbcorr,
            "fovscale": self.fovscale,
            "oversample": self.oversample,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GMRTBeam:
        """Create a beam from a dictionary written by `to_dict`."""
        d = dict(d)
        weights = d.pop("weights", None)
        return cls(
            rastr=d.pop("ra") * u.deg,
            decstr=d.pop("dec") * u.deg,
            mode=BeamMode[d.pop("mode")],
            weights=None if weights is None else {k: complex(*v) for k, v in weights.items()},
            **d,
        )

    def to_fits(self, fn: str | Path) -> None:
        """Write the computed beam to a FITS file, computing it first if needed."""
        if self.data is None:
            self.compute()
        header = self.wcs.to_header()
        header["BUNIT"] = ("", "Peak-normalised power")
        header["BMODE"] = (self.mode.name, "GMRT beam mode")
        header["FREQ"] = (self.f0 * 1e6, "Hz")
        header["DATE-OBS"] = self.isot
        header["NANT"] = len(self.gac)
        header["ANTENNAS"] = ",".join(self.gac)
        fits.PrimaryHDU(data=self.data, header=header).writeto(fn, overwrite=True)

    @cached_property
    def coords(self) -> SkyCoord:
        """The pointing centre, in ICRS or in apparent coordinates of date (TETE)."""
        frame = "icrs" if self.frame == "icrs" else TETE(obstime=self.time, location=GMRTLOC)
        if isinstance(self.rastr, u.Quantity):
            return SkyCoord(ra=self.rastr, dec=self.decstr, frame=frame)
        return SkyCoord(ra=self.rastr, dec=self.decstr, unit=(u.hourangle, u.deg), frame=frame)

    @cached_property
    def ra(self) -> Longitude:
        """Right ascension of the pointing centre, in its own frame."""
        return cast(Longitude, self.coords.ra)

    @cached_property
    def rarad(self) -> float:
        """Right ascension of the pointing centre, in radians."""
        return float(cast(np.ndarray, self.ra.radian))

    @cached_property
    def dec(self) -> Latitude:
        """Declination of the pointing centre, in its own frame."""
        return cast(Latitude, self.coords.dec)

    @cached_property
    def decrad(self) -> float:
        """Declination of the pointing centre, in radians."""
        return float(cast(np.ndarray, self.dec.radian))

    @cached_property
    def time(self) -> Time:
        """The observation time (middle of the scan)."""
        return parsetime(self.obstime, self.datestr, self.timestr)

    @cached_property
    def isot(self) -> str:
        """The observation time, as an ISO 8601 UTC string."""
        return str(cast(Any, self.time.utc).isot)

    @cached_property
    def utc(self) -> datetime:
        """The observation time, as an aware UTC `datetime`."""
        return cast(datetime, self.time.to_datetime(timezone=timezone.utc))

    @cached_property
    def ist(self) -> datetime:
        """The observation time, as an aware IST `datetime`."""
        return self.utc.astimezone(IST)

    @cached_property
    def lst(self) -> float:
        """Apparent local sidereal time, in radians."""
        return float(cast(np.ndarray, self.time.sidereal_time(kind="apparent").radian))

    @cached_property
    def times(self) -> Time:
        """The snapshot times averaged over: `ntime` samples spanning `duration` seconds."""
        if self.ntime == 1 or self.duration == 0.0:
            return cast(Time, self.time.reshape((1,)))
        offsets = (np.arange(self.ntime) + 0.5) / self.ntime - 0.5
        return cast(Time, self.time + offsets * self.duration * u.s)

    @cached_property
    def freqs(self) -> np.ndarray:
        """The channel frequencies averaged over (MHz): `nchan` spanning `bandwidth`."""
        if self.nchan == 1 or self.bandwidth == 0.0:
            return np.asarray([self.f0])
        offsets = (np.arange(self.nchan) + 0.5) / self.nchan - 0.5
        return self.f0 + offsets * self.bandwidth

    @cached_property
    def hadecs(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Hour angle and declination (radians) of the pointing at each of `times`.

        The full astropy chain is used, so precession, nutation and aberration are included.
        Refraction is not.
        """
        hadec = self.coords.transform_to(HADec(obstime=self.times, location=GMRTLOC))
        ha = np.atleast_1d(np.asarray(cast(Any, hadec.ha).radian, dtype=np.float64))
        dec = np.atleast_1d(np.asarray(cast(Any, hadec.dec).radian, dtype=np.float64))
        return ha, dec

    @cached_property
    def ha(self) -> float:
        """Hour angle of the pointing at the observation time, in radians."""
        hadec = self.coords.transform_to(HADec(obstime=self.time, location=GMRTLOC))
        return float(cast(Any, hadec.ha).radian)

    @cached_property
    def hadec_dec(self) -> float:
        """Declination of the pointing, of date, at the observation time, in radians."""
        hadec = self.coords.transform_to(HADec(obstime=self.time, location=GMRTLOC))
        return float(cast(Any, hadec.dec).radian)

    @cached_property
    def xyz(self) -> np.ndarray:
        """(N, 3) antenna positions (metres) of the selected antennas, in `gac` order."""
        return np.asarray([GMRTANTS[a] for a in self.gac], dtype=np.float64)

    @cached_property
    def uvw(self) -> np.ndarray:
        """(N, 3) antenna (u, v, w), in wavelengths, at the observation time and `f0`."""
        return xyz2uvw(self.xyz, ha=self.ha, dec=self.hadec_dec, f0=self.f0)

    @cached_property
    def antweights(self) -> np.ndarray:
        """(N,) complex antenna weights, in `gac` order."""
        weights = self.weights or {}
        return np.asarray([complex(weights.get(a, 1.0)) for a in self.gac], dtype=np.complex128)

    @cached_property
    def allantennas(self) -> dict[str, dict[str, np.ndarray]]:
        """xyz and uvw of every real antenna, at the observation time and `f0`."""
        return {
            name: {
                "xyz": np.asarray(xyz),
                "uvw": xyz2uvw(np.asarray(xyz), ha=self.ha, dec=self.hadec_dec, f0=self.f0),
            }
            for name, xyz in GMRTANTS.items()
        }

    @cached_property
    def antennas(self) -> dict[str, dict[str, np.ndarray]]:
        """xyz and uvw of the selected antennas."""
        return {antenna: self.allantennas[antenna] for antenna in self.gac}

    @cached_property
    def antpairs(self) -> list[tuple[str, str]]:
        """Every unordered pair of selected antennas."""
        return list(combinations(self.gac, 2))

    @cached_property
    def allantpairs(self) -> list[tuple[str, str]]:
        """Every unordered pair of real antennas."""
        return list(combinations(GMRTANTNAMES, 2))

    @cached_property
    def basepairs(self) -> list[tuple[str, str]]:
        """Every ordered pair of selected antennas."""
        return list(permutations(self.gac, 2))

    @cached_property
    def allbasepairs(self) -> list[tuple[str, str]]:
        """Every ordered pair of real antennas."""
        return list(permutations(GMRTANTNAMES, 2))

    def baseline(self, A: str, B: str) -> float:
        """Projected (u, v) length of baseline A−B, in wavelengths."""
        uA, vA, _ = self.allantennas[A]["uvw"]
        uB, vB, _ = self.allantennas[B]["uvw"]
        return float(np.hypot(uA - uB, vA - vB))

    @cached_property
    def baselines(self) -> dict[str, float]:
        """Projected lengths of every ordered baseline of the selected antennas."""
        return {f"{A}-{B}": self.baseline(A, B) for A, B in self.basepairs}

    @cached_property
    def allbaselines(self) -> dict[str, float]:
        """Projected lengths of every ordered baseline of the real antennas."""
        return {f"{A}-{B}": self.baseline(A, B) for A, B in self.allbasepairs}

    def phase(self, A: str, B: str) -> float:
        """Angle of baseline A−B in the (u, v) plane, in radians from +u towards +v."""
        uA, vA, _ = self.allantennas[A]["uvw"]
        uB, vB, _ = self.allantennas[B]["uvw"]
        return float(np.arctan2(vA - vB, uA - uB))

    @cached_property
    def phases(self) -> dict[str, float]:
        """Angles of every ordered baseline of the selected antennas."""
        return {f"{A}-{B}": self.phase(A, B) for A, B in self.basepairs}

    @cached_property
    def allphases(self) -> dict[str, float]:
        """Angles of every ordered baseline of the real antennas."""
        return {f"{A}-{B}": self.phase(A, B) for A, B in self.allbasepairs}

    @cached_property
    def size(self) -> float:
        """Estimated beam size, 1/B_max (projected), in degrees."""
        uv = self.uvw[:, :2]
        bmax = np.hypot(*(uv[:, None, :] - uv[None, :, :]).transpose(2, 0, 1)).max()
        return float(np.rad2deg(1.0 / bmax))

    @cached_property
    def fovsize(self) -> float:
        """Side of the simulated field, in degrees."""
        scale = self.fovscale or (10.0 if self.decrad > np.deg2rad(-20.0) else 30.0)
        return float(scale * self.size)

    @cached_property
    def cellsize(self) -> float:
        """Pixel size, in degrees."""
        return self.size / self.oversample

    @cached_property
    def npix(self) -> int:
        """Number of pixels along each side. Always odd, so the phase centre is a pixel."""
        npix = int(np.round(self.fovsize / self.cellsize))
        return npix if npix % 2 else npix + 1

    @cached_property
    def wcs(self) -> WCS:
        """The beam image's WCS (SIN projection, centred on the pointing)."""
        return make_wcs(self.coords, self.cellsize, self.npix)

    def pix2lm(self, row: np.ndarray | float, col: np.ndarray | float) -> tuple[Any, Any]:
        """Convert 0-based (row, col) pixel positions into (l, m) offsets, in arcsec."""
        center = (self.npix - 1) / 2
        cell = self.cellsize * 3600.0
        return -(np.asarray(col) - center) * cell, (np.asarray(row) - center) * cell

    def lm2pix(self, l: np.ndarray | float, m: np.ndarray | float) -> tuple[Any, Any]:
        """Convert (l, m) offsets (arcsec) into 0-based (row, col) pixel positions."""
        center = (self.npix - 1) / 2
        cell = self.cellsize * 3600.0
        return center + np.asarray(m) / cell, center - np.asarray(l) / cell

    @cached_property
    def lmgrid(self) -> tuple[np.ndarray, np.ndarray]:
        """(L, M) offsets (arcsec) of every pixel; ``data[j, i]`` is at ``(L[j, i], M[j, i])``."""
        rows, cols = np.mgrid[0 : self.npix, 0 : self.npix]
        return self.pix2lm(rows, cols)

    @cached_property
    def hwhm(self) -> float:
        """Half width at half maximum of the primary beam, in arcmin."""
        return pbradius(self.f0, 0.5)

    @cached_property
    def uvcoverage(self) -> tuple[np.ndarray, np.ndarray]:
        """(u, v) of every ordered baseline of the selected antennas, in wavelengths."""
        uv = self.uvw[:, :2]
        duv = uv[:, None, :] - uv[None, :, :]
        mask = ~np.eye(len(self.gac), dtype=bool)
        return duv[..., 0][mask], duv[..., 1][mask]

    @cached_property
    def uvparams(self) -> tuple[float, float, float]:
        """
        Extent of the (u, v) coverage: longest baseline, widest perpendicular extent, angle.

        The angle (radians) is that of the longest baseline, from +u towards +v. The widest
        perpendicular extent is the longest baseline within ±30° of perpendicular (widened in
        steps until one is found), with a floor of a tenth of the longest baseline. This
        follows `refs/at/fit_beam.py::beam_uvestimate`.
        """
        u_, v_ = self.uvcoverage
        bsl, phz = np.hypot(u_, v_), np.arctan2(v_, u_)
        k = int(np.argmax(bsl))
        maxbsl, maxphz = float(bsl[k]), float(phz[k])
        dots = np.abs(np.cos(phz - maxphz))
        minbsl, maxdot = 0.0, np.cos(np.pi / 3.0)
        while minbsl == 0.0 and maxdot <= 1.05:
            sel = dots < maxdot
            minbsl = float(bsl[sel].max()) if sel.any() else 0.0
            maxdot += 0.05
        return maxbsl, max(minbsl, 0.1 * maxbsl), maxphz

    @cached_property
    def uvestimate(self) -> tuple[np.ndarray, np.ndarray]:
        """Outline (in the (u, v) plane) of the ellipse that bounds the (u, v) coverage."""
        maxbsl, minbsl, maxphz = self.uvparams
        p = np.linspace(0, 2 * np.pi, 360)
        tx, ty = maxbsl * np.cos(p), minbsl * np.sin(p)
        x = tx * np.cos(maxphz) - ty * np.sin(maxphz)
        y = ty * np.cos(maxphz) + tx * np.sin(maxphz)
        return x, y

    def _power(
        self,
        l: np.ndarray,
        m: np.ndarray,
        l0: float = 0.0,
        m0: float = 0.0,
    ) -> np.ndarray:
        """
        Unnormalised power at direction cosines (l, m), for a beam steered to (l0, m0).

        Averages over `times` and `freqs`, and applies the primary beam (always for IA, and
        for the other modes if `pbcorr` is set).
        """
        l, m = np.ravel(l).astype(np.float64), np.ravel(m).astype(np.float64)
        n = np.sqrt(1.0 - l * l - m * m)
        n0 = np.sqrt(1.0 - l0 * l0 - m0 * m0)
        lmn = np.stack([l - l0, m - m0, n - n0])
        r = np.hypot(l, m) * ARCSEC / 60.0

        w = self.antweights
        w2 = float(np.sum(np.abs(w) ** 2))
        chunk = max(1, int(4e6 // len(self.gac)))
        total = np.zeros(l.size, dtype=np.float64)
        has, decs = self.hadecs
        for ha, dec in zip(has, decs, strict=True):
            for f in self.freqs:
                power = np.empty(l.size, dtype=np.float64)
                if self.mode is BeamMode.IA:
                    power[:] = w2
                else:
                    uvw = xyz2uvw(self.xyz, ha=ha, dec=dec, f0=f)
                    for s in range(0, l.size, chunk):
                        phase = 2 * np.pi * (uvw @ lmn[:, s : s + chunk])
                        V = w @ np.exp(1j * phase)
                        power[s : s + chunk] = np.abs(V) ** 2
                    match self.mode:
                        case BeamMode.PA:
                            pass
                        case BeamMode.PC:
                            power = 0.5 * (power - w2)
                        case _:
                            raise NotImplementedError(self.mode)
                if self.pbcorr or self.mode is BeamMode.IA:
                    power = power * primarybeam(r, f)
                total += power
        return total / (len(has) * len(self.freqs))

    def response(
        self,
        l: np.ndarray | float,
        m: np.ndarray | float,
        steer: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """
        Beam response at offsets (l, m) (arcsec), for a beam steered to `steer` (arcsec).

        The response is normalised so that an unsteered beam is 1 at the phase centre, which
        is how `compute` normalises `data`.
        """
        l_, m_ = np.asarray(l, dtype=np.float64), np.asarray(m, dtype=np.float64)
        shape = np.broadcast(l_, m_).shape
        l_, m_ = np.broadcast_to(l_, shape), np.broadcast_to(m_, shape)
        power = self._power(l_ / ARCSEC, m_ / ARCSEC, steer[0] / ARCSEC, steer[1] / ARCSEC)
        return (power / self.peak).reshape(shape)

    @property
    def computed(self) -> bool:
        """Whether `data` was filled by `compute` (rather than set by hand)."""
        return bool(self.__dict__.get("_computed", False)) and self.data is not None

    @cached_property
    def peak(self) -> float:
        """Unnormalised power at the phase centre, used to normalise the beam."""
        peak = float(self._power(np.zeros(1), np.zeros(1))[0])
        if peak <= 0:
            raise ValueError("The beam has no power at the phase centre; check the weights.")
        return peak

    def compute(self) -> np.ndarray:
        """
        Compute the beam on the image grid and store it in `data`.

        The result is normalised to 1 at the phase centre (the central pixel), and stored in
        standard FITS orientation (columns increase westward). Returns `data`.
        """
        L, M = self.lmgrid
        self.__dict__["data"] = self.response(L, M)
        self.__dict__["_computed"] = True
        return cast(np.ndarray, self.data)

    def plot(
        self,
        show: bool = True,
        save: str | None = None,
        ax: uAxes | Axes | None = None,
        **kwargs,
    ) -> None:
        """Plot the beam against (l, m) offsets in arcsec, with East to the left."""

        def plotter(ax):
            data = self.data if self.data is not None else self.compute()
            half = 0.5 * self.npix * self.cellsize * 3600
            hm = ax.imshow(
                data,
                cmap="batlow",
                origin="lower",
                vmin=data.min(),
                vmax=data.max(),
                extent=(half, -half, -half, half),
            )
            ax.format(
                title="Synthesized beam",
                xlabel="l (East-West) arcsec",
                ylabel="m (North-South) arcsec",
            )
            ax.colorbar(hm)

        if ax is None:
            fig = uplt.figure(width=3.5, height=3.5)
            plotter(fig.subplot())
            if save is not None:
                fig.savefig(save, dpi=kwargs.get("dpi", 150))
            if show:
                uplt.show()
        else:
            plotter(ax)

    def plotuv(
        self,
        show: bool = True,
        save: str | None = None,
        ax: uAxes | Axes | None = None,
        **kwargs,
    ) -> None:
        """Plot the (u, v) coverage, and the ellipse that bounds it."""

        def plotter(ax):
            ax.scatter(*self.uvcoverage, edgecolor="black")
            ax.plot(*self.uvestimate, lw=2, color="red")
            ax.format(xlabel="u", ylabel="v", title=r"$uv$-coverage")

        if ax is None:
            fig = uplt.figure(width=3.5, height=3.5)
            plotter(fig.subplot())
            if save is not None:
                fig.savefig(save, dpi=kwargs.get("dpi", 150))
            if show:
                uplt.show()
        else:
            plotter(ax)

    def plotsky(
        self,
        show: bool = True,
        save: str | None = None,
        ax: Axes | None = None,
        **kwargs,
    ) -> None:
        """Plot the beam on the sky, using its WCS (East is to the left)."""

        def plotter(ax):
            data = self.data if self.data is not None else self.compute()
            hm = ax.imshow(data, cmap="batlow", origin="lower", vmin=data.min(), vmax=data.max())
            ax.set_title("Synthesized beam")
            ax.set_ylabel("Declination (Dec)")
            ax.set_xlabel("Right ascension (RA)")
            return hm

        if ax is None:
            fig = plt.figure(figsize=(4, 4))
            ax = fig.add_subplot(projection=self.wcs)
            hm = plotter(ax)
            fig.colorbar(cast(ScalarMappable, hm))
            if save is not None:
                fig.savefig(save, dpi=kwargs.get("dpi", 150))
            if show:
                uplt.show()
        else:
            plotter(ax)


# NOTE: Fields whose change invalidates cached properties and the computed beam.
_INPUTS = frozenset(f.name for f in fields(GMRTBeam) if f.name != "data")

# NOTE: Names of every cached property of GMRTBeam.
_CACHED = frozenset(k for k, v in vars(GMRTBeam).items() if isinstance(v, cached_property))
