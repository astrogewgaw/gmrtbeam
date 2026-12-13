"""
SPOTLIGHT integration: in-field targets, the beamformer's beam file, and automatic tiling.

This ports the production pipeline in `refs/at` (`auto_tile.py`, `ang_cal.py`,
`sort_infield.py` and `tile2spotlight.py`).
"""

from __future__ import annotations

import csv
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import astropy.units as u
import numpy as np
from astropy.coordinates import FK5, SkyCoord
from astropy.table import Table
from astropy.time import Time

from gmrtbeam.core import GMRTBeam, firstnull, lonlat, sky2lm
from gmrtbeam.fit import BeamEllipse, BeamFitError, BeamFitter, FitModel, uvellipse
from gmrtbeam.mosaic import GMRTMosaic

SpotlightMode = Literal["commensal", "targeted"]

# NOTE: SPOTLIGHT's beamformer runs on 16 compute nodes.
NNODES = 16

# NOTE: Number of "imaging" beams spread across the field in commensal mode.
NIMAGING = 160

# NOTE: Maximum number of in-field targets (one beam is kept for the pointing centre).
MAXTARGETS = 79


@dataclass(frozen=True)
class Target:
    """A catalogued source (FRB, pulsar, RRAT, magnetar, ...) to put a dedicated beam on."""

    name: str
    coord: SkyCoord
    kind: str = ""
    separation: float = 0.0


def sexagesimal(value: str, hours: bool = False) -> float:
    """
    Parse ``dd:mm:ss.s``, ``dd mm ss.s`` or ``ddhmmmss.ss`` (or partial forms) into degrees.

    With `hours`, the value is in hours and is converted to degrees. The sign is taken from
    the first character only, so stray signs in later fields (as in some catalogues, e.g.
    ``-01:23:-0.0000``) are ignored, as `refs/at/ang_cal.py` does.
    """
    s = value.strip().lower()
    if not s:
        raise ValueError("Empty angle.")
    sign = -1.0 if s.startswith("-") else 1.0
    s = s.lstrip("+-")
    for ch in "hdms:'\"":
        s = s.replace(ch, " ")
    parts = [abs(float(p)) for p in s.split()]
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"Cannot parse angle {value!r}.")
    parts += [0.0] * (3 - len(parts))
    deg = sign * (parts[0] + parts[1] / 60.0 + parts[2] / 3600.0)
    return 15.0 * deg if hours else deg


@dataclass
class Catalogue:
    """A catalogue of targets, with their coordinates held as one (vector) `SkyCoord`."""

    names: list[str]
    coords: SkyCoord
    kinds: list[str]

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int) -> Target:
        return Target(name=self.names[i], coord=cast(SkyCoord, self.coords[i]), kind=self.kinds[i])

    @classmethod
    def from_targets(cls, targets: list[Target]) -> Catalogue:
        """Create a catalogue from a list of targets."""
        coords = (
            SkyCoord([t.coord.icrs for t in targets]) if targets else SkyCoord([], [], unit="deg")
        )
        return cls([t.name for t in targets], coords, [t.kind for t in targets])


def read_catalogue(path: str | Path) -> Catalogue:
    """
    Read a target catalogue.

    The format is that of SPOTLIGHT's ``frb_psr_rat_mag_list.csv``: comma-separated
    ``name, RA (hh:mm:ss), Dec (dd:mm:ss), epoch, type``, with blank lines and lines starting
    with ``#`` ignored. A numeric epoch (e.g. 2000) is taken as an FK5 equinox. Coordinates are
    stored in ICRS.
    """
    rows = []
    with open(path, newline="") as f:
        lines = (line for line in f if line.strip() and not line.lstrip().startswith("#"))
        for row in csv.reader(lines):
            if len(row) < 5:
                continue
            name, ra, dec, epoch, kind = (cell.strip() for cell in row[:5])
            try:
                equinox = float(epoch.lstrip("jJ"))
                rows.append((name, sexagesimal(ra, hours=True), sexagesimal(dec), equinox, kind))
            except ValueError:
                warnings.warn(f"Skipping catalogue row with bad values: {row}", stacklevel=2)
    if not rows:
        return Catalogue([], SkyCoord([], [], unit="deg"), [])
    names, ras, decs, epochs, kinds = (list(col) for col in zip(*rows, strict=True))
    ra, dec, eq = np.asarray(ras), np.asarray(decs), np.asarray(epochs)
    icrs_ra, icrs_dec = np.empty_like(ra), np.empty_like(dec)
    for epoch in np.unique(eq):
        sel = eq == epoch
        fk5 = SkyCoord(ra[sel], dec[sel], unit=u.deg, frame=FK5(equinox=Time(f"J{epoch:.1f}")))
        icrs_ra[sel], icrs_dec[sel] = np.rad2deg(np.atleast_2d(lonlat(fk5.icrs).T).T)
    return Catalogue(names, SkyCoord(icrs_ra, icrs_dec, unit=u.deg, frame="icrs"), kinds)


def infield_targets(
    beam: GMRTBeam,
    catalogue: Catalogue | list[Target],
    radius: float | None = None,
    maxtargets: int = MAXTARGETS,
    minsep: float | None = None,
) -> list[Target]:
    """
    Select the catalogued targets inside the primary beam, nearest first.

    Parameters
    ----------
    beam:
        The beam; its pointing and frame are used. Targets are returned in its frame (so,
        for TGC's apparent coordinates, precessed to date).
    catalogue:
        Targets, e.g. from `read_catalogue`.
    radius:
        Search radius, in degrees. Defaults to the primary beam's first null, ``1.22 λ/D``,
        as `refs/at/ang_cal.py` uses.
    maxtargets:
        At most this many targets are returned.
    minsep:
        Targets closer than this (arcsec) to the pointing centre, or to a nearer target, are
        dropped, since that beam already covers them. Defaults to half the beam's `size`.
    """
    if isinstance(catalogue, list):
        catalogue = Catalogue.from_targets(catalogue)
    if len(catalogue) == 0:
        return []
    radius = firstnull(beam.f0) if radius is None else radius
    minsep = 0.5 * beam.size * 3600 if minsep is None else minsep
    pointing = SkyCoord(beam.coords.transform_to("icrs"))
    seps = np.atleast_1d(catalogue.coords.separation(pointing).deg)
    near = np.flatnonzero(seps <= radius + 0.1)
    if near.size == 0:
        return []
    frame = beam.coords.frame.replicate_without_data()
    coords = SkyCoord(catalogue.coords[near].transform_to(frame))
    seps = np.atleast_1d(coords.separation(beam.coords).deg)
    kept: list[int] = []
    for i in np.argsort(seps, kind="stable"):
        if seps[i] > radius or len(kept) >= maxtargets:
            break
        if seps[i] * 3600 < minsep:
            continue
        if kept and np.min(coords[i].separation(coords[kept]).arcsec) < minsep:
            continue
        kept.append(int(i))
    return [
        Target(
            name=catalogue.names[near[i]],
            coord=cast(SkyCoord, coords[i]),
            kind=catalogue.kinds[near[i]],
            separation=float(seps[i]),
        )
        for i in kept
    ]


def nodeorder(n: int, nnodes: int = NNODES) -> np.ndarray:
    """
    Beam indices that deal positions 0, 1, 2, ... round-robin across `nnodes` nodes.

    Node k receives indices ``k·n/nnodes`` to ``(k+1)·n/nnodes − 1``. Position p goes to node
    ``p mod nnodes``, so the first `nnodes` positions (the pointing, targets and imaging
    beams) land on different nodes. This is `tile2spotlight.py`'s interleaving.
    """
    if n % nnodes:
        raise ValueError(f"The number of beams ({n}) must be a multiple of {nnodes}.")
    p = np.arange(n)
    return (p % nnodes) * (n // nnodes) + p // nnodes


def spotlight_beams(
    mosaics: GMRTMosaic | list[GMRTMosaic],
    mode: SpotlightMode = "commensal",
    targets: list[Target] | None = None,
    nnodes: int = NNODES,
    nimaging: int = NIMAGING,
) -> Table:
    """
    Arrange tiled beams for SPOTLIGHT's beamformer.

    - With several mosaics (e.g. tilings around separate sources), their beams are simply
      concatenated and numbered in order.
    - ``"targeted"`` mode deals the tiling's beams across the nodes, in tiling order.
    - ``"commensal"`` mode puts the pointing centre first, then the in-field `targets` (each
      replacing the tiling beam nearest to it), then `nimaging` beams spread across the field,
      then the rest; and deals them across the nodes, so that each node gets some of each.

    Returns a table of ``index`` (the beamformer's beam index), ``ra_rad``, ``dec_rad``,
    ``kind`` and ``name``, sorted by index.
    """
    if isinstance(mosaics, list) and len(mosaics) > 1:
        tables = [_beams(m, kind="tiling") for m in mosaics]
        out = Table(rows=[tuple(row) for t in tables for row in t], names=tables[0].colnames)
        out["index"] = np.arange(len(out))
        return out
    mosaic = mosaics[0] if isinstance(mosaics, list) else mosaics
    beams = _beams(mosaic, kind="tiling")
    if mode == "commensal":
        beams = _commensal(mosaic, beams, targets or [], nimaging)
    elif mode != "targeted":
        raise ValueError(f"Unknown SPOTLIGHT mode {mode!r}.")
    beams["index"] = nodeorder(len(beams), nnodes)
    beams.sort("index")
    return beams


def _beams(mosaic: GMRTMosaic, kind: str) -> Table:
    """A table of a mosaic's beams in tiling order."""
    X, Y = mosaic._grid()
    ra, dec = np.atleast_2d(lonlat(mosaic.coords).T).T
    return Table(
        {
            "index": np.zeros(len(X), dtype=int),
            "ra_rad": ra,
            "dec_rad": dec,
            "l": X,
            "m": Y,
            "kind": np.full(len(X), kind, dtype="U8"),
            "name": np.full(len(X), "", dtype="U32"),
        }
    )


def _commensal(mosaic: GMRTMosaic, beams: Table, targets: list[Target], nimaging: int) -> Table:
    """Order the beams for commensal mode (see `spotlight_beams`)."""
    tiled = cast(BeamEllipse, mosaic.tiled or mosaic.ellipse)
    L, M = np.asarray(beams["l"]), np.asarray(beams["m"])
    free = np.ones(len(beams), dtype=bool)
    first: list[Any] = []

    center = int(np.argmin(np.hypot(L, M)))
    if np.hypot(L[center], M[center]) < 1e-3 * tiled.b:
        ra, dec = lonlat(mosaic.beam.coords)
        first.append((0, float(ra), float(dec), 0.0, 0.0, "pointing", "pointing"))
        free[center] = False
    else:
        warnings.warn("No beam is on the pointing centre; tile with recenter=True.", stacklevel=3)

    for target in targets[: max(0, int(free.sum()) - 1)]:
        lt, mt = sky2lm(mosaic.beam.coords, target.coord)
        dist = np.where(free, np.hypot(L - lt, M - mt), np.inf)
        nearest = int(np.argmin(dist))
        free[nearest] = False
        ra, dec = lonlat(target.coord)
        first.append((0, float(ra), float(dec), float(lt), float(mt), "target", target.name[:32]))

    rest = np.flatnonzero(free)
    # NOTE: Spread the imaging beams over the field by taking every k-th beam in raster
    # (column-major) order, as tile2spotlight.py does with its raster-ordered tiling.
    raster = rest[np.lexsort((M[rest], L[rest]))]
    nimg = min(nimaging, len(raster))
    pick = np.unique(np.round(np.linspace(0, len(raster) - 1, nimg)).astype(int)) if nimg else []
    imaging = raster[pick]
    others = np.setdiff1d(rest, imaging, assume_unique=True)

    out = Table(rows=first, names=beams.colnames, dtype=[c.dtype for c in beams.columns.values()])
    img = beams[imaging]
    img["kind"] = "imaging"
    for part in (img, beams[others]):
        for row in part:
            out.add_row(tuple(row))
    return out


def write_spotlight(fn: str | Path, beams: Table) -> None:
    """
    Write a beam table from `spotlight_beams` as the beamformer's ``ra-dec_centers.txt``.

    Each line is ``Dec_rad<TAB>RA_rad<TAB>index``, sorted by index.
    """
    beams = beams.copy()
    beams.sort("index")
    lines = [
        f"{float(row['dec_rad'])!r}\t{float(row['ra_rad'])!r}\t{int(row['index'])}" for row in beams
    ]
    Path(fn).write_text("\n".join(lines) + "\n")


@dataclass
class AutoTile:
    """The result of `autotile`."""

    beam: GMRTBeam
    candidates: dict[str, GMRTMosaic]
    selected: str
    hwhm: float
    targets: list[Target] = field(default_factory=list)
    beams: Table | None = None
    log: list[str] = field(default_factory=list)

    @property
    def mosaic(self) -> GMRTMosaic:
        """The selected tiling."""
        return self.candidates[self.selected]

    def write(self, outdir: str | Path, stem: str = "auto_tile") -> dict[str, Path]:
        """
        Write the outputs to `outdir`: the beam file (``ra-dec_centers.txt``), the run as
        JSON, the beam table (ECSV), the in-field targets, and the log. Returns the paths.
        """
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        paths = {
            "beams": outdir / "ra-dec_centers.txt",
            "run": outdir / f"{stem}.json",
            "table": outdir / f"{stem}.ecsv",
            "targets": outdir / f"{stem}-targets.txt",
            "log": outdir / f"{stem}.log",
        }
        beams = cast(Table, self.beams)
        write_spotlight(paths["beams"], beams)
        run = self.mosaic.to_dict() | {"selected": self.selected, "hwhm": self.hwhm}
        paths["run"].write_text(json.dumps(run, indent=2))
        beams.write(paths["table"], overwrite=True)
        paths["targets"].write_text(
            "".join(
                f"{t.name}\t{float(lonlat(t.coord)[0])!r}\t{float(lonlat(t.coord)[1])!r}"
                f"\t{t.separation:.4f}\t{t.kind}\n"
                for t in self.targets
            )
        )
        paths["log"].write_text("\n".join(self.log) + "\n")
        return paths


def autotile(
    antmask: int,
    ra: float,
    dec: float,
    f0: float,
    unixtime: float,
    nbeams: int = NIMAGING,
    scanlen: float = 0.0,
    levels: tuple[float, ...] = (0.4, 0.5, 0.6),
    models: tuple[FitModel, ...] = ("gaussian", "elliptical"),
    catalogue: Catalogue | list[Target] | str | Path | None = None,
    mode: SpotlightMode = "commensal",
    outdir: str | Path | None = None,
    frame: Literal["icrs", "apparent"] = "apparent",
    maxratio: float = 2.5,
    nnodes: int = NNODES,
    **kwargs,
) -> AutoTile:
    """
    Unsupervised tiling for a SPOTLIGHT scan (the equivalent of `refs/at/auto_tile.py`).

    1. Compute the beam for the TGC inputs (`GMRTBeam.from_tgc`) at the middle of the scan.
    2. Fit it at each of `levels` with each of `models`, keeping only fits whose major axis is
       within `maxratio` of the (u, v) estimate. Gaussian fits are preferred, then isophote
       fits; if none is plausible, the (u, v) estimate is used.
    3. Tile `nbeams` beams for each fit, and select the tiling whose radius is closest to
       the primary beam's HWHM.
    4. In commensal mode, find in-field targets in `catalogue` and arrange the beams for the
       beamformer (`spotlight_beams`).
    5. If `outdir` is given, write the outputs there (`AutoTile.write`).

    Extra keyword arguments are passed to `GMRTBeam`.
    """
    log: list[str] = []
    beam = GMRTBeam.from_tgc(antmask, ra, dec, f0, unixtime, scanlen=scanlen, frame=frame, **kwargs)
    beam.compute()
    hwhm = beam.hwhm
    log.append(f"Antennas ({len(beam.gac)}): {','.join(beam.gac)}")
    log.append(f"Pointing: {beam.coords.to_string('hmsdms')} ({frame}), {f0} MHz")
    log.append(f"Scan mid-time: {beam.isot} UTC (start {unixtime}, length {scanlen} s)")
    log.append(f"Primary beam HWHM: {hwhm:.2f}'")

    uv = uvellipse(beam)
    fits: dict[str, BeamEllipse] = {}
    for model in models:
        for level in levels:
            fitter = BeamFitter(beam, model=model, fallback=False, maxratio=maxratio)
            try:
                fits[f"{model}-{level}"] = fitter.fit(isophot=level)
            except BeamFitError as err:
                log.append(f"Rejected {model} fit at {level}: {err}")
        if fits:
            break
    if not fits:
        log.append("No plausible fit; using the beam estimated from the (u, v) coverage.")
        fits["uv-0.5"] = uv

    candidates: dict[str, GMRTMosaic] = {}
    for key, ellipse in fits.items():
        mosaic = GMRTMosaic(nbeams=nbeams, beam=beam, ellipse=ellipse)
        mosaic.tile(recenter=True)
        candidates[key] = mosaic
        log.append(
            f"{key}: {ellipse.a:.2f}″ × {ellipse.b:.2f}″ PA {ellipse.pa_deg:.1f}°, "
            f"tiling covers {mosaic.radius / 60:.2f}'"
        )
    selected = min(candidates, key=lambda k: abs(candidates[k].radius / 60 / hwhm - 1))
    log.append(f"Selected tiling {selected}")

    targets: list[Target] = []
    if mode == "commensal" and catalogue is not None:
        if isinstance(catalogue, str | Path):
            catalogue = read_catalogue(catalogue)
        ellipse = cast(BeamEllipse, candidates[selected].ellipse)
        targets = infield_targets(beam, catalogue, minsep=0.5 * ellipse.a)
        log.append(f"In-field targets: {len(targets)}")
        log += [f"  {t.name} ({t.kind}) at {t.separation:.4f} deg" for t in targets]

    beams = spotlight_beams(candidates[selected], mode=mode, targets=targets, nnodes=nnodes)
    result = AutoTile(
        beam=beam,
        candidates=candidates,
        selected=selected,
        hwhm=hwhm,
        targets=targets,
        beams=beams,
        log=log,
    )
    if outdir is not None:
        result.write(outdir)
    return result
