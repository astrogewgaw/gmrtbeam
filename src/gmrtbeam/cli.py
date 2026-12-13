"""
Command-line interface: ``gmrtbeam beam|fit|tile|auto``.

Run ``gmrtbeam <command> --help`` for the options of each command.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import astropy.units as u
from cyclopts import App, Group, Parameter
from rich.console import Console
from rich.table import Table as RichTable

from gmrtbeam import __version__
from gmrtbeam.core import BeamMode, GMRTBeam, mask2ants
from gmrtbeam.fit import BeamFitter, FitModel
from gmrtbeam.mosaic import Circle, Ellipse, GMRTMosaic, Hexagon, Region, TileMode

console = Console()

app = App(
    name="gmrtbeam",
    help="Simulate, fit and tile the tied-array beams of the GMRT.",
    version=__version__,
)

BEAM = Group("Beam", sort_key=0)
OUTPUT = Group("Output", sort_key=2)


@Parameter(name="*", group=BEAM)
@dataclass
class BeamOptions:
    """Options that define a beam."""

    freq: Annotated[float, Parameter(name=["--freq", "-f"])]
    """Frequency (MHz)."""

    ra: Annotated[str, Parameter(name=["--ra", "-r"], allow_leading_hyphen=True)]
    """RA, e.g. 12h30m00s (or radians, with --rad)."""

    dec: Annotated[str, Parameter(name=["--dec", "-d"], allow_leading_hyphen=True)]
    """Dec, e.g. -10d00m00s (or radians, with --rad)."""

    rad: bool = False
    """RA and Dec are in radians."""

    date: Annotated[str | None, Parameter(name=["--date", "-D"])] = None
    """IST date, dd/mm/yy."""

    time: Annotated[str | None, Parameter(name=["--time", "-T"])] = None
    """IST time, HH:MM:SS."""

    obstime: Annotated[str | None, Parameter(name=["--obstime", "-t"])] = None
    """Time: a Unix timestamp, or an ISO time in UTC."""

    antennas: Annotated[str | None, Parameter(name=["--antennas", "-a"])] = None
    """Comma-separated antennas (default: all 30)."""

    antmask: Annotated[int | None, Parameter(name=["--antmask", "-m"])] = None
    """TGC 32-bit antenna mask."""

    mode: Literal["PC", "PA", "IA"] = "PC"
    """Beam mode."""

    frame: Literal["icrs", "apparent"] = "icrs"
    """Frame of the pointing coordinates."""

    bandwidth: float = 0.0
    """Average over this bandwidth (MHz)."""

    nchan: int = 1
    """Number of channels to average over."""

    duration: float = 0.0
    """Average over this duration (s)."""

    ntime: int = 1
    """Number of snapshots to average over."""

    pbcorr: bool = False
    """Multiply by the primary beam."""

    def build(self) -> GMRTBeam:
        """Build the beam."""
        if self.antmask is not None and self.antennas:
            raise ValueError("Give either --antennas or --antmask, not both.")
        kwargs = {}
        if self.antmask is not None:
            kwargs["gac"] = mask2ants(self.antmask)
        elif self.antennas:
            kwargs["gac"] = [a.strip() for a in self.antennas.split(",") if a.strip()]
        obstime: float | str | None = self.obstime
        if self.obstime is not None:
            try:
                obstime = float(self.obstime)
            except ValueError:
                obstime = self.obstime
        if self.rad:
            ra, dec = float(self.ra) * u.rad, float(self.dec) * u.rad
        else:
            ra, dec = self.ra, self.dec
        return GMRTBeam(
            f0=self.freq,
            rastr=ra,
            decstr=dec,
            datestr=self.date,
            timestr=self.time,
            obstime=obstime,
            mode=BeamMode[self.mode],
            frame=self.frame,
            bandwidth=self.bandwidth,
            nchan=self.nchan,
            duration=self.duration,
            ntime=self.ntime,
            pbcorr=self.pbcorr,
            **kwargs,
        )


def parse_region(spec: str | None) -> Region | None:
    """Parse a region: circle[:R], hexagon[:R[:PA]] or ellipse:R:ratio[:PA] (arcsec, deg)."""
    if spec is None:
        return None
    kind, *vals = spec.split(":")
    nums = [float(v) for v in vals]
    match kind:
        case "circle":
            return Circle(*(nums or [1.0]))
        case "hexagon":
            size = nums[0] if nums else 1.0
            theta = float(u.deg.to(u.rad, nums[1])) if len(nums) > 1 else 0.0
            return Hexagon(size=size, theta=theta)
        case "ellipse":
            theta = float(u.deg.to(u.rad, nums[2])) if len(nums) > 2 else 0.0
            return Ellipse(semimajor=nums[0], ratio=nums[1], theta=theta)
    raise ValueError(f"Unknown region {spec!r}.")


@app.command
def beam(
    opts: BeamOptions,
    *,
    fits: Annotated[Path | None, Parameter(group=OUTPUT)] = None,
    plot: Annotated[Path | None, Parameter(group=OUTPUT)] = None,
) -> int:
    """
    Compute a beam.

    Parameters
    ----------
    fits:
        Write the beam to this FITS file.
    plot:
        Save a plot of the beam to this file.
    """
    gbeam = opts.build()
    gbeam.compute()
    table = RichTable(title="GMRT beam", show_header=False)
    for key, value in (
        ("Antennas", f"{len(gbeam.gac)}: {','.join(gbeam.gac)}"),
        ("Pointing", f"{gbeam.coords.to_string('hmsdms')} ({gbeam.frame})"),
        ("Time (UTC)", gbeam.isot),
        ("Hour angle", f"{float(u.rad.to(u.hourangle, gbeam.ha)):.3f} h"),
        ("Frequency", f"{gbeam.f0} MHz"),
        ("Beam size (1/B_max)", f'{gbeam.size * 3600:.2f}"'),
        ("Grid", f'{gbeam.npix} px of {gbeam.cellsize * 3600:.3f}"'),
        ("Primary beam HWHM", f"{gbeam.hwhm:.2f}'"),
    ):
        table.add_row(key, value)
    console.print(table)
    if fits:
        gbeam.to_fits(fits)
    if plot:
        gbeam.plot(show=False, save=str(plot))
    return 0


@app.command
def fit(
    opts: BeamOptions,
    *,
    model: FitModel = "elliptical",
    levels: Annotated[list[float], Parameter(name=["--levels", "-l"], consume_multiple=True)] = [  # noqa: B006
        0.4,
        0.5,
        0.6,
    ],
    zoom: bool = False,
    strict: bool = False,
) -> int:
    """
    Fit the beam at one or more levels.

    Parameters
    ----------
    model:
        The fitting model.
    levels:
        The power levels at which to fit.
    zoom:
        Refine the fit on a finer grid.
    strict:
        Fail instead of falling back to the (u, v) estimate.
    """
    gbeam = opts.build()
    gbeam.compute()
    table = RichTable(title=f"Beam fits ({model})")
    for col in ("Level", "Model used", 'Major (")', 'Minor (")', "PA (deg)"):
        table.add_column(col)
    for level in levels:
        fitter = BeamFitter(gbeam, model=model, fallback=not strict)
        e = fitter.fit(isophot=level, zoom=zoom)
        table.add_row(
            f"{level:.2f}", str(fitter.used), f"{e.a:.2f}", f"{e.b:.2f}", f"{e.pa_deg:.1f}"
        )
    console.print(table)
    return 0


@app.command
def tile(
    opts: BeamOptions,
    *,
    nbeams: Annotated[int, Parameter(name=["--nbeams", "-n"])] = 160,
    model: FitModel = "elliptical",
    level: Annotated[float, Parameter(name=["--level", "-l"])] = 0.5,
    region: str | None = None,
    tilemode: TileMode = "size",
    recenter: bool = True,
    out: Annotated[Path | None, Parameter(name=["--out", "-o"], group=OUTPUT)] = None,
    table: Annotated[Path | None, Parameter(group=OUTPUT)] = None,
    fits: Annotated[Path | None, Parameter(group=OUTPUT)] = None,
    ds9: Annotated[Path | None, Parameter(group=OUTPUT)] = None,
    crtf: Annotated[Path | None, Parameter(group=OUTPUT)] = None,
    plot: Annotated[Path | None, Parameter(group=OUTPUT)] = None,
    spotlight: Annotated[Path | None, Parameter(group=OUTPUT)] = None,
) -> int:
    """
    Tile beams.

    Parameters
    ----------
    nbeams:
        Number of beams.
    model:
        The fitting model.
    level:
        The level at which neighbouring beams touch.
    region:
        Region: circle[:R], hexagon[:R[:PA]] or ellipse:R:ratio[:PA] (R in arcsec, PA in deg).
    tilemode:
        Tiling mode.
    recenter:
        Put a beam on the phase centre.
    out:
        Save the run as JSON.
    table:
        Write the beam centres as a table (e.g. .ecsv, .csv).
    fits:
        Write the coverage map and the beam table to FITS.
    ds9:
        Write DS9 regions (ICRS).
    crtf:
        Write CASA (CRTF) regions (ICRS).
    plot:
        Save a plot of the tiling.
    spotlight:
        Write a SPOTLIGHT ra-dec_centers.txt.
    """
    gbeam = opts.build()
    gbeam.compute()
    fitter = BeamFitter(gbeam, model=model)
    fitter.fit(isophot=level)
    mosaic = GMRTMosaic(nbeams=nbeams, beam=gbeam, fitter=fitter, ellipse=fitter.contour)
    mosaic.tile(region=parse_region(region), mode=tilemode, recenter=recenter)
    e = mosaic.tiled or mosaic.ellipse
    assert e is not None
    console.print(
        f"Tiled [bold]{len(mosaic._grid()[0])}[/] beams of {e.a:.2f}″ × {e.b:.2f}″ "
        f"(PA {e.pa_deg:.1f}°): radius {mosaic.radius / 60:.2f}', filling factor "
        f"{mosaic.farea:.3f}."
    )
    if out:
        mosaic.save(out)
    if table:
        mosaic.table().write(table, overwrite=True)
    if fits:
        mosaic.to_fits(fits)
    if ds9:
        mosaic.to_ds9(ds9)
    if crtf:
        mosaic.to_crtf(crtf)
    if plot:
        mosaic.plot(show=False, save=str(plot))
    if spotlight:
        from gmrtbeam.spotlight import spotlight_beams, write_spotlight

        write_spotlight(spotlight, spotlight_beams(mosaic, mode="targeted"))
    return 0


@app.command
def auto(
    *,
    ra: Annotated[float, Parameter(name=["--ra", "-r"], allow_leading_hyphen=True)],
    dec: Annotated[float, Parameter(name=["--dec", "-d"], allow_leading_hyphen=True)],
    time: Annotated[float, Parameter(name=["--time", "-t"])],
    antmask: Annotated[int, Parameter(name=["--antmask", "-a"])] = 17334271,
    freq: Annotated[float, Parameter(name=["--freq", "-f"])] = 700.0,
    scanlen: Annotated[float, Parameter(name=["--scanlen", "-s"])] = 0.0,
    nbeams: Annotated[int, Parameter(name=["--nbeams", "-n"])] = 160,
    levels: Annotated[list[float], Parameter(name=["--levels", "-l"], consume_multiple=True)] = [  # noqa: B006
        0.4,
        0.5,
        0.6,
    ],
    catalogue: Annotated[Path | None, Parameter(name=["--catalogue", "-c"])] = None,
    mode: Literal["commensal", "targeted"] = "commensal",
    frame: Literal["icrs", "apparent"] = "apparent",
    outdir: Annotated[Path | None, Parameter(name=["--outdir", "-o"], group=OUTPUT)] = None,
    plot: Annotated[Path | None, Parameter(group=OUTPUT)] = None,
) -> int:
    """
    Unsupervised tiling for a SPOTLIGHT scan, from TGC's inputs.

    Parameters
    ----------
    ra:
        RA of the pointing (radians).
    dec:
        Dec of the pointing (radians).
    time:
        Scan start (Unix time).
    antmask:
        TGC 32-bit antenna mask.
    freq:
        Frequency (MHz).
    scanlen:
        Scan length (s). The beam is computed at the middle of the scan.
    nbeams:
        Number of beams.
    levels:
        The power levels to try.
    catalogue:
        Target catalogue (CSV), for commensal mode.
    mode:
        SPOTLIGHT observing mode.
    frame:
        Frame of the pointing coordinates.
    outdir:
        Write the outputs to this directory.
    plot:
        Save a plot of the selected tiling.
    """
    from astropy.coordinates import SkyCoord

    from gmrtbeam.spotlight import autotile

    result = autotile(
        antmask=antmask,
        ra=ra,
        dec=dec,
        f0=freq,
        unixtime=time,
        nbeams=nbeams,
        scanlen=scanlen,
        levels=tuple(levels),
        catalogue=catalogue,
        mode=mode,
        outdir=outdir,
        frame=frame,
    )
    for line in result.log:
        console.print(line, markup=False, highlight=False)
    if plot:
        targets = SkyCoord([t.coord for t in result.targets]) if result.targets else None
        result.mosaic.plot(show=False, save=str(plot), targets=targets)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line, returning the exit code."""
    result = app(argv, result_action="return_value", exit_on_error=False)
    return int(result or 0)


if __name__ == "__main__":
    sys.exit(main())
