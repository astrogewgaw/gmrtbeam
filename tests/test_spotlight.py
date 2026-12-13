"""Tests for the SPOTLIGHT integration."""

import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from gmrtbeam.core import GMRTBeam, lm2sky
from gmrtbeam.mosaic import GMRTMosaic
from gmrtbeam.spotlight import (
    Catalogue,
    Target,
    autotile,
    infield_targets,
    nodeorder,
    read_catalogue,
    sexagesimal,
    spotlight_beams,
    write_spotlight,
)

CATALOGUE = """\
# name, ra, dec, epoch, type
J1200+3000, 12:00:00.0, +30:00:00.0, 2000, Pulsar
FRB-A, 12:01:00.0, +30:10:00.0, 2000, CHIME-FRB

FRB-B, 12:01:00.5, +30:10:00.0, 2000, CHIME-FRB
FAR, 03:00:00.0, -30:00:00.0, 2000, Pulsar
BAD, 12:00:xx, +30:00:00, 2000, Pulsar
NEG, 12:00:30.0, -01:23:-0.0000, 2000, Pulsar
short, row
"""


@pytest.fixture
def catalogue(tmp_path):
    path = tmp_path / "targets.csv"
    path.write_text(CATALOGUE)
    with pytest.warns(UserWarning, match="BAD"):
        return read_catalogue(path)


def test_sexagesimal():
    assert sexagesimal("12:30:00", hours=True) == pytest.approx(187.5)
    assert sexagesimal("12h30m") == pytest.approx(12.5)
    assert sexagesimal("-00:30:00") == pytest.approx(-0.5)
    assert sexagesimal("-01:23:-0.0000") == pytest.approx(-(1 + 23 / 60))
    assert sexagesimal("+45 30 30.01") == pytest.approx(45 + 30 / 60 + 30.01 / 3600)
    with pytest.raises(ValueError):
        sexagesimal("")


def test_read_catalogue(catalogue):
    assert catalogue.names == ["J1200+3000", "FRB-A", "FRB-B", "FAR", "NEG"]
    assert catalogue[0].kind == "Pulsar"
    assert catalogue[0].coord.ra.deg == pytest.approx(180.0, abs=1e-5)


def test_infield_targets(catalogue, beam):
    targets = infield_targets(beam, catalogue)
    names = [t.name for t in targets]
    # NOTE: The pulsar on the pointing centre is covered by the pointing beam; FRB-B is
    # within half a beam of FRB-A; FAR and NEG are outside the primary beam.
    assert names == ["FRB-A"]
    # NOTE: 1 min of RA at +30° (13') and 10' in Dec.
    assert targets[0].separation == pytest.approx(
        np.hypot(15 * np.cos(np.deg2rad(30)), 10) / 60, abs=0.01
    )
    assert len(infield_targets(beam, catalogue, minsep=0.0)) == 3
    assert infield_targets(beam, catalogue, maxtargets=0) == []
    assert infield_targets(beam, Catalogue.from_targets([])) == []


def test_infield_targets_in_apparent_frame(catalogue, beam):
    apparent = GMRTBeam(
        f0=beam.f0, rastr=beam.rastr, decstr=beam.decstr, obstime=beam.time, frame="apparent"
    )
    targets = infield_targets(apparent, catalogue, minsep=0.0)
    assert targets[0].coord.frame.name == "tete"
    # NOTE: The J2000 pulsar at "12h +30d" is ~0.3° away from the same numbers of date.
    assert targets[0].name == "J1200+3000" or targets[0].separation > 0.1


@pytest.mark.parametrize("n", [16, 160, 320, 640])
def test_nodeorder(n):
    idx = nodeorder(n)
    assert sorted(idx) == list(range(n))
    per = n // 16
    # NOTE: The first 16 positions land on 16 different nodes.
    assert sorted(idx[:16] // per) == list(range(16))
    assert idx[0] == 0 and idx[1] == per
    with pytest.raises(ValueError):
        nodeorder(n + 1)


@pytest.fixture
def mosaic(beam):
    m = GMRTMosaic(nbeams=320, beam=beam)
    m.tile()
    return m


def test_targeted_order(mosaic):
    beams = spotlight_beams(mosaic, mode="targeted")
    assert list(beams["index"]) == list(range(320))
    assert set(beams["kind"]) == {"tiling"}
    first = beams[beams["index"] == 0][0]
    assert first["l"] == 0.0 and first["m"] == 0.0


def test_commensal_order(mosaic):
    X, Y = mosaic.grid
    coords = lm2sky(
        mosaic.beam.coords, np.array([X[50] + 1.0, X[90] - 2.0]), np.array([Y[50], Y[90]])
    )
    targets = [Target("T1", coords[0], "Pulsar"), Target("T2", coords[1], "FRB")]
    beams = spotlight_beams(mosaic, mode="commensal", targets=targets)
    assert len(beams) == 320 and sorted(beams["index"]) == list(range(320))
    per = 320 // 16
    kinds = {int(i): k for i, k in zip(beams["index"], beams["kind"], strict=True)}
    assert kinds[0] == "pointing"
    assert kinds[per] == "target" and kinds[2 * per] == "target"
    assert kinds[3 * per] == "imaging"
    assert sum(k == "imaging" for k in kinds.values()) == 160
    # NOTE: Each target replaced the tiling beam nearest to it.
    left = {(round(a, 6), round(b, 6)) for a, b in zip(beams["l"], beams["m"], strict=True)}
    assert (round(X[50], 6), round(Y[50], 6)) not in left
    assert (round(X[90], 6), round(Y[90], 6)) not in left
    # NOTE: The imaging beams cover the whole field.
    img = beams[beams["kind"] == "imaging"]
    assert np.hypot(img["l"], img["m"]).max() > 0.8 * mosaic.radius


def test_multiple_tilings(mosaic, beam):
    other = GMRTMosaic(nbeams=16, beam=beam)
    other.tile()
    beams = spotlight_beams([mosaic, other])
    assert len(beams) == 336 and list(beams["index"]) == list(range(336))


def test_write_spotlight(tmp_path, mosaic):
    beams = spotlight_beams(mosaic, mode="targeted")
    write_spotlight(tmp_path / "ra-dec_centers.txt", beams)
    lines = (tmp_path / "ra-dec_centers.txt").read_text().splitlines()
    assert len(lines) == 320
    dec, ra, _ = lines[0].split("\t")
    assert float(dec) == pytest.approx(mosaic.beam.decrad)
    assert float(ra) == pytest.approx(mosaic.beam.rarad)
    assert [int(line.split("\t")[2]) for line in lines] == list(range(320))


def test_autotile(tmp_path, catalogue):
    pulsar = catalogue[0].coord
    result = autotile(
        antmask=17334271,
        ra=float(pulsar.ra.rad),
        dec=float(pulsar.dec.rad),
        f0=650.0,
        unixtime=1735693200.0,
        nbeams=160,
        scanlen=600,
        catalogue=catalogue,
        frame="icrs",
        outdir=tmp_path,
    )
    assert result.selected in result.candidates
    radii = {k: m.radius / 60 for k, m in result.candidates.items()}
    assert abs(radii[result.selected] / result.hwhm - 1) == min(
        abs(r / result.hwhm - 1) for r in radii.values()
    )
    assert len(result.beams) == 160
    assert [t.name for t in result.targets] == ["FRB-A"]
    assert (tmp_path / "ra-dec_centers.txt").exists()
    assert (tmp_path / "auto_tile.log").read_text().startswith("Antennas (17)")
    saved = GMRTMosaic.load(tmp_path / "auto_tile.json")
    assert len(saved.grid[0]) == 160


def test_autotile_falls_back_to_uv(monkeypatch):
    from gmrtbeam import spotlight
    from gmrtbeam.fit import BeamFitError

    def fail(self, **kwargs):
        raise BeamFitError("forced failure")

    monkeypatch.setattr(spotlight.BeamFitter, "fit", fail)
    result = autotile(17334271, 3.14, 0.5, 650.0, 1735693200.0, nbeams=16, mode="targeted")
    assert result.selected == "uv-0.5"
    assert any("forced failure" in line for line in result.log)
    _ = SkyCoord  # keep the import for readability of the fixtures above
