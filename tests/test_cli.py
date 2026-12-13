"""Tests for the command line."""

import pytest

from gmrtbeam.cli import main, parse_region
from gmrtbeam.mosaic import Circle, Ellipse, Hexagon

BEAM = ["-f", "650", "-r", "12h", "-d", "30d", "-D", "01/01/25", "-T", "06:00:00", "-m", "17334271"]


def test_beam(tmp_path, capsys):
    assert main(["beam", *BEAM, "--fits", str(tmp_path / "b.fits")]) == 0
    assert "Primary beam HWHM" in capsys.readouterr().out
    assert (tmp_path / "b.fits").exists()


def test_fit(capsys):
    assert main(["fit", *BEAM, "--model", "moments", "-l", "0.5", "0.6"]) == 0
    out = capsys.readouterr().out
    assert "0.50" in out and "0.60" in out


def test_tile(tmp_path):
    out = tmp_path / "run.json"
    spot = tmp_path / "ra-dec_centers.txt"
    args = ["tile", *BEAM, "-n", "32", "-o", str(out), "--spotlight", str(spot)]
    assert (
        main(
            [
                *args,
                "--ds9",
                str(tmp_path / "t.reg"),
                "--table",
                str(tmp_path / "t.ecsv"),
                "--crtf",
                str(tmp_path / "t.crtf"),
            ]
        )
        == 0
    )
    assert out.exists() and len(spot.read_text().splitlines()) == 32


def test_tile_radians_andparse_region(tmp_path):
    args = ["tile", "-f", "650", "-r", "3.14159", "-d", "0.5", "--rad", "-t", "1735693200"]
    assert main([*args, "-n", "16", "--region", "hexagon:1:30", "--no-recenter"]) == 0


def test_auto(tmp_path):
    args = ["auto", "-r", "3.14159", "-d", "0.5", "-f", "650", "-t", "1735693200", "-n", "16"]
    assert main([*args, "--mode", "targeted", "-o", str(tmp_path)]) == 0
    assert len((tmp_path / "ra-dec_centers.txt").read_text().splitlines()) == 16


def test_regions():
    assert parse_region(None) is None
    assert parse_region("circle:5") == Circle(5.0)
    assert isinstance(parse_region("hexagon"), Hexagon)
    assert parse_region("ellipse:2:0.5") == Ellipse(2.0, 0.5, 0.0)
    with pytest.raises(ValueError):
        parse_region("blob")
