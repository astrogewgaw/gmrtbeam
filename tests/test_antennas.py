"""Tests for antenna selection."""

import pytest

from gmrtbeam.core import (
    GMRTANTNAMES,
    GMRTMASKORDER,
    GMRTNUMANT,
    GMRTBeam,
    ants2mask,
    mask2ants,
)


def test_default_is_the_30_real_antennas(fullbeam):
    assert GMRTNUMANT == 30
    assert fullbeam.gac == list(GMRTANTNAMES)
    assert "C07" not in fullbeam.gac and "S05" not in fullbeam.gac


@pytest.mark.parametrize("name", ["C07", "S05", "C07X", "S05X"])
def test_placeholders_are_rejected(name):
    with pytest.raises(ValueError, match="placeholder"):
        GMRTBeam(f0=650.0, rastr="12h", decstr="30d", obstime=0.0, gac=["C00", name])


def test_unknown_antennas_are_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        GMRTBeam(f0=650.0, rastr="12h", decstr="30d", obstime=0.0, gac=["C00", "X99"])


def test_duplicates_are_removed():
    with pytest.warns(UserWarning, match="Duplicate"):
        beam = GMRTBeam(f0=650.0, rastr="12h", decstr="30d", obstime=0.0, gac=["C00", "C01", "C00"])
    assert beam.gac == ["C00", "C01"]


def test_default_gac_is_not_shared(fullbeam):
    fullbeam.gac.append("C00")
    assert GMRTANTNAMES.count("C00") == 1
    other = GMRTBeam(f0=650.0, rastr="12h", decstr="30d", obstime=0.0)
    assert len(other.gac) == 30


def test_mask_roundtrip():
    # NOTE: 17334271 is auto_tile.py's default: the central square and first arm antennas.
    names = mask2ants(17334271)
    assert names == [
        "C00", "C01", "C02", "C03", "C04", "C05", "C06", "C08", "C09",
        "C10", "C11", "C12", "C13", "C14", "E02", "S01", "W01",
    ]  # fmt: skip
    assert ants2mask(names) == 17334271
    assert mask2ants(1073741823) == list(GMRTANTNAMES)
    assert mask2ants(0xFFFFFFFF) == list(GMRTANTNAMES)
    assert GMRTMASKORDER[30:] == ("C07X", "S05X")


def test_changing_inputs_invalidates_caches(beam):
    beam.compute()
    size, npix = beam.size, beam.npix
    beam.f0 = 2 * beam.f0
    assert beam.data is None
    assert beam.size == pytest.approx(size / 2, rel=1e-9)
    assert beam.npix == npix
    beam.gac = ["C00", "C01", "C02"]
    assert beam.uvw.shape == (3, 3)
    with pytest.raises(ValueError):
        beam.gac = ["C00", "C07"]


def test_public_api():
    import gmrtbeam

    assert gmrtbeam.GMRTBeam is GMRTBeam
    assert set(gmrtbeam.__all__) <= set(dir(gmrtbeam))
    assert isinstance(gmrtbeam.__version__, str)
