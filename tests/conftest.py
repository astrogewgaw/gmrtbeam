"""Shared fixtures for the gmrtbeam tests."""

import warnings

import matplotlib
import pytest

from gmrtbeam.core import GMRTBeam

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message=".*datfix.*")

# NOTE: The central square plus the first arm antennas, as SPOTLIGHT often uses.
CSQ_ARM1 = [
    "C00", "C01", "C02", "C03", "C04", "C05", "C06", "C08", "C09",
    "C10", "C11", "C12", "C13", "C14", "E02", "S01", "W01",
]  # fmt: skip


@pytest.fixture
def beam() -> GMRTBeam:
    """A 17-antenna beam that is quick to compute and well inside its field."""
    return GMRTBeam(
        f0=650.0,
        rastr="12h00m00s",
        decstr="30d00m00s",
        datestr="01/01/25",
        timestr="06:00:00",
        gac=list(CSQ_ARM1),
    )


@pytest.fixture
def fullbeam() -> GMRTBeam:
    """A beam using all 30 antennas."""
    return GMRTBeam(
        f0=650.0,
        rastr="12h00m00s",
        decstr="30d00m00s",
        datestr="01/01/25",
        timestr="12:00:00",
    )
