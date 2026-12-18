"""Tests for time handling."""

import os
import time
from datetime import datetime, timezone

import pytest
from astropy.time import Time

from gmrtbeam.core import IST, GMRTBeam, parsetime


@pytest.fixture
def utc_machine():
    """Pretend the machine's timezone is UTC."""
    old = os.environ.get("TZ")
    os.environ["TZ"] = "UTC"
    time.tzset()
    yield
    if old is None:
        del os.environ["TZ"]
    else:
        os.environ["TZ"] = old
    time.tzset()


def test_ist_to_utc_independent_of_machine_tz(utc_machine):
    beam = GMRTBeam(f0=650.0, rastr="12h", decstr="30d", datestr="01/01/25", timestr="12:00:00")
    assert beam.time.utc.isot.startswith("2025-01-01T06:30:00")
    assert beam.ist.hour == 12 and beam.ist.utcoffset().total_seconds() == 5.5 * 3600
    assert beam.utc.hour == 6 and beam.utc.minute == 30


def test_dashed_dates_are_accepted():
    assert parsetime(datestr="01-01-25", timestr="12:00:00").utc.isot.startswith("2025-01-01T06:30")


@pytest.mark.parametrize(
    "obstime",
    [
        1735713000.0,
        1735713000,
        datetime(2025, 1, 1, 12, 0, 0),
        datetime(2025, 1, 1, 12, 0, 0, tzinfo=IST),
        datetime(2025, 1, 1, 6, 30, 0, tzinfo=timezone.utc),
        Time("2025-01-01T06:30:00", scale="utc"),
        "2025-01-01T06:30:00",
    ],
)
def test_obstime_inputs(obstime):
    assert abs((parsetime(obstime) - Time("2025-01-01T06:30:00", scale="utc")).sec) < 1e-3


def test_time_is_required():
    with pytest.raises(ValueError):
        GMRTBeam(f0=650.0, rastr="12h", decstr="30d")


def test_hour_angle_matches_apparent_sidereal_time():
    beam = GMRTBeam(f0=650.0, rastr="12h", decstr="30d", obstime="2025-01-01T06:30:00")
    # NOTE: The full chain precesses the pointing to date, so HA differs from LST − RA(J2000)
    # by the precession in RA (about 0.3° in 2025), and not by hours.
    import numpy as np

    diff = np.rad2deg(np.angle(np.exp(1j * (beam.lst - beam.rarad - beam.ha))))
    assert 0.05 < abs(diff) < 1.0


def test_averaging_samples_are_centred():
    beam = GMRTBeam(
        f0=650.0, rastr="12h", decstr="30d", obstime=1735713000.0, duration=600, ntime=4
    )
    offsets = (beam.times - beam.time).sec
    assert offsets.tolist() == pytest.approx([-225.0, -75.0, 75.0, 225.0])
    beam = GMRTBeam(
        f0=650.0, rastr="12h", decstr="30d", obstime=1735713000.0, bandwidth=200, nchan=4
    )
    assert beam.freqs.tolist() == pytest.approx([575.0, 625.0, 675.0, 725.0])
