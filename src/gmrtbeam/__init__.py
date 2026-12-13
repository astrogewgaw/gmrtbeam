"""
Simulate the tied-array beams of the GMRT and tile a field of view with them.

The main classes are re-exported here::

    from gmrtbeam import GMRTBeam, BeamMode, BeamFitter, GMRTMosaic
"""

from gmrtbeam.core import BeamMode, GMRTBeam
from gmrtbeam.fit import BeamEllipse, BeamFitError, BeamFitter
from gmrtbeam.mosaic import Annulus, Circle, Ellipse, GMRTMosaic, Hexagon, Polygon

try:
    from gmrtbeam._version import __version__
except ImportError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "Annulus",
    "BeamEllipse",
    "BeamFitError",
    "BeamFitter",
    "BeamMode",
    "Circle",
    "Ellipse",
    "GMRTBeam",
    "GMRTMosaic",
    "Hexagon",
    "Polygon",
    "__version__",
]
