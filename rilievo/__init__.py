"""RilievoApp - dalla nuvola di punti a piante, sezioni, prospetti (DXF) e modello IFC."""
import os as _os

try:
    with open(_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "VERSION")) as _f:
        __version__ = _f.read().strip()
except OSError:
    __version__ = "0"
