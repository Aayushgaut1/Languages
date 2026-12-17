"""
Shared mathematical, color, and system utility helpers for the galaxy heart engine.
"""

from __future__ import annotations

import importlib
from typing import Dict, Tuple


def clamp(value: float, low: float, high: float) -> float:
    """Restrict a number to the closed interval [low, high]."""
    return max(low, min(high, value))


def lerp(start: float, end: float, t: float) -> float:
    """Linearly interpolate between start and end using t in [0, 1]."""
    t_clamped = clamp(t, 0.0, 1.0)
    return start + (end - start) * t_clamped


def smoothstep(t: float) -> float:
    """Smooth Hermite interpolation from 0 to 1 with zero slope at endpoints."""
    x = clamp(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smootherstep(t: float) -> float:
    """Ken Perlin's 5th-order smooth curve with zero 1st & 2nd derivatives at ends."""
    x = clamp(t, 0.0, 1.0)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def ease_in_out_cubic(t: float) -> float:
    """Cubic ease-in-out curve for gentle acceleration and deceleration."""
    x = clamp(t, 0.0, 1.0)
    if x < 0.5:
        return 4.0 * x * x * x
    return 1.0 - pow(-2.0 * x + 2.0, 3) / 2.0


def ease_out_expo(t: float) -> float:
    """Exponential ease-out curve for soft, cinematic arrival."""
    x = clamp(t, 0.0, 1.0)
    return 1.0 if x >= 1.0 else 1.0 - pow(2.0, -10.0 * x)


def lerp_color(
    c1: Tuple[int, int, int],
    c2: Tuple[int, int, int],
    t: float,
) -> Tuple[int, int, int]:
    """Blend smoothly between two (R, G, B) colors."""
    u = clamp(t, 0.0, 1.0)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * u)),
        int(round(c1[1] + (c2[1] - c1[1]) * u)),
        int(round(c1[2] + (c2[2] - c1[2]) * u)),
    )


def verify_dependencies() -> Dict[str, str]:
    """
    Verify that all required third-party packages can be imported.

    Returns:
        Mapping of package label -> installed version string.

    Raises:
        RuntimeError: If any required dependency is missing.
    """
    modules = {
        "pygame": "pygame",
        "numpy": "numpy",
        "Pillow": "PIL",
        "OpenCV": "cv2",
        "SciPy": "scipy",
        "PyAV": "av",
        "arabic_reshaper": "arabic_reshaper",
        "python_bidi": "bidi",
    }
    versions: Dict[str, str] = {}
    missing = []

    for label, mod_name in modules.items():
        try:
            mod = importlib.import_module(mod_name)
            versions[label] = getattr(mod, "__version__", "installed")
        except ImportError:
            missing.append(label)

    if missing:
        raise RuntimeError(
            "Missing required Python packages: "
            + ", ".join(missing)
            + ". Run: pip install -r requirements.txt"
        )
    return versions
