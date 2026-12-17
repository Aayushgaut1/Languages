"""
Central configuration and personalization settings for
"22,000 Ways to Say I Love You".

Edit the PERSONALIZATION section below to customize the recipient's name,
ending message, colors, particle count, heart size, speed, or audio behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

# =============================================================================
# PATHS
# =============================================================================

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
ASSETS_DIR: Path = BASE_DIR / "assets"
FONTS_DIR: Path = ASSETS_DIR / "fonts"
AUDIO_DIR: Path = ASSETS_DIR / "audio"
TEXTURES_DIR: Path = ASSETS_DIR / "textures"
OUTPUT_DIR: Path = BASE_DIR / "output"
SCREENSHOTS_DIR: Path = OUTPUT_DIR / "screenshots"
VIDEOS_DIR: Path = OUTPUT_DIR / "videos"

TRANSLATIONS_FILE: Path = DATA_DIR / "translations.json"
LANGUAGE_METADATA_FILE: Path = DATA_DIR / "language_metadata.json"


# =============================================================================
# PERSONALIZATION (Edit these values freely!)
# =============================================================================

# Leave empty ("") to omit any name. If set (e.g. "Aanya"), it appears gently
# during the final emotional reveal.
RECIPIENT_NAME: str = ""

# Displayed in the final emotional reveal (Scene 5).
FINAL_MESSAGE: str = "22,000 times. Countless languages. One feeling. Just for you."

# Core poetic reveal lines shown in Scene 5 before/alongside the final message.
REVEAL_LINES: Tuple[str, ...] = (
    "22,000 times.",
    "Countless languages.",
    "Still, the meaning remains the same.",
)

# Opening title & subtitle in Scene 1.
INTRO_TITLE: str = "22,000 WAYS TO SAY I LOVE YOU"
INTRO_SUBTITLE: str = "Some feelings deserve more than one language."


# =============================================================================
# CORE SIMULATION & DISPLAY SETTINGS
# =============================================================================

PROJECT_TITLE: str = "22,000 Ways to Say I Love You"

# Exact number of animated multilingual text particles.
PARTICLE_COUNT: int = 22_000

# Windowed default size (press F11 anytime for fullscreen; window is resizable).
WINDOW_WIDTH: int = 1280
WINDOW_HEIGHT: int = 720
START_FULLSCREEN: bool = False
TARGET_FPS: int = 60

# Multiplier for animation playback speed (1.0 = normal cinematic pace).
ANIMATION_SPEED: float = 1.0

# Relative size of the assembled heart (1.0 fits cleanly with breathing room).
HEART_SIZE: float = 1.0


# =============================================================================
# COLOR PALETTE (Hex + RGB tuples)
# =============================================================================

PALETTE_HEX: Dict[str, str] = {
    "deep_black": "#03030D",
    "midnight_blue": "#090D24",
    "nebula_purple": "#44205F",
    "cosmic_pink": "#FF4F91",
    "rose_pink": "#FF8DB8",
    "soft_white": "#FFF0F5",
    "electric_violet": "#A77BFF",
    "deep_crimson": "#D92662",
}


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert a '#RRGGBB' hex string into an (R, G, B) integer tuple."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color '{hex_color}'; expected '#RRGGBB'.")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
    )


COLORS: Dict[str, Tuple[int, int, int]] = {
    name: hex_to_rgb(value) for name, value in PALETTE_HEX.items()
}


# =============================================================================
# SCENE TIMELINE (Seconds at 1.0x speed)
# =============================================================================

@dataclass(frozen=True)
class SceneDurations:
    """Duration in seconds for each of the five cinematic scenes."""

    intro: float = 5.5
    galaxy: float = 11.0
    gathering: float = 10.0
    heart_formation: float = 11.0
    final_reveal: float = 14.0

    @property
    def total(self) -> float:
        return (
            self.intro
            + self.galaxy
            + self.gathering
            + self.heart_formation
            + self.final_reveal
        )


SCENE_DURATIONS = SceneDurations()


# =============================================================================
# AUDIO SETTINGS
# =============================================================================

@dataclass
class AudioConfig:
    """Configuration for the optional procedural cinematic soundtrack."""

    enabled: bool = True
    muted: bool = False
    master_volume: float = 0.72
    ambient_volume: float = 0.65
    sfx_volume: float = 0.80
    sample_rate: int = 44100


AUDIO_CONFIG = AudioConfig()


# =============================================================================
# VIDEO EXPORT SETTINGS
# =============================================================================

@dataclass(frozen=True)
class ExportConfig:
    """Default parameters for offline MP4 video export."""

    width: int = 1920
    height: int = 1080
    fps: int = 60
    codec: str = "libx264"
    crf: int = 17
    output_filename: str = "22000_ways_to_say_i_love_you.mp4"


EXPORT_CONFIG = ExportConfig()


# =============================================================================
# RUNTIME CONFIG CONTAINER
# =============================================================================

@dataclass
class AppConfig:
    """Mutable runtime configuration derived from module defaults."""

    particle_count: int = PARTICLE_COUNT
    window_width: int = WINDOW_WIDTH
    window_height: int = WINDOW_HEIGHT
    fullscreen: bool = START_FULLSCREEN
    target_fps: int = TARGET_FPS
    animation_speed: float = ANIMATION_SPEED
    heart_size: float = HEART_SIZE
    recipient_name: str = RECIPIENT_NAME
    final_message: str = FINAL_MESSAGE
    reveal_lines: Tuple[str, ...] = REVEAL_LINES
    intro_title: str = INTRO_TITLE
    intro_subtitle: str = INTRO_SUBTITLE
    colors: Dict[str, Tuple[int, int, int]] = field(
        default_factory=lambda: dict(COLORS)
    )
    scene_durations: SceneDurations = SCENE_DURATIONS
    audio: AudioConfig = field(default_factory=lambda: AudioConfig(
        enabled=AUDIO_CONFIG.enabled,
        muted=AUDIO_CONFIG.muted,
        master_volume=AUDIO_CONFIG.master_volume,
        ambient_volume=AUDIO_CONFIG.ambient_volume,
        sfx_volume=AUDIO_CONFIG.sfx_volume,
        sample_rate=AUDIO_CONFIG.sample_rate,
    ))
    export: ExportConfig = EXPORT_CONFIG


def ensure_directories() -> None:
    """Create all expected asset and output directories if they do not exist."""
    for directory in (
        DATA_DIR,
        ASSETS_DIR,
        FONTS_DIR,
        AUDIO_DIR,
        TEXTURES_DIR,
        OUTPUT_DIR,
        SCREENSHOTS_DIR,
        VIDEOS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
