"""
Base scene contract and shared visual state for the five cinematic scenes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

import pygame

import config
from engine.particle_system import ParticleSystem


@dataclass
class SceneRenderState:
    """Visual atmosphere parameters driven by the currently active scene."""

    star_visibility: float = 1.0
    nebula_visibility: float = 1.0
    bloom_boost: float = 1.0
    parallax_x: float = 0.0
    parallax_y: float = 0.0
    heart_glow_center: float = 0.0


class BaseScene(ABC):
    """Abstract base class implemented by each of the 5 animation chapters."""

    name: str = "Scene"
    duration: float = 5.0

    def __init__(self, app_cfg: config.AppConfig, duration: float) -> None:
        self.app_cfg = app_cfg
        self.duration = max(0.1, float(duration))

    @abstractmethod
    def enter(self, system: ParticleSystem, state: SceneRenderState) -> None:
        """Prepare particle targets/properties when transitioning into this scene."""

    @abstractmethod
    def update(
        self,
        system: ParticleSystem,
        state: SceneRenderState,
        dt: float,
        scene_time: float,
        total_time: float,
        progress: float,
    ) -> None:
        """Advance particle physics and atmosphere parameters for this frame."""

    def render_overlay(
        self,
        surface: pygame.Surface,
        scene_time: float,
        total_time: float,
        progress: float,
    ) -> None:
        """Optional 2D title/text/glow overlay rendered after particles."""
        _ = (surface, scene_time, total_time, progress)


def render_glowing_text_surface(
    text: str,
    pixel_size: int,
    color: Tuple[int, int, int],
    glow_color: Tuple[int, int, int],
    font_candidates: Tuple[str, ...] = ("segoeuil.ttf", "segoeui.ttf", "georgia.ttf", "arial.ttf"),
    letter_spacing: int = 0,
    glow_radius: float = 6.0,
) -> pygame.Surface:
    """
    Render crisp, luminous cinematic display typography using Pillow with a soft
    ambient glow halo behind the letters.
    """
    from PIL import Image, ImageDraw, ImageFilter
    from utils.typography import FontResolver

    resolver = FontResolver()
    font_path, _ = resolver.resolve_for_text(text, font_candidates)
    font = resolver.get_pil_font(font_path, max(10, pixel_size))

    dummy = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(dummy)

    if letter_spacing > 0:
        advances = [d.textlength(ch, font=font) + letter_spacing for ch in text]
        text_w = int(round(sum(advances)))
    else:
        bbox = d.textbbox((0, 0), text, font=font)
        text_w = max(8, bbox[2] - bbox[0])

    bbox_h = d.textbbox((0, 0), text, font=font)
    text_h = max(12, bbox_h[3] - bbox_h[1])

    pad = int(round(glow_radius * 3.0)) + 10
    w = text_w + pad * 2
    h = text_h + pad * 2

    mask = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    mdraw = ImageDraw.Draw(mask)
    y_pos = pad - bbox_h[1]

    if letter_spacing > 0:
        x_cursor = float(pad)
        for ch in text:
            mdraw.text((x_cursor, y_pos), ch, font=font, fill=(255, 255, 255, 255))
            x_cursor += d.textlength(ch, font=font) + letter_spacing
    else:
        mdraw.text((pad - bbox_h[0], y_pos), text, font=font, fill=(255, 255, 255, 255))

    # Build tinted glow layer + crisp foreground text
    import numpy as np

    alpha_arr = np.array(mask, dtype=np.uint8)[:, :, 3]
    glow_arr = np.zeros((h, w, 4), dtype=np.uint8)
    glow_arr[:, :, 0] = glow_color[0]
    glow_arr[:, :, 1] = glow_color[1]
    glow_arr[:, :, 2] = glow_color[2]
    glow_arr[:, :, 3] = np.clip(alpha_arr.astype(np.float32) * 0.72, 0, 255).astype(
        np.uint8
    )
    glow_img = Image.fromarray(glow_arr, mode="RGBA").filter(
        ImageFilter.GaussianBlur(radius=glow_radius)
    )

    fg_arr = np.zeros((h, w, 4), dtype=np.uint8)
    fg_arr[:, :, 0] = color[0]
    fg_arr[:, :, 1] = color[1]
    fg_arr[:, :, 2] = color[2]
    fg_arr[:, :, 3] = alpha_arr
    fg_img = Image.fromarray(fg_arr, mode="RGBA")

    composed = Image.alpha_composite(glow_img, fg_img)
    return pygame.image.frombuffer(composed.tobytes(), (w, h), "RGBA").convert_alpha()
