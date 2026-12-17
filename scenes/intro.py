"""
Scene 1: The Silent Universe (~5.5 seconds).

Starts from total darkness, gradually introduces distant stars and subtle cosmic
mist, lets a small constellation of multilingual expressions float softly through
space, and slowly fades in the opening title and subtitle.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pygame

import config
from engine.particle_system import ParticleSystem
from engine.physics import step_orbital_galaxy, update_depth_and_twinkle
from scenes.base_scene import (
    BaseScene,
    SceneRenderState,
    render_glowing_text_surface,
)
from utils.helpers import clamp, smoothstep


class IntroScene(BaseScene):
    """Scene 1: The Silent Universe."""

    name = "1. The Silent Universe"

    def __init__(self, app_cfg: config.AppConfig) -> None:
        super().__init__(app_cfg, app_cfg.scene_durations.intro)
        self._early_mask: np.ndarray | None = None
        self._cached_height: int = 0
        self._title_surf: pygame.Surface | None = None
        self._sub_surf: pygame.Surface | None = None

    def enter(self, system: ParticleSystem, state: SceneRenderState) -> None:
        system.reset()
        system.trail_intensity = 0.0
        # Select ~65 well-spaced early phrases outside the central title band
        outside_title = (np.abs(system.pos[:, 0]) > 0.72) | (np.abs(system.pos[:, 1]) > 0.24)
        self._early_mask = (
            outside_title
            & ((system.reveal_order < 0.0025) | (system.is_hero & (system.reveal_order < 0.03)))
        )
        system.opacity[:] = 0.0

        state.star_visibility = 0.0
        state.nebula_visibility = 0.0
        state.bloom_boost = 0.85
        state.heart_glow_center = 0.0

    def update(
        self,
        system: ParticleSystem,
        state: SceneRenderState,
        dt: float,
        scene_time: float,
        total_time: float,
        progress: float,
    ) -> None:
        # 1. Stars awaken from pitch black (0.08 -> 0.65)
        state.star_visibility = smoothstep(clamp((progress - 0.06) / 0.58, 0.0, 1.0))
        state.nebula_visibility = 0.42 * smoothstep(
            clamp((progress - 0.25) / 0.70, 0.0, 1.0)
        )
        state.parallax_x = np.sin(total_time * 0.12) * 0.25
        state.parallax_y = np.cos(total_time * 0.10) * 0.15
        state.bloom_boost = 0.9

        # 2. Gentle slow drift of the cosmos
        step_orbital_galaxy(
            system,
            dt=dt,
            time_sec=total_time,
            angular_multiplier=0.22,
            tilt_y=0.62,
            radial_breathe=0.01,
        )
        update_depth_and_twinkle(
            system, time_sec=total_time, visibility_scale=1.0, twinkle_amp=0.22
        )

        # 3. Only early phrases appear softly during Scene 1; the rest stay hidden
        #    until the final 15% when the galaxy begins to stir.
        if self._early_mask is None:
            self._early_mask = system.reveal_order < 0.005

        early_fade = smoothstep(clamp((progress - 0.22) / 0.45, 0.0, 1.0))
        late_awaken = 0.14 * smoothstep(clamp((progress - 0.82) / 0.18, 0.0, 1.0))

        visibility = np.where(self._early_mask, early_fade * 0.95, late_awaken).astype(
            np.float32
        )
        system.opacity *= visibility
        # Slightly enlarge early phrases so they read crisply in the quiet void
        system.scale = np.where(
            self._early_mask, np.maximum(system.scale, 0.62), system.scale
        )

    def _ensure_typography(self, screen_h: int) -> None:
        if screen_h == self._cached_height and self._title_surf is not None:
            return
        self._cached_height = screen_h
        scale = screen_h / 720.0

        title_px = max(24, int(round(38 * scale)))
        sub_px = max(14, int(round(20 * scale)))

        self._title_surf = render_glowing_text_surface(
            self.app_cfg.intro_title,
            pixel_size=title_px,
            color=self.app_cfg.colors["soft_white"],
            glow_color=self.app_cfg.colors["electric_violet"],
            font_candidates=("segoeuil.ttf", "segoeui.ttf", "arial.ttf"),
            letter_spacing=max(2, int(round(4 * scale))),
            glow_radius=6.0 * scale,
        )
        self._sub_surf = render_glowing_text_surface(
            self.app_cfg.intro_subtitle,
            pixel_size=sub_px,
            color=self.app_cfg.colors["rose_pink"],
            glow_color=self.app_cfg.colors["cosmic_pink"],
            font_candidates=("segoeuii.ttf", "georgiai.ttf", "segoeui.ttf"),
            letter_spacing=max(1, int(round(1 * scale))),
            glow_radius=4.0 * scale,
        )

    def render_overlay(
        self,
        surface: pygame.Surface,
        scene_time: float,
        total_time: float,
        progress: float,
    ) -> None:
        w, h = surface.get_size()
        self._ensure_typography(h)
        if self._title_surf is None or self._sub_surf is None:
            return

        # Slow cinematic fade-in -> graceful hold -> gentle fade-out
        fade_in_title = smoothstep(clamp((progress - 0.14) / 0.30, 0.0, 1.0))
        fade_in_sub = smoothstep(clamp((progress - 0.28) / 0.28, 0.0, 1.0))
        fade_out = 1.0 - smoothstep(clamp((progress - 0.78) / 0.20, 0.0, 1.0))

        a_title = clamp(fade_in_title * fade_out, 0.0, 1.0)
        a_sub = clamp(fade_in_sub * fade_out, 0.0, 1.0)

        if a_title > 0.01:
            self._title_surf.set_alpha(int(255 * a_title))
            rect = self._title_surf.get_rect(center=(w // 2, int(h * 0.45)))
            surface.blit(self._title_surf, rect)

        if a_sub > 0.01:
            self._sub_surf.set_alpha(int(255 * a_sub))
            rect = self._sub_surf.get_rect(center=(w // 2, int(h * 0.54)))
            surface.blit(self._sub_surf, rect)
