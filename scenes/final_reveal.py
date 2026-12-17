"""
Scene 5: The Emotional Reveal (~14.0 seconds).

Once the heart is fully assembled:
- Particle motion slows into a calm, luminous equilibrium.
- A gentle double-beat ("lub-dub") heartbeat pulse animates the heart's scale
  and warm inner glow.
- Orbiting halo phrases drift serenely around the heart.
- Poetic reveal lines fade in gracefully below the lifted heart, followed by
  the customizable final message (and recipient name only when provided).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pygame

import config
from engine.particle_system import ParticleSystem
from engine.physics import apply_spring_attraction, update_depth_and_twinkle
from scenes.base_scene import (
    BaseScene,
    SceneRenderState,
    render_glowing_text_surface,
)
from scenes.gathering import assign_heart_showcase
from utils.heart_math import generate_heart_targets
from utils.helpers import clamp, smoothstep


def heartbeat_envelope(cycle_phase: float) -> float:
    """
    Realistic double-peak ('lub-dub') heartbeat wave for `cycle_phase` in [0, 1).

    Returns a smooth value in [0.0, 1.0].
    """
    lub = float(np.exp(-((cycle_phase - 0.14) / 0.055) ** 2))
    dub = 0.62 * float(np.exp(-((cycle_phase - 0.30) / 0.065) ** 2))
    return clamp(lub + dub, 0.0, 1.0)


class FinalRevealScene(BaseScene):
    """Scene 5: The Emotional Reveal."""

    name = "5. The Emotional Reveal"
    HEARTBEAT_PERIOD_SEC = 1.45

    def __init__(self, app_cfg: config.AppConfig) -> None:
        super().__init__(app_cfg, app_cfg.scene_durations.final_reveal)
        self._cached_height: int = 0
        self._stanza_surfs: List[pygame.Surface] = []
        self._final_surf: Optional[pygame.Surface] = None
        self._recipient_surf: Optional[pygame.Surface] = None
        self._cached_recipient_text: str = ""
        self._cached_final_text: str = ""
        self._last_beat_cycle: int = -1
        self.beat_triggered_this_frame: bool = False

    def enter(self, system: ParticleSystem, state: SceneRenderState) -> None:
        if not system.has_heart_targets:
            targets = generate_heart_targets(
                total_count=system.count,
                heart_size=self.app_cfg.heart_size,
                halo_mask=system.is_halo,
            )
            system.heart_base_pos[:] = targets.pos
            system.heart_base_depth[:] = targets.depth
            system.heart_color_idx[:] = targets.color_idx
            system.halo_angle[:] = targets.halo_angle
            system.halo_radius[:] = targets.halo_radius
            system.halo_speed[:] = targets.halo_speed
            system.has_heart_targets = True
            assign_heart_showcase(system)

        system.color_idx[:] = system.heart_color_idx
        system.trail_intensity = 0.0
        self._last_beat_cycle = -1
        self.beat_triggered_this_frame = False

    def update(
        self,
        system: ParticleSystem,
        state: SceneRenderState,
        dt: float,
        scene_time: float,
        total_time: float,
        progress: float,
    ) -> None:
        # Heartbeat timing
        cycle_idx = int(scene_time // self.HEARTBEAT_PERIOD_SEC)
        cycle_phase = (scene_time % self.HEARTBEAT_PERIOD_SEC) / self.HEARTBEAT_PERIOD_SEC
        self.beat_triggered_this_frame = cycle_idx > self._last_beat_cycle
        self._last_beat_cycle = cycle_idx

        beat = heartbeat_envelope(cycle_phase)
        calm_u = smoothstep(clamp(progress / 0.28, 0.0, 1.0))

        # Gently lift the heart slightly upward to frame the emotional reveal text cleanly below
        lift_y = -0.09 * calm_u

        state.star_visibility = 1.0
        state.nebula_visibility = 0.85
        state.parallax_x = np.sin(total_time * 0.07) * 0.14
        state.parallax_y = np.cos(total_time * 0.06) * 0.09
        state.bloom_boost = 0.32 + 0.08 * calm_u + 0.12 * beat
        state.heart_glow_center = 0.14 + 0.08 * calm_u + 0.10 * beat

        # Gentle heartbeat expansion + very slow peaceful 3D shimmer
        pulse_scale = 1.0 + 0.028 * beat
        yaw = 0.024 * np.sin(scene_time * 0.35)
        cos_y = float(np.cos(yaw))
        sin_y = float(np.sin(yaw))

        core_mask = ~system.is_halo
        base_x = system.heart_base_pos[core_mask, 0] * 0.94 * pulse_scale
        base_y = system.heart_base_pos[core_mask, 1] * 0.94 * pulse_scale + lift_y
        base_z = system.heart_base_depth[core_mask]

        system.target[core_mask, 0] = base_x * cos_y + base_z * 0.04 * sin_y
        system.target[core_mask, 1] = base_y
        system.depth[core_mask] = np.clip(
            base_z * cos_y - base_x * 0.20 * sin_y, -1.0, 1.0
        )

        # Halo phrases drift softly & slowly around the lifted heart
        halo_mask = system.is_halo
        if np.any(halo_mask):
            system.halo_angle[halo_mask] += system.halo_speed[halo_mask] * 0.55 * dt
            ang = system.halo_angle[halo_mask]
            rad = system.halo_radius[halo_mask] * (
                1.0 + 0.04 * np.sin(scene_time * 0.8 + system.phase[halo_mask])
            )
            system.target[halo_mask, 0] = rad * np.cos(ang) * 1.18
            system.target[halo_mask, 1] = rad * np.sin(ang) * 0.85 + lift_y
            system.depth[halo_mask] = (
                0.50 * np.sin(ang + 0.7) * 0.85
            ).astype(np.float32)

        # Calm, smooth spring settling (slowed particle movement)
        apply_spring_attraction(
            system, dt=dt, stiffness=9.5, damping=0.80, max_accel=12.0
        )

        update_depth_and_twinkle(
            system,
            time_sec=total_time,
            visibility_scale=1.0,
            twinkle_amp=0.14 + 0.08 * beat,
            depth_scale_influence=0.38,
        )

        hero_h = system.is_heart_hero
        system.opacity = np.where(
            hero_h,
            np.clip(system.opacity * (1.25 + 0.08 * beat), 0.88, 1.0),
            np.clip(system.opacity * (0.50 + 0.06 * beat), 0.14, 0.44),
        )
        system.scale = np.where(
            hero_h,
            np.clip(system.scale, 0.64, 0.82),
            np.clip(system.scale * 0.55, 0.06, 0.28),
        )
        if np.any(halo_mask):
            h_only = halo_mask & (~hero_h)
            system.opacity[h_only] = np.clip(system.opacity[h_only] * 0.90, 0.20, 0.62)
            system.scale[h_only] = np.clip(system.scale[h_only] * 0.85, 0.16, 0.48)

    def _ensure_typography(self, screen_h: int) -> None:
        rec = self.app_cfg.recipient_name.strip()
        fin = self.app_cfg.final_message.strip()
        if (
            screen_h == self._cached_height
            and self._stanza_surfs
            and rec == self._cached_recipient_text
            and fin == self._cached_final_text
        ):
            return

        self._cached_height = screen_h
        self._cached_recipient_text = rec
        self._cached_final_text = fin
        scale = screen_h / 720.0

        line_px = max(16, int(round(24 * scale)))
        final_px = max(17, int(round(25 * scale)))
        rec_px = max(20, int(round(30 * scale)))

        self._stanza_surfs = [
            render_glowing_text_surface(
                line,
                pixel_size=line_px,
                color=self.app_cfg.colors["soft_white"],
                glow_color=self.app_cfg.colors["cosmic_pink"],
                font_candidates=("segoeuil.ttf", "segoeui.ttf", "georgia.ttf"),
                letter_spacing=max(1, int(round(1.5 * scale))),
                glow_radius=4.5 * scale,
            )
            for line in self.app_cfg.reveal_lines
        ]

        self._final_surf = render_glowing_text_surface(
            fin,
            pixel_size=final_px,
            color=self.app_cfg.colors["soft_white"],
            glow_color=self.app_cfg.colors["rose_pink"],
            font_candidates=("segoeuil.ttf", "segoeui.ttf", "georgia.ttf"),
            letter_spacing=max(1, int(round(1.5 * scale))),
            glow_radius=5.0 * scale,
        )

        if rec:
            self._recipient_surf = render_glowing_text_surface(
                f"For {rec}",
                pixel_size=rec_px,
                color=self.app_cfg.colors["rose_pink"],
                glow_color=self.app_cfg.colors["cosmic_pink"],
                font_candidates=("segoeuii.ttf", "georgiai.ttf", "segoeui.ttf"),
                letter_spacing=max(1, int(round(2.0 * scale))),
                glow_radius=5.5 * scale,
            )
        else:
            self._recipient_surf = None

    def render_overlay(
        self,
        surface: pygame.Surface,
        scene_time: float,
        total_time: float,
        progress: float,
    ) -> None:
        w, h = surface.get_size()
        self._ensure_typography(h)

        # Beat 1 (progress 0.08 -> 0.56): Three poetic reveal lines fade in below the heart
        stanza_fade_out = 1.0 - smoothstep(clamp((progress - 0.46) / 0.12, 0.0, 1.0))
        if stanza_fade_out > 0.01 and self._stanza_surfs:
            base_y = int(h * 0.805)
            line_step = int(round(32 * (h / 720.0)))
            starts = (0.08, 0.17, 0.26)
            for idx, surf in enumerate(self._stanza_surfs):
                start_p = starts[idx] if idx < len(starts) else 0.26
                fade_in = smoothstep(clamp((progress - start_p) / 0.12, 0.0, 1.0))
                alpha = clamp(fade_in * stanza_fade_out, 0.0, 1.0)
                if alpha > 0.01:
                    surf.set_alpha(int(255 * alpha))
                    rect = surf.get_rect(center=(w // 2, base_y + idx * line_step))
                    surface.blit(surf, rect)

        # Beat 2 (progress 0.54 -> 1.0+): Customizable final message (+ recipient name if set)
        final_fade_in = smoothstep(clamp((progress - 0.54) / 0.18, 0.0, 1.0))
        if final_fade_in > 0.01:
            if self._recipient_surf is not None:
                rec_alpha = smoothstep(clamp((progress - 0.50) / 0.16, 0.0, 1.0))
                self._recipient_surf.set_alpha(int(255 * rec_alpha))
                rec_rect = self._recipient_surf.get_rect(center=(w // 2, int(h * 0.825)))
                surface.blit(self._recipient_surf, rec_rect)
                final_y = int(h * 0.895)
            else:
                final_y = int(h * 0.865)

            if self._final_surf is not None:
                self._final_surf.set_alpha(int(255 * final_fade_in))
                fin_rect = self._final_surf.get_rect(center=(w // 2, final_y))
                surface.blit(self._final_surf, fin_rect)
