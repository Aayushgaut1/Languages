"""
Scene 3: The Gathering (~10.0 seconds).

The galaxy noticeably accelerates its spiral rotation, then releases all 22,000
multilingual expressions along smooth curved Bezier paths that converge toward
the central heart formation.
"""

from __future__ import annotations

import numpy as np

import config
from engine.particle_system import ParticleSystem
from engine.physics import (
    evaluate_curved_gathering,
    select_spaced_showcase,
    step_orbital_galaxy,
    update_depth_and_twinkle,
)
from scenes.base_scene import BaseScene, SceneRenderState
from utils.heart_math import generate_heart_targets
from utils.helpers import clamp, smoothstep


def assign_heart_showcase(system: ParticleSystem) -> None:
    """
    Select well-spaced foreground showcase words on BOTH the front (+z) and back (-z)
    surfaces of the 3D heart so rotating 360 degrees always shows clear phrases.
    """
    in_view = (np.abs(system.heart_base_pos[:, 0]) > 1.05) | (
        system.heart_base_pos[:, 1] < 0.56
    )
    front_mask = in_view & (system.heart_base_depth >= 0.0)
    back_mask = in_view & (system.heart_base_depth < 0.0)

    front_hero = select_spaced_showcase(
        system.heart_base_pos,
        system.phrase_idx,
        radius_x=0.30,
        radius_y=0.11,
        max_count=85,
        candidate_mask=front_mask,
        seed=22002,
    )
    back_hero = select_spaced_showcase(
        system.heart_base_pos,
        system.phrase_idx,
        radius_x=0.30,
        radius_y=0.11,
        max_count=85,
        candidate_mask=back_mask,
        seed=22003,
    )

    system.is_heart_hero = front_hero | back_hero

    n_f = int(np.sum(front_hero))
    if n_f > 0:
        system.heart_base_depth[front_hero] = np.linspace(0.86, 1.0, n_f, dtype=np.float32)
        system.target_depth[front_hero] = system.heart_base_depth[front_hero]
        system.heart_color_idx[front_hero] = system.rng.choice(
            [0, 1], size=n_f, p=[0.65, 0.35]
        ).astype(np.int32)

    n_b = int(np.sum(back_hero))
    if n_b > 0:
        system.heart_base_depth[back_hero] = np.linspace(-1.0, -0.86, n_b, dtype=np.float32)
        system.target_depth[back_hero] = system.heart_base_depth[back_hero]
        system.heart_color_idx[back_hero] = system.rng.choice(
            [0, 1], size=n_b, p=[0.65, 0.35]
        ).astype(np.int32)


class GatheringScene(BaseScene):
    """Scene 3: The Gathering."""

    name = "3. The Gathering"
    _SPIN_PHASE_END = 0.20

    def __init__(self, app_cfg: config.AppConfig) -> None:
        super().__init__(app_cfg, app_cfg.scene_durations.gathering)
        self._anchors_captured: bool = False

    def enter(self, system: ParticleSystem, state: SceneRenderState) -> None:
        self._anchors_captured = False
        system.trail_intensity = 0.0

        targets = generate_heart_targets(
            total_count=system.count,
            heart_size=self.app_cfg.heart_size,
            halo_mask=system.is_halo,
        )
        system.heart_base_pos[:] = targets.pos
        system.heart_base_depth[:] = targets.depth
        system.target[:] = targets.pos
        system.target_depth[:] = targets.depth
        system.heart_color_idx[:] = targets.color_idx
        system.halo_angle[:] = targets.halo_angle
        system.halo_radius[:] = targets.halo_radius
        system.halo_speed[:] = targets.halo_speed
        system.has_heart_targets = True
        assign_heart_showcase(system)

    def update(
        self,
        system: ParticleSystem,
        state: SceneRenderState,
        dt: float,
        scene_time: float,
        total_time: float,
        progress: float,
    ) -> None:
        state.star_visibility = 1.0
        state.nebula_visibility = 1.0
        state.parallax_x = np.sin(total_time * 0.16) * 0.40
        state.parallax_y = np.cos(total_time * 0.13) * 0.22

        if progress < self._SPIN_PHASE_END:
            # Phase A: Accelerate spiral rotation to build cosmic momentum
            spin_u = progress / self._SPIN_PHASE_END
            spin_mult = 0.85 + 1.55 * smoothstep(spin_u)
            step_orbital_galaxy(
                system,
                dt=dt,
                time_sec=total_time,
                angular_multiplier=spin_mult,
                tilt_y=0.62,
                radial_breathe=0.025,
            )
            system.trail_intensity = 0.22 * smoothstep(spin_u)
            state.bloom_boost = 1.05 + 0.10 * spin_u
            state.heart_glow_center = 0.0
        else:
            # Phase B: Launch along smooth curved Bezier paths into the heart
            if not self._anchors_captured:
                system.snapshot_start_anchors(swirl_strength=0.48)
                self._anchors_captured = True

            flight = clamp(
                (progress - self._SPIN_PHASE_END) / (1.0 - self._SPIN_PHASE_END),
                0.0,
                1.0,
            )
            evaluate_curved_gathering(
                system,
                progress=flight,
                dt=dt,
                time_sec=total_time,
                turbulence_amp=0.014,
            )

            # Luminous streaks peak mid-flight and fade gently as words settle
            system.trail_intensity = float(0.82 * (np.sin(np.pi * flight) ** 0.85))
            state.bloom_boost = 1.05 - 0.45 * smoothstep(flight)
            state.heart_glow_center = 0.20 * smoothstep(
                clamp((flight - 0.55) / 0.45, 0.0, 1.0)
            )

            # Smoothly blush particle palette from galaxy violet/white -> heart colors
            flip_threshold = 0.12 + 0.72 * system.reveal_order
            use_heart = flight >= flip_threshold
            system.color_idx = np.where(
                use_heart, system.heart_color_idx, system.galaxy_color_idx
            )

        update_depth_and_twinkle(
            system,
            time_sec=total_time,
            visibility_scale=1.0,
            twinkle_amp=0.22,
            depth_scale_influence=0.42,
        )
        # Keep phrases crisp and taper non-hero scale as particles condense into the heart
        late_taper = (
            1.0
            if progress < self._SPIN_PHASE_END
            else 1.0 - 0.30 * smoothstep(clamp((progress - 0.65) / 0.35, 0.0, 1.0))
        )
        system.scale = np.where(
            system.is_hero,
            np.clip(system.scale, 0.48, 0.76),
            np.clip(system.scale * late_taper, 0.06, 0.42),
        )
