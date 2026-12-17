"""
Scene 2: The Galaxy Awakens (~11.0 seconds).

All 22,000 multilingual text particles awaken in an expanding spiral wave,
orbiting at differential velocities across 3D depth layers with twinkling light.
"""

from __future__ import annotations

import numpy as np

import config
from engine.particle_system import ParticleSystem
from engine.physics import step_orbital_galaxy, update_depth_and_twinkle
from scenes.base_scene import BaseScene, SceneRenderState
from utils.helpers import clamp, smoothstep


class GalaxyScene(BaseScene):
    """Scene 2: The Galaxy Awakens."""

    name = "2. The Galaxy Awakens"

    def __init__(self, app_cfg: config.AppConfig) -> None:
        super().__init__(app_cfg, app_cfg.scene_durations.galaxy)

    def enter(self, system: ParticleSystem, state: SceneRenderState) -> None:
        system.color_idx[:] = system.galaxy_color_idx
        system.trail_intensity = 0.0

    def update(
        self,
        system: ParticleSystem,
        state: SceneRenderState,
        dt: float,
        scene_time: float,
        total_time: float,
        progress: float,
    ) -> None:
        # Smooth camera/nebula awakening
        state.star_visibility = 1.0
        state.nebula_visibility = 0.42 + 0.58 * smoothstep(clamp(progress / 0.45, 0.0, 1.0))
        state.parallax_x = np.sin(total_time * 0.14) * 0.45
        state.parallax_y = np.cos(total_time * 0.11) * 0.25
        state.bloom_boost = 0.65 + 0.12 * smoothstep(progress)
        state.heart_glow_center = 0.0

        # Galaxy spin builds gently over Scene 2
        spin_rate = 0.25 + 0.60 * smoothstep(progress)
        step_orbital_galaxy(
            system,
            dt=dt,
            time_sec=total_time,
            angular_multiplier=spin_rate,
            tilt_y=0.62,
            radial_breathe=0.02,
        )

        update_depth_and_twinkle(
            system,
            time_sec=total_time,
            visibility_scale=1.0,
            twinkle_amp=0.22,
            depth_scale_influence=0.42,
        )

        # Staggered awakening across all 22,000 particles (core -> spiral arms)
        radial_norm = np.clip(system.orbit_radius / 1.5, 0.0, 1.0)
        threshold = 0.55 * radial_norm + 0.45 * system.reveal_order
        awaken = np.clip((progress * 1.35 - threshold * 0.68) / 0.30, 0.14, 1.0)
        awaken_smooth = awaken * awaken * (3.0 - 2.0 * awaken)

        system.opacity *= awaken_smooth.astype(np.float32)
        system.opacity = np.where(
            system.is_hero,
            np.clip(system.opacity * 1.15, 0.18, 1.0),
            np.clip(system.opacity, 0.0, 0.54),
        )
        system.scale = np.where(
            system.is_hero,
            np.clip(system.scale, 0.68, 0.88),
            np.clip(system.scale, 0.06, 0.36),
        )
