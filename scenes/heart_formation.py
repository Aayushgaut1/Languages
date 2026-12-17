"""
Scene 4: The Heart Formation (~11.0 seconds).

All 22,000 multilingual expressions settle into the 3D mathematical heart
((x^2 + y^2 - 1)^3 - x^2 y^3 = 0) with gentle breathing motion, soft internal
illumination, outer bloom, and a delicate halo of orbiting text particles.
"""

from __future__ import annotations

import numpy as np

import config
from engine.particle_system import ParticleSystem
from engine.physics import apply_spring_attraction, update_depth_and_twinkle
from scenes.base_scene import BaseScene, SceneRenderState
from scenes.gathering import assign_heart_showcase
from utils.heart_math import generate_heart_targets
from utils.helpers import smoothstep


class HeartFormationScene(BaseScene):
    """Scene 4: The Heart Formation."""

    name = "4. The Heart Formation"

    def __init__(self, app_cfg: config.AppConfig) -> None:
        super().__init__(app_cfg, app_cfg.scene_durations.heart_formation)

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

    def update(
        self,
        system: ParticleSystem,
        state: SceneRenderState,
        dt: float,
        scene_time: float,
        total_time: float,
        progress: float,
    ) -> None:
        settle_u = smoothstep(min(1.0, progress / 0.35))
        state.star_visibility = 1.0
        state.nebula_visibility = 0.88
        state.parallax_x = np.sin(total_time * 0.12) * 0.22
        state.parallax_y = np.cos(total_time * 0.10) * 0.14
        state.bloom_boost = 0.30 + 0.08 * smoothstep(progress)
        state.heart_glow_center = 0.12 + 0.10 * smoothstep(progress)

        # Gentle breathing pulse + subtle 3D parallax shimmer
        breath = 1.0 + 0.022 * np.sin(scene_time * 2.0)
        yaw = 0.040 * np.sin(scene_time * 0.55)
        cos_y = float(np.cos(yaw))
        sin_y = float(np.sin(yaw))

        core_mask = ~system.is_halo
        base_x = system.heart_base_pos[core_mask, 0] * breath
        base_y = system.heart_base_pos[core_mask, 1] * breath
        base_z = system.heart_base_depth[core_mask]

        rot_x = base_x * cos_y + base_z * 0.05 * sin_y
        rot_z = base_z * cos_y - base_x * 0.25 * sin_y

        system.target[core_mask, 0] = rot_x
        system.target[core_mask, 1] = base_y
        system.depth[core_mask] = np.clip(rot_z, -1.0, 1.0)

        halo_mask = system.is_halo
        if np.any(halo_mask):
            system.halo_angle[halo_mask] += system.halo_speed[halo_mask] * dt
            ang = system.halo_angle[halo_mask]
            rad = system.halo_radius[halo_mask] * (
                1.0 + 0.03 * np.sin(scene_time * 1.4 + system.phase[halo_mask])
            )
            system.target[halo_mask, 0] = rad * np.cos(ang) * 1.18
            system.target[halo_mask, 1] = rad * np.sin(ang) * 0.88
            system.depth[halo_mask] = (
                0.55 * np.sin(ang + 0.7) * 0.9
            ).astype(np.float32)

        stiffness = 7.5 + 4.5 * settle_u
        apply_spring_attraction(
            system, dt=dt, stiffness=stiffness, damping=0.82, max_accel=14.0
        )

        update_depth_and_twinkle(
            system,
            time_sec=total_time,
            visibility_scale=1.0,
            twinkle_amp=0.16,
            depth_scale_influence=0.40,
        )

        # Showcase phrases sit crisp & legible in front; body particles weave the heart
        hero_h = system.is_heart_hero
        system.opacity = np.where(
            hero_h,
            np.clip(system.opacity * 1.25, 0.88, 1.0),
            np.clip(system.opacity * 0.50, 0.14, 0.44),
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
