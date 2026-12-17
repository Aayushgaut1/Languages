"""
Vectorized 22,000-particle Structure-of-Arrays (SoA) simulation engine.

All spatial coordinates use resolution-independent normalized space:
- Origin `(0.0, 0.0)` is the center of the screen.
- `y` spans roughly `[-1.0, +1.0]` from top to bottom of the viewport.
- `x` spans roughly `[-aspect, +aspect]` so circles and hearts never stretch.
- `depth` (`z`) spans `[-1.0, +1.0]` where `+1.0` is nearest to the camera.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

import config
from engine.particle import ParticleView
from utils.typography import TranslationEntry, compute_particle_distribution


class ParticleSystem:
    """Manages state buffers for all 22,000 multilingual text particles."""

    def __init__(
        self,
        entries: Sequence[TranslationEntry],
        count: int = config.PARTICLE_COUNT,
        seed: int = 22000,
    ) -> None:
        if count <= 0:
            raise ValueError(f"Particle count must be positive, got {count}.")

        self.count: int = count
        self.entries = list(entries)
        self.rng = np.random.default_rng(seed=seed)

        # Core kinematics (normalized space)
        self.pos = np.zeros((count, 2), dtype=np.float32)
        self.prev_pos = np.zeros((count, 2), dtype=np.float32)
        self.target = np.zeros((count, 2), dtype=np.float32)
        self.vel = np.zeros((count, 2), dtype=np.float32)
        self.acc = np.zeros((count, 2), dtype=np.float32)

        # Curved trajectory anchors (used in Scene 3 gathering)
        self.start_pos = np.zeros((count, 2), dtype=np.float32)
        self.ctrl_pos = np.zeros((count, 2), dtype=np.float32)

        # 3D depth & heart target depth
        self.depth = np.zeros(count, dtype=np.float32)
        self.target_depth = np.zeros(count, dtype=np.float32)
        self.start_depth = np.zeros(count, dtype=np.float32)

        # Visual attributes
        self.rotation = np.zeros(count, dtype=np.float32)
        self.opacity = np.zeros(count, dtype=np.float32)
        self.base_opacity = np.ones(count, dtype=np.float32)
        self.scale = np.ones(count, dtype=np.float32)
        self.base_scale = np.ones(count, dtype=np.float32)
        self.glow = np.full(count, 0.5, dtype=np.float32)

        # Animation & twinkling phases
        self.phase = self.rng.uniform(0.0, np.pi * 2.0, count).astype(np.float32)
        self.twinkle_speed = self.rng.uniform(1.2, 3.6, count).astype(np.float32)
        self.reveal_order = self.rng.uniform(0.0, 1.0, count).astype(np.float32)

        # Spiral galaxy orbital parameters
        self.orbit_radius = np.zeros(count, dtype=np.float32)
        self.orbit_angle = np.zeros(count, dtype=np.float32)
        self.orbit_speed = np.zeros(count, dtype=np.float32)
        self.arm_index = np.zeros(count, dtype=np.int32)

        # Role masks (halo dust + non-overlapping readable hero showcase phrases)
        self.is_halo = np.zeros(count, dtype=bool)
        self.is_hero = np.zeros(count, dtype=bool)
        self.is_heart_hero = np.zeros(count, dtype=bool)

        # Multilingual text & palette assignments
        self.phrase_idx = compute_particle_distribution(self.entries, count)
        self.color_idx = np.zeros(count, dtype=np.int32)
        self.galaxy_color_idx = np.zeros(count, dtype=np.int32)
        self.heart_color_idx = np.zeros(count, dtype=np.int32)

        # Heart formation & orbiting halo buffers (populated in Scene 3/4)
        self.has_heart_targets: bool = False
        self.heart_base_pos = np.zeros((count, 2), dtype=np.float32)
        self.heart_base_depth = np.zeros(count, dtype=np.float32)
        self.halo_angle = np.zeros(count, dtype=np.float32)
        self.halo_radius = np.zeros(count, dtype=np.float32)
        self.halo_speed = np.zeros(count, dtype=np.float32)

        # Trail rendering intensity [0..1] controlled by scenes
        self.trail_intensity: float = 0.0

        self.reset()

    def reset(self) -> None:
        """Reset all 22,000 particles to initial silent-universe galaxy layout."""
        from engine.physics import select_spaced_showcase

        n = self.count
        rng = self.rng

        # Distribute particles across a distinct 4-arm logarithmic spiral galaxy
        num_arms = 4
        self.arm_index = np.arange(n, dtype=np.int32) % num_arms

        # Power-law radial distribution with a luminous galactic core bulge (~12%)
        u = rng.random(n).astype(np.float32)
        is_core = rng.random(n) < 0.12
        arm_radii = 0.08 + 1.44 * (u ** 0.80)
        core_radii = 0.01 + 0.30 * (u ** 1.35)
        radii = np.where(is_core, core_radii, arm_radii).astype(np.float32)
        self.orbit_radius = radii

        arm_offset = (self.arm_index.astype(np.float32) / num_arms) * (2.0 * np.pi)
        spiral_twist = radii * 3.65
        spread_sigma = np.where(is_core, 0.85, 0.085 + 0.11 * radii)
        angular_spread = rng.normal(0.0, spread_sigma, n).astype(np.float32)
        self.orbit_angle = (arm_offset + spiral_twist + angular_spread).astype(np.float32)

        # Keplerian-inspired differential rotation (inner spins faster than outer)
        self.orbit_speed = (0.28 / (0.22 + radii ** 0.85)).astype(np.float32)

        # Elliptical tilt (squash y slightly for cinematic 3D galaxy perspective)
        tilt_y = 0.62
        self.pos[:, 0] = radii * np.cos(self.orbit_angle)
        self.pos[:, 1] = radii * np.sin(self.orbit_angle) * tilt_y
        self.prev_pos[:] = self.pos

        # 3D galaxy thickness (thicker bulge near center, flatter outer disc)
        z_spread = 0.32 * np.exp(-radii * 1.5) + 0.10
        self.depth = np.clip(
            rng.normal(0.0, z_spread, n) - 0.16 * np.sin(self.orbit_angle) * radii,
            -1.0,
            1.0,
        ).astype(np.float32)

        # Spatially separated showcase phrases (~145 non-overlapping words across languages)
        self.is_halo = rng.random(n) < 0.038  # ~836 gentle orbiting halo particles
        self.is_hero = select_spaced_showcase(
            self.pos,
            self.phrase_idx,
            radius_x=0.26,
            radius_y=0.095,
            max_count=150,
            seed=22001,
        )
        self.is_heart_hero = np.zeros(n, dtype=bool)
        # Keep showcase phrases strictly in the foreground above background star-words
        self.depth[self.is_hero] = rng.uniform(0.75, 1.0, int(np.sum(self.is_hero))).astype(
            np.float32
        )

        self.base_scale = np.where(
            self.is_hero,
            rng.uniform(0.72, 0.94, n),
            rng.uniform(0.08, 0.38, n),
        ).astype(np.float32)
        self.scale[:] = self.base_scale

        self.base_opacity = np.where(
            self.is_hero,
            rng.uniform(0.88, 1.0, n),
            rng.uniform(0.18, 0.56, n),
        ).astype(np.float32)
        self.opacity[:] = 0.0

        self.glow = np.where(
            self.is_hero,
            rng.uniform(0.80, 1.0, n),
            rng.uniform(0.20, 0.65, n),
        ).astype(np.float32)

        self.rotation = rng.uniform(-0.18, 0.18, n).astype(np.float32)
        self.vel.fill(0.0)
        self.acc.fill(0.0)

        # Galaxy color distribution: soft_white(0), rose_pink(1), cosmic_pink(2), electric_violet(3)
        color_probs = np.array([0.22, 0.28, 0.22, 0.28], dtype=np.float32)
        self.galaxy_color_idx = rng.choice(4, size=n, p=color_probs).astype(np.int32)
        # Showcase words use crisp soft_white / rose_pink for high legibility
        self.galaxy_color_idx[self.is_hero] = rng.choice(
            [0, 1], size=int(np.sum(self.is_hero)), p=[0.60, 0.40]
        ).astype(np.int32)
        self.color_idx[:] = self.galaxy_color_idx

        # Heart color distribution includes deep_crimson(4) for rich 3D depth
        heart_probs = np.array([0.16, 0.30, 0.30, 0.12, 0.12], dtype=np.float32)
        self.heart_color_idx = rng.choice(5, size=n, p=heart_probs).astype(np.int32)
        self.trail_intensity = 0.0

    def get_particle(self, index: int) -> ParticleView:
        """Return an OOP `ParticleView` handle for particle `index`."""
        if not (0 <= index < self.count):
            raise IndexError(f"Particle index {index} out of range [0, {self.count})")
        return ParticleView(self, index)

    def snapshot_start_anchors(self, swirl_strength: float = 0.42) -> None:
        """
        Capture current positions as curve start anchors and compute curved
        quadratic Bezier control points toward `target` for Scene 3 gathering.
        """
        self.start_pos[:] = self.pos
        self.start_depth[:] = self.depth

        mid = 0.5 * (self.start_pos + self.target)
        delta = self.target - self.start_pos
        # Perpendicular vector creates sweeping cosmic spiral arcs
        perp = np.empty_like(delta)
        perp[:, 0] = -delta[:, 1]
        perp[:, 1] = delta[:, 0]

        jitter = self.rng.uniform(0.65, 1.35, self.count).astype(np.float32)
        sign = np.where((self.arm_index % 2) == 0, 1.0, -1.0).astype(np.float32)
        offset = perp * (swirl_strength * jitter * sign)[:, None]
        self.ctrl_pos = mid + offset
