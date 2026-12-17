"""
Vectorized NumPy and SciPy particle physics for "22,000 Ways to Say I Love You".

Implements:
- Orbital spiral galaxy motion
- Spring attraction toward target positions
- Radial & spatial KD-Tree particle repulsion
- Smooth quadratic Bezier curved trajectories with easing
- Particle trail tracking
- Depth-based scaling, twinkling, and gentle organic turbulence
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial import cKDTree

from engine.particle_system import ParticleSystem


def vectorized_smootherstep(t: float) -> float:
    """5th-order smooth Hermite easing in [0, 1]."""
    x = max(0.0, min(1.0, float(t)))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def vectorized_ease_in_out_cubic(t: np.ndarray | float) -> np.ndarray | float:
    """Cubic ease-in-out curve supporting both scalars and NumPy arrays."""
    x = np.clip(t, 0.0, 1.0)
    return np.where(x < 0.5, 4.0 * x * x * x, 1.0 - np.power(-2.0 * x + 2.0, 3.0) * 0.5)


def update_trails(system: ParticleSystem, follow_rate: float = 0.35) -> None:
    """Smoothly drag `prev_pos` behind `pos` to form motion trails."""
    alpha = max(0.01, min(1.0, follow_rate))
    system.prev_pos += (system.pos - system.prev_pos) * alpha


def step_orbital_galaxy(
    system: ParticleSystem,
    dt: float,
    time_sec: float,
    angular_multiplier: float = 1.0,
    tilt_y: float = 0.64,
    radial_breathe: float = 0.015,
) -> None:
    """
    Advance all particles along tilted spiral galaxy orbits with gentle
    vertical depth oscillation.
    """
    update_trails(system, follow_rate=0.45)

    system.orbit_angle += system.orbit_speed * angular_multiplier * dt
    breathe = 1.0 + radial_breathe * np.sin(time_sec * 0.8 + system.phase)
    r = system.orbit_radius * breathe

    new_x = r * np.cos(system.orbit_angle)
    new_y = r * np.sin(system.orbit_angle) * tilt_y

    # Subtle harmonic drift so particles feel weightless
    drift_x = 0.008 * np.sin(time_sec * 0.9 + system.phase)
    drift_y = 0.006 * np.cos(time_sec * 0.7 + system.phase * 1.3)

    old_pos = system.pos.copy()
    system.pos[:, 0] = new_x + drift_x
    system.pos[:, 1] = new_y + drift_y
    if dt > 1e-5:
        system.vel = (system.pos - old_pos) / dt
    system.acc.fill(0.0)


def evaluate_curved_gathering(
    system: ParticleSystem,
    progress: float,
    dt: float,
    time_sec: float,
    turbulence_amp: float = 0.012,
) -> None:
    """
    Move all 22,000 particles along curved quadratic Bezier trajectories
    from `start_pos` via `ctrl_pos` to `target` using staggered smooth easing.
    """
    update_trails(system, follow_rate=0.22)

    # Stagger departure slightly by particle reveal_order for a sweeping wave
    stagger = system.reveal_order * 0.24
    local_t = np.clip((progress - stagger) / 0.76, 0.0, 1.0)
    u = vectorized_ease_in_out_cubic(local_t).astype(np.float32)

    one_minus_u = 1.0 - u
    w0 = (one_minus_u * one_minus_u)[:, None]
    w1 = (2.0 * one_minus_u * u)[:, None]
    w2 = (u * u)[:, None]

    # Gentle organic turbulence that fades cleanly to 0 as particles arrive
    fade_turb = (1.0 - u) * turbulence_amp
    turb_x = fade_turb * np.sin(time_sec * 2.1 + system.phase)
    turb_y = fade_turb * np.cos(time_sec * 1.8 + system.phase * 1.2)

    old_pos = system.pos.copy()
    system.pos = w0 * system.start_pos + w1 * system.ctrl_pos + w2 * system.target
    system.pos[:, 0] += turb_x
    system.pos[:, 1] += turb_y

    system.depth = (
        system.start_depth * (1.0 - u) + system.target_depth * u
    ).astype(np.float32)

    if dt > 1e-5:
        new_vel = (system.pos - old_pos) / dt
        system.acc = (new_vel - system.vel) / dt
        system.vel = new_vel


def apply_spring_attraction(
    system: ParticleSystem,
    dt: float,
    stiffness: float = 5.5,
    damping: float = 0.86,
    max_accel: float = 12.0,
    mask: np.ndarray | None = None,
) -> None:
    """
    Attract particles smoothly toward `system.target` using damped spring physics.
    """
    if dt <= 0.0:
        return

    update_trails(system, follow_rate=0.32)

    if mask is None:
        disp = system.target - system.pos
        acc = disp * stiffness
        mag = np.linalg.norm(acc, axis=1, keepdims=True)
        scale = np.minimum(1.0, max_accel / np.maximum(mag, 1e-5))
        system.acc = acc * scale
        system.vel = (system.vel + system.acc * dt) * (damping ** (dt * 60.0))
        system.pos += system.vel * dt
    else:
        disp = system.target[mask] - system.pos[mask]
        acc = disp * stiffness
        mag = np.linalg.norm(acc, axis=1, keepdims=True)
        scale = np.minimum(1.0, max_accel / np.maximum(mag, 1e-5))
        acc *= scale
        system.acc[mask] = acc
        vel_m = (system.vel[mask] + acc * dt) * (damping ** (dt * 60.0))
        system.vel[mask] = vel_m
        system.pos[mask] += vel_m * dt


def apply_radial_repulsion(
    system: ParticleSystem,
    center: Tuple[float, float] = (0.0, 0.0),
    radius: float = 0.25,
    strength: float = 0.6,
    dt: float = 0.016,
) -> None:
    """Apply smooth radial repulsion away from `center` within `radius`."""
    if dt <= 0.0 or radius <= 0.0:
        return

    dx = system.pos[:, 0] - center[0]
    dy = system.pos[:, 1] - center[1]
    dist_sq = dx * dx + dy * dy
    r_sq = radius * radius
    mask = (dist_sq < r_sq) & (dist_sq > 1e-7)
    if not np.any(mask):
        return

    dist = np.sqrt(dist_sq[mask])
    falloff = (1.0 - dist / radius) * strength
    nx = dx[mask] / dist
    ny = dy[mask] / dist

    system.vel[mask, 0] += nx * falloff * dt
    system.vel[mask, 1] += ny * falloff * dt


def apply_spatial_repulsion_kdtree(
    points: np.ndarray,
    min_dist: float = 0.010,
    strength: float = 0.35,
    iterations: int = 1,
) -> np.ndarray:
    """
    Use SciPy's `cKDTree` to gently push overly close 2D points apart so
    22,000 text particles distribute naturally without ugly clumping.
    """
    pts = points.astype(np.float32, copy=True)
    for _ in range(iterations):
        tree = cKDTree(pts)
        # Query up to 5 nearest neighbors within min_dist
        dists, indices = tree.query(pts, k=5, distance_upper_bound=min_dist)
        disp = np.zeros_like(pts)
        for k_col in range(1, 5):
            nbr_idx = indices[:, k_col]
            d = dists[:, k_col]
            valid = (nbr_idx < len(pts)) & (d > 1e-6) & (d < min_dist)
            if not np.any(valid):
                continue
            diff = pts[valid] - pts[nbr_idx[valid]]
            factor = ((min_dist - d[valid]) / min_dist) * strength
            disp[valid] += (diff / d[valid, None]) * factor[:, None]
        pts += disp
    return pts


def apply_turbulence(
    system: ParticleSystem,
    time_sec: float,
    amplitude: float = 0.004,
    dt: float = 0.016,
) -> None:
    """Add gentle organic harmonic velocity perturbations."""
    if dt <= 0.0 or amplitude <= 0.0:
        return
    system.vel[:, 0] += amplitude * np.sin(time_sec * 1.4 + system.phase) * dt
    system.vel[:, 1] += amplitude * np.cos(time_sec * 1.1 + system.phase * 1.5) * dt


def update_depth_and_twinkle(
    system: ParticleSystem,
    time_sec: float,
    visibility_scale: float = 1.0,
    twinkle_amp: float = 0.24,
    depth_scale_influence: float = 0.42,
) -> None:
    """
    Update particle `scale`, `opacity`, and `glow` based on 3D `depth` and
    individual twinkle phases.
    """
    # Map depth [-1, +1] -> scale factor [0.68, 1.32]
    depth_factor = 1.0 + system.depth * depth_scale_influence
    system.scale = np.clip(system.base_scale * depth_factor, 0.05, 1.25).astype(
        np.float32
    )

    twinkle = 1.0 + twinkle_amp * np.sin(time_sec * system.twinkle_speed + system.phase)
    depth_bright = np.clip(0.75 + 0.30 * system.depth, 0.35, 1.15)
    system.opacity = np.clip(
        system.base_opacity * visibility_scale * twinkle * depth_bright, 0.0, 1.0
    ).astype(np.float32)

    system.glow = np.clip(0.45 + 0.45 * twinkle * depth_bright, 0.15, 1.0).astype(
        np.float32
    )


def select_spaced_showcase(
    positions: np.ndarray,
    phrase_ids: np.ndarray,
    radius_x: float = 0.24,
    radius_y: float = 0.085,
    max_count: int = 160,
    candidate_mask: np.ndarray | None = None,
    seed: int = 22000,
) -> np.ndarray:
    """
    Pick a spatially separated subset of particles so foreground showcase phrases
    never overlap horizontally or vertically, prioritizing diverse languages.
    """
    n = len(positions)
    selected = np.zeros(n, dtype=bool)
    rng = np.random.default_rng(seed=seed)

    if candidate_mask is None:
        pool = np.arange(n, dtype=np.int32)
    else:
        pool = np.flatnonzero(candidate_mask)
    if len(pool) == 0:
        return selected

    rng.shuffle(pool)
    # Prioritize one distinct phrase per language first, then fill evenly
    seen_phrases: set[int] = set()
    first_pass = []
    second_pass = []
    for idx in pool.tolist():
        pid = int(phrase_ids[idx])
        if pid not in seen_phrases:
            seen_phrases.add(pid)
            first_pass.append(idx)
        else:
            second_pass.append(idx)
    ordered_pool = first_pass + second_pass

    inv_rx2 = 1.0 / max(1e-6, radius_x * radius_x)
    inv_ry2 = 1.0 / max(1e-6, radius_y * radius_y)
    chosen_xy: list[tuple[float, float]] = []

    for idx in ordered_pool:
        px = float(positions[idx, 0])
        py = float(positions[idx, 1])
        ok = True
        for cx, cy in chosen_xy:
            dx = px - cx
            dy = py - cy
            if (dx * dx) * inv_rx2 + (dy * dy) * inv_ry2 < 1.0:
                ok = False
                break
        if ok:
            selected[idx] = True
            chosen_xy.append((px, py))
            if len(chosen_xy) >= max_count:
                break

    return selected

