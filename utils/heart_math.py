"""
Mathematical 3D heart geometry generator based on the implicit heart equation:

    (x^2 + y^2 - 1)^3 - x^2 * y^3 = 0

Generates 22,000 target points with:
- A sharp, unmistakable boundary contour layer (~26% of heart particles)
- Evenly spaced interior coverage refined with SciPy spatial relaxation (~74%)
- Smooth 3D cushion depth (`z`) for lighting, layering, and depth scaling
- Orbiting halo target ring coordinates for the surrounding dust words
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from engine.physics import apply_spatial_repulsion_kdtree


def heart_implicit_value(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Evaluate f(x, y) = (x^2 + y^2 - 1)^3 - x^2 * y^3.

    Points with f(x, y) <= 0 lie inside or on the heart boundary.
    """
    x2 = x * x
    y2 = y * y
    return (x2 + y2 - 1.0) ** 3 - x2 * (y2 * y)


def _heart_gradient(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Analytical gradient (df/dx, df/dy) for projecting points onto f(x, y) = 0."""
    x2 = x * x
    y2 = y * y
    a = x2 + y2 - 1.0
    a2 = a * a
    df_dx = 6.0 * x * a2 - 2.0 * x * (y2 * y)
    df_dy = 6.0 * y * a2 - 3.0 * x2 * y2
    return df_dx, df_dy


@dataclass
class HeartTargets:
    """Target positions, 3D depths, and color indices for all 22,000 particles."""

    pos: np.ndarray          # shape (N, 2) in normalized screen coordinates
    depth: np.ndarray        # shape (N,) in [-1.0, +1.0]
    color_idx: np.ndarray    # shape (N,) palette indices
    halo_angle: np.ndarray   # shape (N,) initial angle for orbiting halo particles
    halo_radius: np.ndarray  # shape (N,) radius for orbiting halo particles
    halo_speed: np.ndarray   # shape (N,) angular speed for orbiting halo particles


def _sample_boundary_points(
    count: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample `count` points uniformly along the outer silhouette shell of
    (x^2 + y^2 - 1)^3 - x^2 * y^3 = 0 without clumping at the cleft or tip.
    """
    collected_x = []
    collected_y = []
    total = 0

    while total < count:
        batch = max(16384, (count - total) * 28)
        rx = rng.uniform(-1.16, 1.16, batch).astype(np.float32)
        ry = rng.uniform(-1.02, 1.28, batch).astype(np.float32)
        f = heart_implicit_value(rx, ry)
        rim = (f <= 0.0) & (f >= -0.042)
        if np.any(rim):
            collected_x.append(rx[rim])
            collected_y.append(ry[rim])
            total += int(np.sum(rim))

    bx = np.concatenate(collected_x)[:count]
    by = np.concatenate(collected_y)[:count]
    pts = np.column_stack((bx, by))
    pts = apply_spatial_repulsion_kdtree(pts, min_dist=0.015, strength=0.25, iterations=1)
    return pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32)


def _sample_interior_points(
    count: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample `count` points evenly inside (x^2 + y^2 - 1)^3 - x^2 * y^3 <= 0
    using rejection sampling + SciPy cKDTree spatial relaxation.
    """
    collected_x = []
    collected_y = []
    total = 0

    while total < count:
        batch = max(4096, int((count - total) * 1.9))
        rx = rng.uniform(-1.18, 1.18, batch).astype(np.float32)
        ry = rng.uniform(-1.05, 1.30, batch).astype(np.float32)
        f = heart_implicit_value(rx, ry)
        inside = f <= -0.004
        if np.any(inside):
            collected_x.append(rx[inside])
            collected_y.append(ry[inside])
            total += int(np.sum(inside))

    ix = np.concatenate(collected_x)[:count]
    iy = np.concatenate(collected_y)[:count]

    pts = np.column_stack((ix, iy))
    # Gentle spatial repulsion balances density so words cover the heart evenly
    pts = apply_spatial_repulsion_kdtree(pts, min_dist=0.017, strength=0.32, iterations=2)

    # Clamp any point that drifted outside the boundary gently back inside
    f_after = heart_implicit_value(pts[:, 0], pts[:, 1])
    escaped = f_after > -0.002
    if np.any(escaped):
        ex = pts[escaped, 0]
        ey = pts[escaped, 1]
        for _ in range(3):
            f_e = heart_implicit_value(ex, ey)
            gx, gy = _heart_gradient(ex, ey)
            g2 = gx * gx + gy * gy + 1e-8
            step = np.clip((f_e + 0.015) / g2, -0.1, 0.1)
            ex -= step * gx
            ey -= step * gy
        pts[escaped, 0] = ex
        pts[escaped, 1] = ey

    f_final = heart_implicit_value(pts[:, 0], pts[:, 1])
    return pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32), f_final.astype(np.float32)


def generate_heart_targets(
    total_count: int,
    heart_size: float = 1.0,
    halo_mask: np.ndarray | None = None,
    seed: int = 22000,
) -> HeartTargets:
    """
    Generate all `total_count` 3D heart & orbiting-halo target coordinates.

    Coordinates are returned in normalized screen space where:
    - `(0, 0)` is screen center
    - `y` is inverted so positive math `y` (top lobes) maps upward (`-y` in Pygame)
    """
    rng = np.random.default_rng(seed=seed + 77)
    if halo_mask is None:
        halo_mask = np.zeros(total_count, dtype=bool)

    core_indices = np.flatnonzero(~halo_mask)
    halo_indices = np.flatnonzero(halo_mask)

    n_core = len(core_indices)
    n_boundary = int(round(n_core * 0.28))
    n_interior = n_core - n_boundary

    bx, by = _sample_boundary_points(n_boundary, rng)
    ix, iy, f_interior = _sample_interior_points(n_interior, rng)

    hx = np.concatenate((bx, ix))
    hy = np.concatenate((by, iy))
    f_vals = np.concatenate((np.full(n_boundary, -0.002, dtype=np.float32), f_interior))
    is_rim_flag = np.concatenate(
        (np.ones(n_boundary, dtype=bool), np.zeros(n_interior, dtype=bool))
    )

    # Shuffle core assignment so multilingual scripts mix naturally everywhere
    perm = rng.permutation(n_core)
    hx = hx[perm]
    hy = hy[perm]
    f_vals = f_vals[perm]
    is_rim_flag = is_rim_flag[perm]

    # Symmetric 3D volumetric cushion relief (front + back shells & interior)
    # so the heart looks fully sculpted from all 360-degree viewing angles.
    dome = np.sqrt(np.clip(-f_vals, 0.0, 1.0))
    side = rng.choice([-1.0, 1.0], size=n_core).astype(np.float32)
    shell_bias = np.where(
        is_rim_flag,
        rng.uniform(-0.18, 0.18, n_core),
        side * (0.48 + 0.52 * rng.random(n_core) ** 0.55),
    ).astype(np.float32)
    hz = np.clip(dome * shell_bias, -1.0, 1.0).astype(np.float32)

    # 3D directional lighting + silhouette highlight:
    # 0=soft_white, 1=rose_pink, 2=cosmic_pink, 3=electric_violet, 4=deep_crimson
    core_colors = np.zeros(n_core, dtype=np.int32)
    u_col = rng.random(n_core)

    # Specular 3D lobe highlight on upper-left & central dome
    spec = np.exp(-((hx + 0.34) ** 2 + (hy - 0.56) ** 2) * 2.2)
    is_highlight = (spec > 0.45) | (dome > 0.78)
    is_shadow = (~is_rim_flag) & (dome < 0.42) & (hx > 0.05)

    # Boundary contour: crisp bright rose_pink, cosmic_pink & soft_white rim
    core_colors[is_rim_flag] = np.where(
        u_col[is_rim_flag] < 0.24,
        0,
        np.where(u_col[is_rim_flag] < 0.62, 1, 2),
    )

    # Specular dome highlight: soft_white & rose_pink
    hl_mask = (~is_rim_flag) & is_highlight
    core_colors[hl_mask] = np.where(
        u_col[hl_mask] < 0.36, 0, np.where(u_col[hl_mask] < 0.76, 1, 2)
    )

    # 3D shadow slope: deep_crimson, electric_violet & cosmic_pink
    sh_mask = is_shadow & (~hl_mask)
    core_colors[sh_mask] = np.where(
        u_col[sh_mask] < 0.42, 4, np.where(u_col[sh_mask] < 0.74, 3, 2)
    )

    # Mid body: balanced cosmic_pink, rose_pink, deep_crimson & electric_violet
    mid_mask = (~is_rim_flag) & (~hl_mask) & (~sh_mask)
    core_colors[mid_mask] = np.where(
        u_col[mid_mask] < 0.10,
        0,
        np.where(
            u_col[mid_mask] < 0.40,
            1,
            np.where(u_col[mid_mask] < 0.72, 2, np.where(u_col[mid_mask] < 0.86, 3, 4)),
        ),
    )

    # Scale math heart cleanly into viewport (3D perspective applied in Renderer)
    base_scale = 0.68 * max(0.35, float(heart_size))
    screen_hx = hx * base_scale
    screen_hy = -(hy - 0.10) * base_scale + 0.03

    pos_out = np.zeros((total_count, 2), dtype=np.float32)
    depth_out = np.zeros(total_count, dtype=np.float32)
    color_out = np.zeros(total_count, dtype=np.int32)

    pos_out[core_indices, 0] = screen_hx
    pos_out[core_indices, 1] = screen_hy
    depth_out[core_indices] = hz
    color_out[core_indices] = core_colors

    # Orbiting halo particles placed cleanly outside the heart silhouette
    n_halo = len(halo_indices)
    halo_angle = np.zeros(total_count, dtype=np.float32)
    halo_radius = np.zeros(total_count, dtype=np.float32)
    halo_speed = np.zeros(total_count, dtype=np.float32)

    if n_halo > 0:
        ang = rng.uniform(0.0, 2.0 * np.pi, n_halo).astype(np.float32)
        rad = rng.uniform(0.98, 1.44, n_halo).astype(np.float32) * max(0.5, float(heart_size))
        spd = rng.uniform(0.14, 0.34, n_halo).astype(np.float32) * rng.choice(
            [-1.0, 1.0], size=n_halo
        ).astype(np.float32)

        halo_angle[halo_indices] = ang
        halo_radius[halo_indices] = rad
        halo_speed[halo_indices] = spd

        pos_out[halo_indices, 0] = rad * np.cos(ang) * 1.18
        pos_out[halo_indices, 1] = rad * np.sin(ang) * 0.88
        depth_out[halo_indices] = rng.uniform(-0.80, 0.70, n_halo).astype(np.float32)
        color_out[halo_indices] = rng.choice([0, 1, 3], size=n_halo, p=[0.35, 0.35, 0.30]).astype(
            np.int32
        )

    return HeartTargets(
        pos=pos_out,
        depth=depth_out,
        color_idx=color_out,
        halo_angle=halo_angle,
        halo_radius=halo_radius,
        halo_speed=halo_speed,
    )
