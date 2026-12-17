"""
High-performance batch renderer for 22,000 multilingual text particles.

Rendering pipeline per frame:
1. Project normalized coordinates `(x, y)` to screen pixels.
2. Cull invisible particles (`opacity <= 0.03` or off-screen).
3. Depth-sort visible particles back-to-front using NumPy `argsort`.
4. Map continuous `scale` & `opacity` into cached `SpriteBank` LOD/alpha tiers.
5. Draw subtle motion trails (when active, e.g., during Scene 3 gathering).
6. Draw all visible text sprites in a single C-level `surface.fblits(...)` call.
7. Apply fast downsampled OpenCV Gaussian bloom (`BLEND_RGB_ADD`) for soft
   cosmic outer glow and internal heart illumination.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import pygame

from engine.particle_system import ParticleSystem
from utils.helpers import clamp, smoothstep
from utils.typography import SpriteBank


class SpaceBackdrop:
    """
    Cinematic deep-space environment with:
    - Cosmic radial/vertical gradient & subtle atmospheric fog
    - Slowly drifting multi-layered purple/pink procedural nebula clouds
    - 3,000 multi-depth twinkling background stars with parallax
    - 45 distant glowing hero stars
    """

    def __init__(
        self,
        colors: dict[str, Tuple[int, int, int]],
        star_count: int = 3000,
        glow_star_count: int = 45,
        seed: int = 42026,
    ) -> None:
        self.colors = colors
        self.star_count = star_count
        self.glow_star_count = glow_star_count
        self.rng = np.random.default_rng(seed=seed)

        # Normalized star positions in [0, 1) wrapping seamlessly for parallax
        self._sx = self.rng.random(star_count).astype(np.float32)
        self._sy = self.rng.random(star_count).astype(np.float32)
        self._sdepth = self.rng.uniform(0.15, 1.0, star_count).astype(np.float32)
        self._sphase = self.rng.uniform(0.0, np.pi * 2.0, star_count).astype(np.float32)
        self._sspeed = self.rng.uniform(0.8, 3.2, star_count).astype(np.float32)
        self._ssize = self.rng.choice(3, size=star_count, p=[0.68, 0.25, 0.07]).astype(
            np.int32
        )
        self._scolor = self.rng.choice(3, size=star_count, p=[0.60, 0.22, 0.18]).astype(
            np.int32
        )

        # Distant glowing stars
        self._gx = self.rng.uniform(0.04, 0.96, glow_star_count).astype(np.float32)
        self._gy = self.rng.uniform(0.04, 0.96, glow_star_count).astype(np.float32)
        self._gdepth = self.rng.uniform(0.3, 1.0, glow_star_count).astype(np.float32)
        self._gphase = self.rng.uniform(0.0, np.pi * 2.0, glow_star_count).astype(
            np.float32
        )
        self._gcolor = self.rng.choice(3, size=glow_star_count, p=[0.50, 0.30, 0.20]).astype(
            np.int32
        )

        self._cached_size: Tuple[int, int] = (0, 0)
        self._base_gradient: pygame.Surface | None = None
        self._nebula_layer_a: pygame.Surface | None = None
        self._nebula_layer_b: pygame.Surface | None = None
        self._star_sprites: list[list[list[pygame.Surface]]] = []
        self._glow_sprites: list[list[pygame.Surface]] = []

    def _build_star_sprites(self, ref_surface: pygame.Surface) -> None:
        if self._star_sprites:
            return
        palette = (
            self.colors["soft_white"],
            self.colors["rose_pink"],
            self.colors["electric_violet"],
        )
        alphas = (0.25, 0.55, 0.85, 1.0)
        radii = (1, 1, 2)

        # [size_tier][color_idx][alpha_idx]
        for s_idx, rad in enumerate(radii):
            dim = 2 if s_idx == 0 else (3 if s_idx == 1 else 4)
            color_rows: list[list[pygame.Surface]] = []
            for rgb in palette:
                alpha_rows: list[pygame.Surface] = []
                for a in alphas:
                    surf = pygame.Surface((dim, dim), pygame.SRCALPHA)
                    col = (rgb[0], rgb[1], rgb[2], int(255 * a * (0.75 if s_idx == 0 else 0.95)))
                    if s_idx == 0:
                        surf.fill(col)
                    else:
                        pygame.draw.circle(surf, col, (dim // 2, dim // 2), rad)
                    alpha_rows.append(surf.convert_alpha(ref_surface))
                color_rows.append(alpha_rows)
            self._star_sprites.append(color_rows)

        # Distant glowing star radial halos [color_idx][alpha_idx]
        halo_dim = 18
        for rgb in palette:
            g_alphas: list[pygame.Surface] = []
            for a in alphas:
                arr = np.zeros((halo_dim, halo_dim, 4), dtype=np.uint8)
                yy, xx = np.mgrid[0:halo_dim, 0:halo_dim]
                dist = np.sqrt((xx - (halo_dim - 1) * 0.5) ** 2 + (yy - (halo_dim - 1) * 0.5) ** 2)
                norm = np.clip(1.0 - dist / (halo_dim * 0.5), 0.0, 1.0)
                falloff = (norm ** 3.2) * 0.65 + np.exp(-dist * dist * 0.55) * 0.75
                arr[:, :, 0] = rgb[0]
                arr[:, :, 1] = rgb[1]
                arr[:, :, 2] = rgb[2]
                arr[:, :, 3] = np.clip(falloff * 255.0 * a, 0, 255).astype(np.uint8)
                surf = pygame.image.frombuffer(arr.tobytes(), (halo_dim, halo_dim), "RGBA")
                g_alphas.append(surf.convert_alpha(ref_surface))
            self._glow_sprites.append(g_alphas)

    def _generate_nebula_surface(
        self,
        w: int,
        h: int,
        ref_surface: pygame.Surface,
        primary: Tuple[int, int, int],
        secondary: Tuple[int, int, int],
        seed_offset: int,
        intensity: float,
    ) -> pygame.Surface:
        """Create a soft seamless procedural RGBA nebula cloud texture."""
        rng = np.random.default_rng(42026 + seed_offset)
        nw, nh = max(160, w // 4), max(90, h // 4)

        acc = np.zeros((nh, nw), dtype=np.float32)
        for grid_div, weight in ((4, 0.50), (8, 0.30), (16, 0.20)):
            gw = max(4, nw // grid_div)
            gh = max(4, nh // grid_div)
            coarse = rng.random((gh, gw), dtype=np.float32)
            up = cv2.resize(coarse, (nw, nh), interpolation=cv2.INTER_CUBIC)
            acc += up * weight

        yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float32)
        nx = (xx / nw - 0.5) * 2.0
        ny = (yy / nh - 0.5) * 2.0
        vignette = np.clip(1.0 - 0.50 * (nx * nx + ny * ny), 0.0, 1.0)
        density = np.clip((acc - 0.36) * 2.1, 0.0, 1.0) ** 1.5
        density = cv2.GaussianBlur(density * vignette, (0, 0), sigmaX=11.0, sigmaY=11.0)

        mix = cv2.GaussianBlur(acc, (0, 0), sigmaX=9.0, sigmaY=9.0)
        rgba = np.zeros((nh, nw, 4), dtype=np.uint8)
        for c in range(3):
            col = primary[c] * (1.0 - mix) + secondary[c] * mix
            rgba[:, :, c] = np.clip(col, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(density * intensity * 255.0, 0, 255).astype(np.uint8)

        small_surf = pygame.image.frombuffer(rgba.tobytes(), (nw, nh), "RGBA")
        return pygame.transform.smoothscale(small_surf, (w, h)).convert_alpha(ref_surface)

    def _ensure_resolution(self, surface: pygame.Surface) -> None:
        w, h = surface.get_size()
        if (w, h) == self._cached_size and self._base_gradient is not None:
            return

        self._cached_size = (w, h)
        self._build_star_sprites(surface)

        # Build deep-space gradient + atmospheric fog base
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx / max(1, w) - 0.5) * 2.0
        ny = (yy / max(1, h) - 0.5) * 2.0
        radial = np.clip(np.sqrt(nx * nx * 0.75 + ny * ny), 0.0, 1.25)
        center_glow = np.exp(-radial * radial * 2.1)
        horizon_fog = np.exp(-((ny - 0.08) ** 2) * 3.8) * 0.45

        c_black = self.colors["deep_black"]
        c_mid = self.colors["midnight_blue"]
        c_neb = self.colors["nebula_purple"]

        grad = np.zeros((h, w, 3), dtype=np.float32)
        for c in range(3):
            grad[:, :, c] = (
                c_black[c] * (1.0 - center_glow * 0.75)
                + c_mid[c] * (center_glow * 0.75 + horizon_fog * 0.35)
                + c_neb[c] * (center_glow * 0.22)
            )
        dither = self.rng.uniform(-0.8, 0.8, (h, w, 1)).astype(np.float32)
        grad_u8 = np.clip(grad + dither, 0, 255).astype(np.uint8)
        self._base_gradient = pygame.surfarray.make_surface(
            np.transpose(grad_u8, (1, 0, 2))
        ).convert(surface)

        self._nebula_layer_a = self._generate_nebula_surface(
            w,
            h,
            surface,
            primary=self.colors["nebula_purple"],
            secondary=self.colors["electric_violet"],
            seed_offset=101,
            intensity=0.34,
        )
        self._nebula_layer_b = self._generate_nebula_surface(
            w,
            h,
            surface,
            primary=self.colors["nebula_purple"],
            secondary=self.colors["cosmic_pink"],
            seed_offset=202,
            intensity=0.22,
        )

    def render(
        self,
        surface: pygame.Surface,
        time_sec: float,
        star_visibility: float = 1.0,
        nebula_visibility: float = 1.0,
        parallax_x: float = 0.0,
        parallax_y: float = 0.0,
    ) -> None:
        """Render deep-space gradient, drifting nebula clouds, and parallax starfield."""
        self._ensure_resolution(surface)
        w, h = self._cached_size

        # 1. Cosmic gradient & fog backdrop (fades up smoothly from pure black)
        env_vis = clamp(max(star_visibility * 0.85, nebula_visibility), 0.0, 1.0)
        if env_vis <= 0.01:
            surface.fill(self.colors["deep_black"])
            return

        if env_vis >= 0.99 and self._base_gradient is not None:
            surface.blit(self._base_gradient, (0, 0))
        elif self._base_gradient is not None:
            surface.fill(self.colors["deep_black"])
            self._base_gradient.set_alpha(int(255 * env_vis))
            surface.blit(self._base_gradient, (0, 0))
            self._base_gradient.set_alpha(255)

        # 2. Slowly drifting nebula clouds
        neb = clamp(nebula_visibility, 0.0, 1.0)
        if neb > 0.02 and self._nebula_layer_a is not None and self._nebula_layer_b is not None:
            self._nebula_layer_a.set_alpha(int(255 * neb))
            self._nebula_layer_b.set_alpha(int(255 * neb))
            drift_ax = int((time_sec * 4.5 + parallax_x * 16.0) % w)
            drift_ay = int((time_sec * 1.4 + parallax_y * 10.0) % h)
            for ox in (drift_ax - w, drift_ax):
                for oy in (drift_ay - h, drift_ay):
                    if -w < ox < w and -h < oy < h:
                        surface.blit(self._nebula_layer_a, (ox, oy))

            drift_bx = int((-time_sec * 3.1 + parallax_x * 26.0) % w)
            drift_by = int((time_sec * 2.0 + parallax_y * 18.0) % h)
            for ox in (drift_bx - w, drift_bx):
                for oy in (drift_by - h, drift_by):
                    if -w < ox < w and -h < oy < h:
                        surface.blit(self._nebula_layer_b, (ox, oy))

        # 3. Multi-depth twinkling starfield + distant glowing stars
        sv = clamp(star_visibility, 0.0, 1.0)
        if sv <= 0.01:
            return

        px = ((self._sx + (parallax_x * 0.015 + time_sec * 0.0012) * self._sdepth) % 1.0) * w
        py = ((self._sy + (parallax_y * 0.015 + time_sec * 0.0005) * self._sdepth) % 1.0) * h
        twinkle = 0.55 + 0.45 * np.sin(time_sec * self._sspeed + self._sphase)
        bright = np.clip(sv * twinkle * (0.45 + 0.55 * self._sdepth), 0.0, 1.0)

        a_idx = np.clip((bright * 3.99).astype(np.int32), 0, 3)
        sprites = self._star_sprites
        star_blits = [
            (sprites[sz][col][al], (x, y))
            for sz, col, al, x, y in zip(
                self._ssize.tolist(),
                self._scolor.tolist(),
                a_idx.tolist(),
                px.astype(np.int32).tolist(),
                py.astype(np.int32).tolist(),
            )
        ]
        surface.fblits(star_blits)

        # Distant glowing hero stars
        gx = ((self._gx + parallax_x * 0.025 * self._gdepth) % 1.0) * w - 9.0
        gy = ((self._gy + parallax_y * 0.025 * self._gdepth) % 1.0) * h - 9.0
        gtwinkle = 0.60 + 0.40 * np.sin(time_sec * 1.4 + self._gphase)
        ga_idx = np.clip((sv * gtwinkle * 3.99).astype(np.int32), 0, 3)
        g_sprites = self._glow_sprites
        glow_blits = [
            (g_sprites[col][al], (x, y))
            for col, al, x, y in zip(
                self._gcolor.tolist(),
                ga_idx.tolist(),
                gx.astype(np.int32).tolist(),
                gy.astype(np.int32).tolist(),
            )
        ]
        surface.fblits(glow_blits)


class ParticleRenderer:
    """Renders 22,000 cached multilingual text sprites with trails and bloom."""

    def __init__(
        self,
        sprite_bank: SpriteBank,
        bloom_enabled: bool = True,
        bloom_strength: float = 0.55,
        bloom_downsample: int = 6,
    ) -> None:
        self.sprite_bank = sprite_bank
        self.bloom_enabled = bloom_enabled
        self.bloom_strength = bloom_strength
        self.bloom_downsample = max(2, bloom_downsample)

        # Pre-bind lookup tables for ultra-fast inner loop lookup
        self._flat_surfaces = sprite_bank.flat_surfaces
        self._half_sizes = sprite_bank.half_sizes
        self._n_tiers = len(sprite_bank.tier_sizes)
        self._n_alphas = len(sprite_bank.alpha_levels)
        self._n_colors = len(sprite_bank.palette)
        self._stride_c = self._n_alphas
        self._stride_t = self._n_colors * self._n_alphas
        self._stride_p = self._n_tiers * self._stride_t

        self._last_drawn_count: int = 0
        self._bloom_size: Tuple[int, int] = (0, 0)
        self._bloom_a: pygame.Surface | None = None
        self._bloom_b: pygame.Surface | None = None
        self._bloom_up: pygame.Surface | None = None
        self._aura_size: int = 0
        self._aura_surf: pygame.Surface | None = None

    @property
    def last_drawn_count(self) -> int:
        """Number of particles drawn in the most recent `render_particles` call."""
        return self._last_drawn_count

    def _render_heart_aura(
        self,
        target_surface: pygame.Surface,
        intensity: float,
        zoom: float = 1.0,
        pan_x: float = 0.0,
        pan_y: float = 0.0,
    ) -> None:
        """Render a soft circular radial illumination behind the assembled heart words."""
        if intensity <= 0.01:
            return
        w, h = target_surface.get_size()
        diam = max(120, int(round(min(w, h) * 0.70 * clamp(zoom, 0.35, 3.0))))
        if self._aura_surf is None or abs(self._aura_size - diam) > 8:
            self._aura_size = diam
            yy, xx = np.mgrid[0:diam, 0:diam].astype(np.float32)
            r = np.sqrt(
                (xx - (diam - 1) * 0.5) ** 2 + (yy - (diam - 1) * 0.5) ** 2
            ) / (diam * 0.5)
            falloff = np.exp(-r * r * 3.8) * np.clip(1.0 - r, 0.0, 1.0)
            rgba = np.zeros((diam, diam, 4), dtype=np.uint8)
            rgba[:, :, 0] = 215
            rgba[:, :, 1] = 48
            rgba[:, :, 2] = 128
            rgba[:, :, 3] = np.clip(falloff * 68.0, 0, 255).astype(np.uint8)
            surf = pygame.image.frombuffer(rgba.tobytes(), (diam, diam), "RGBA")
            self._aura_surf = surf.convert_alpha(target_surface)

        unit = h * 0.5
        acx = int(round(w * 0.5 - pan_x * unit * zoom))
        acy = int(round(h * 0.5 - pan_y * unit * zoom))
        self._aura_surf.set_alpha(int(255 * clamp(intensity, 0.0, 1.0)))
        target_surface.blit(
            self._aura_surf,
            self._aura_surf.get_rect(center=(acx, acy)),
        )

    def render_particles(
        self,
        target_surface: pygame.Surface,
        system: ParticleSystem,
        bloom_boost: float = 1.0,
        draw_trails: bool = True,
        heart_aura: float = 0.0,
        zoom: float = 1.0,
        pan_x: float = 0.0,
        pan_y: float = 0.0,
        rot_yaw: float = 0.0,
        rot_pitch: float = 0.0,
        pivot_y: float = 0.0,
        rot_matrix: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = None,
    ) -> int:
        """
        Render all visible particles from `system` onto `target_surface`.

        Supports smooth 360-degree 3D trackball rotation (`rot_matrix` or
        `rot_yaw`/`rot_pitch`), camera `zoom`, and `(pan_x, pan_y)` offset.

        Returns:
            Count of visible particles rendered.
        """
        w, h = target_surface.get_size()
        if w <= 0 or h <= 0:
            return 0

        if heart_aura > 0.01:
            self._render_heart_aura(target_surface, heart_aura, zoom, pan_x, pan_y)

        cx = w * 0.5
        cy = h * 0.5
        unit = h * 0.5 * zoom  # Aspect-preserving projection scale with camera zoom

        has_mat = rot_matrix is not None and (
            abs(rot_matrix[0][0] - 1.0) > 1e-4
            or abs(rot_matrix[1][1] - 1.0) > 1e-4
            or abs(rot_matrix[2][2] - 1.0) > 1e-4
        )
        has_rot = has_mat or abs(rot_yaw) > 1e-4 or abs(rot_pitch) > 1e-4
        if has_mat and rot_matrix is not None:
            r00, r01, r02 = rot_matrix[0]
            r10, r11, r12 = rot_matrix[1]
            r20, r21, r22 = rot_matrix[2]

            x = system.pos[:, 0]
            y_up = -(system.pos[:, 1] - pivot_y)
            z = system.depth * 0.48

            x1 = x * r00 + y_up * r01 + z * r02
            y1_up = x * r10 + y_up * r11 + z * r12
            z2 = x * r20 + y_up * r21 + z * r22

            persp = 1.0 / np.clip(1.0 - z2 * 0.30, 0.48, 1.85)
            wx = x1 * persp
            wy = (-y1_up) * persp + pivot_y
            eff_depth = np.clip(z2 / 0.48, -1.0, 1.0).astype(np.float32)
        elif has_rot:
            x = system.pos[:, 0]
            y = system.pos[:, 1] - pivot_y
            z = system.depth * 0.48

            cos_y = float(np.cos(rot_yaw))
            sin_y = float(np.sin(rot_yaw))
            x1 = x * cos_y + z * sin_y
            z1 = -x * sin_y + z * cos_y

            cos_p = float(np.cos(rot_pitch))
            sin_p = float(np.sin(rot_pitch))
            y2 = y * cos_p - z1 * sin_p
            z2 = y * sin_p + z1 * cos_p

            persp = 1.0 / np.clip(1.0 - z2 * 0.30, 0.48, 1.85)
            wx = x1 * persp
            wy = y2 * persp + pivot_y
            eff_depth = np.clip(z2 / 0.48, -1.0, 1.0).astype(np.float32)
        else:
            wx = system.pos[:, 0]
            wy = system.pos[:, 1]
            eff_depth = system.depth

        sx = cx + (wx - pan_x) * unit
        sy = cy + (wy - pan_y) * unit

        # Frustum + opacity culling
        margin = 90.0 * max(1.0, zoom * 0.6)
        visible = (
            (system.opacity > 0.03)
            & (sx >= -margin)
            & (sx <= w + margin)
            & (sy >= -margin)
            & (sy <= h + margin)
        )
        vis_indices = np.flatnonzero(visible)
        count = len(vis_indices)
        self._last_drawn_count = count
        if count == 0:
            return 0

        # Back-to-front depth sort on visible particles only
        order = vis_indices[np.argsort(eff_depth[vis_indices], kind="quicksort")]

        # Optional subtle motion trails (active during Scene 3 gathering)
        if draw_trails and system.trail_intensity > 0.02 and not has_rot:
            self._render_trails(
                target_surface, system, order, cx, cy, unit, pan_x, pan_y
            )

        # Quantize scale & opacity to discrete SpriteBank tiers (zoom steps into larger crisp tiers)
        res_bias = (h / 720.0 - 1.0) * 0.14
        zoom_scale = 0.56 + 0.44 * zoom
        scale_vals = system.scale[order]
        opac_vals = system.opacity[order]

        # When heart has front & back showcase phrases, smoothly dim back-facing ones
        # and illuminate whichever side rotates to face the viewer.
        if np.any(system.is_heart_hero):
            hh_mask = system.is_heart_hero[order]
            if np.any(hh_mask):
                facing = np.clip((eff_depth[order[hh_mask]] + 0.15) / 0.55, 0.22, 1.0)
                opac_vals = opac_vals.copy()
                opac_vals[hh_mask] *= facing
                scale_vals = scale_vals.copy()
                scale_vals[hh_mask] *= 0.45 + 0.55 * facing

        tier_float = (scale_vals * zoom_scale + res_bias) * (self._n_tiers - 1.15)
        tiers = np.clip(tier_float.astype(np.int32), 0, self._n_tiers - 1)

        alphas = np.clip(
            (opac_vals * (self._n_alphas - 0.01)).astype(np.int32),
            0,
            self._n_alphas - 1,
        )
        phrases = system.phrase_idx[order]
        colors = np.clip(system.color_idx[order], 0, self._n_colors - 1)

        flat_idx = (
            phrases * self._stride_p
            + tiers * self._stride_t
            + colors * self._stride_c
            + alphas
        )

        hs = self._half_sizes[phrases, tiers]
        dst_x = (sx[order] - hs[:, 0]).astype(np.int32)
        dst_y = (sy[order] - hs[:, 1]).astype(np.int32)

        flat_surfaces = self._flat_surfaces
        blit_seq = [
            (flat_surfaces[idx], pos)
            for idx, pos in zip(
                flat_idx.tolist(), zip(dst_x.tolist(), dst_y.tolist())
            )
        ]

        target_surface.fblits(blit_seq)

        if self.bloom_enabled and self.bloom_strength * bloom_boost > 0.02:
            self._apply_fast_bloom(
                target_surface, strength=self.bloom_strength * bloom_boost
            )

        return count

    def _render_trails(
        self,
        target_surface: pygame.Surface,
        system: ParticleSystem,
        order: np.ndarray,
        cx: float,
        cy: float,
        unit: float,
        pan_x: float = 0.0,
        pan_y: float = 0.0,
    ) -> None:
        """Draw crisp luminous streaks behind fast-moving hero particles."""
        trail_mask = system.is_hero[order] | ((order % 5) == 0)
        trail_ids = order[trail_mask]
        if len(trail_ids) == 0:
            return

        x1 = (cx + (system.pos[trail_ids, 0] - pan_x) * unit).astype(np.int32)
        y1 = (cy + (system.pos[trail_ids, 1] - pan_y) * unit).astype(np.int32)
        x0 = (cx + (system.prev_pos[trail_ids, 0] - pan_x) * unit).astype(np.int32)
        y0 = (cy + (system.prev_pos[trail_ids, 1] - pan_y) * unit).astype(np.int32)

        dx = x1 - x0
        dy = y1 - y0
        moving = (dx * dx + dy * dy) > 4
        if not np.any(moving):
            return

        intensity = max(0.0, min(1.0, system.trail_intensity))
        palette = self.sprite_bank.palette
        c_ids = system.color_idx[trail_ids[moving]]

        for px0, py0, px1, py1, cid in zip(
            x0[moving].tolist(),
            y0[moving].tolist(),
            x1[moving].tolist(),
            y1[moving].tolist(),
            c_ids.tolist(),
        ):
            base_rgb = palette[cid]
            col = (
                int(base_rgb[0] * 0.45 * intensity),
                int(base_rgb[1] * 0.45 * intensity),
                int(base_rgb[2] * 0.45 * intensity),
            )
            pygame.draw.line(target_surface, col, (px0, py0), (px1, py1), 1)

    def _apply_fast_bloom(
        self,
        surface: pygame.Surface,
        strength: float,
        cutoff: int = 44,
    ) -> None:
        """
        Compute a real-time (< 1 ms) soft glow pass using pure-C Pygame
        downsampled box blur and additive RGB compositing.
        """
        w, h = surface.get_size()
        ds = max(8, self.bloom_downsample)
        bw = max(64, w // ds)
        bh = max(36, h // ds)

        if (
            self._bloom_size != (w, h)
            or self._bloom_a is None
            or self._bloom_b is None
            or self._bloom_up is None
        ):
            self._bloom_size = (w, h)
            self._bloom_a = pygame.Surface((bw, bh)).convert(surface)
            self._bloom_b = pygame.Surface((bw, bh)).convert(surface)
            self._bloom_up = pygame.Surface((w, h)).convert(surface)

        pygame.transform.scale(surface, (bw, bh), self._bloom_a)
        self._bloom_a.fill((cutoff, cutoff, cutoff), special_flags=pygame.BLEND_RGB_SUB)
        pygame.transform.box_blur(
            self._bloom_a, 3, repeat_edge_pixels=False, dest_surface=self._bloom_b
        )
        mul = max(0, min(255, int(round(strength * 255.0))))
        if mul < 255:
            self._bloom_b.fill((mul, mul, mul), special_flags=pygame.BLEND_RGB_MULT)

        pygame.transform.scale(self._bloom_b, (w, h), self._bloom_up)
        surface.blit(self._bloom_up, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
