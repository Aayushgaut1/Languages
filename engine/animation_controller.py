"""
Timeline state machine and scene orchestrator for "22,000 Ways to Say I Love You".

Separates simulation state progression (`update`) from frame rendering (`render`),
tracks overall and per-scene progress, supports pause/resume, replay, playback
speed control, and synchronized audio event hooks.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import pygame

import config
from engine.particle_system import ParticleSystem
from engine.renderer import ParticleRenderer, SpaceBackdrop
from scenes.base_scene import BaseScene, SceneRenderState
from scenes.final_reveal import FinalRevealScene
from scenes.galaxy import GalaxyScene
from scenes.gathering import GatheringScene
from scenes.heart_formation import HeartFormationScene
from scenes.intro import IntroScene
from utils.helpers import clamp

Quat = Tuple[float, float, float, float]
Mat3 = Tuple[
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
]
_IDENT_QUAT: Quat = (1.0, 0.0, 0.0, 0.0)


def _quat_normalize(q: Quat) -> Quat:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return _IDENT_QUAT
    inv = 1.0 / n
    return (w * inv, x * inv, y * inv, z * inv)


def _quat_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_from_axis_angle(ax: float, ay: float, az: float, angle: float) -> Quat:
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-8 or abs(angle) < 1e-8:
        return _IDENT_QUAT
    half = 0.5 * angle
    s = math.sin(half) / norm
    return (math.cos(half), ax * s, ay * s, az * s)


def _quat_nlerp(a: Quat, b: Quat, t: float) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    if aw * bw + ax * bx + ay * by + az * bz < 0.0:
        bw, bx, by, bz = -bw, -bx, -by, -bz
    u = clamp(t, 0.0, 1.0)
    return _quat_normalize((
        aw + (bw - aw) * u,
        ax + (bx - ax) * u,
        ay + (by - ay) * u,
        az + (bz - az) * u,
    ))


def _quat_to_mat3(q: Quat) -> Mat3:
    w, x, y, z = _quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def _arcball_vec(pos: Tuple[float, float], screen_size: Tuple[int, int]) -> Tuple[float, float, float]:
    """Project screen coordinates onto a right-handed virtual trackball sphere."""
    w, h = screen_size
    radius = max(120.0, 0.34 * float(min(w, h)))
    nx = (pos[0] - w * 0.5) / radius
    ny = -(pos[1] - h * 0.5) / radius
    r2 = nx * nx + ny * ny
    if r2 <= 1.0:
        return (nx, ny, math.sqrt(1.0 - r2))
    inv = 1.0 / math.sqrt(r2)
    return (nx * inv, ny * inv, 0.0)


class AnimationController:
    """Orchestrates all 5 cinematic scenes across the full animation timeline."""

    def __init__(
        self,
        app_cfg: config.AppConfig,
        system: ParticleSystem,
        backdrop: SpaceBackdrop,
        renderer: ParticleRenderer,
        auto_start: bool = False,
    ) -> None:
        self.app_cfg = app_cfg
        self.system = system
        self.backdrop = backdrop
        self.renderer = renderer
        self.state = SceneRenderState()

        self.scenes: List[BaseScene] = [
            IntroScene(app_cfg),
            GalaxyScene(app_cfg),
            GatheringScene(app_cfg),
            HeartFormationScene(app_cfg),
            FinalRevealScene(app_cfg),
        ]

        self.total_duration: float = sum(s.duration for s in self.scenes)
        self.started: bool = auto_start
        self.paused: bool = False
        self.finished: bool = False
        self.speed: float = clamp(float(app_cfg.animation_speed), 0.25, 4.0)

        self.scene_index: int = 0
        self.scene_time: float = 0.0
        self.total_time: float = 0.0
        self.idle_time: float = 0.0

        # Audio / event sync flags cleared each frame
        self.entered_scene_index: int | None = None
        self.heartbeat_triggered: bool = False

        # Smooth interactive camera 360° 3D trackball rotation, zoom & pan
        self.zoom: float = 1.0
        self.target_zoom: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.target_pan_x: float = 0.0
        self.target_pan_y: float = 0.0
        self.rot_quat: Quat = _IDENT_QUAT
        self.target_rot_quat: Quat = _IDENT_QUAT
        self.auto_rotate: bool = True
        self.is_interacting: bool = False
        self.user_adjusted_camera: bool = False

        if self.started:
            self.scenes[0].enter(self.system, self.state)
            self.entered_scene_index = 0
        else:
            self._prepare_title_idle_state()

    def _prepare_title_idle_state(self) -> None:
        """Set a serene starry backdrop while waiting on the Start screen."""
        self.system.reset()
        self.system.opacity[:] = 0.0
        self.state.star_visibility = 0.75
        self.state.nebula_visibility = 0.35
        self.state.bloom_boost = 0.85
        self.state.heart_glow_center = 0.0

    @property
    def current_scene(self) -> BaseScene:
        return self.scenes[self.scene_index]

    @property
    def scene_progress(self) -> float:
        return clamp(self.scene_time / self.current_scene.duration, 0.0, 1.0)

    @property
    def global_progress(self) -> float:
        if self.total_duration <= 0.0:
            return 0.0
        return clamp(self.total_time / self.total_duration, 0.0, 1.0)

    def start(self) -> None:
        """Start the animation from Scene 1."""
        self.started = True
        self.paused = False
        self.finished = False
        self.scene_index = 0
        self.scene_time = 0.0
        self.total_time = 0.0
        self.scenes[0].enter(self.system, self.state)
        self.entered_scene_index = 0

    def replay(self) -> None:
        """Restart the full animation immediately from Scene 1."""
        self.reset_camera()
        self.start()

    def toggle_pause(self) -> bool:
        """Toggle pause/resume when animation is active; returns new pause state."""
        if not self.started:
            self.start()
            return False
        self.paused = not self.paused
        return self.paused

    def set_speed(self, speed: float) -> None:
        """Adjust playback speed multiplier."""
        self.speed = clamp(float(speed), 0.25, 4.0)

    def zoom_at_screen_pos(
        self,
        wheel_steps: float,
        mouse_pos: tuple[int, int],
        screen_size: tuple[int, int],
    ) -> None:
        """Zoom smoothly toward the mouse cursor position."""
        if wheel_steps == 0:
            return
        w, h = screen_size
        if w <= 0 or h <= 0:
            return

        old_target = self.target_zoom
        factor = 1.16 ** wheel_steps
        new_target = clamp(old_target * factor, 0.45, 5.0)
        if abs(new_target - old_target) < 1e-5:
            return

        unit_old = h * 0.5 * old_target
        unit_new = h * 0.5 * new_target
        mx = mouse_pos[0] - w * 0.5
        my = mouse_pos[1] - h * 0.5
        world_x = self.target_pan_x + mx / unit_old
        world_y = self.target_pan_y + my / unit_old

        self.target_zoom = new_target
        self.target_pan_x = clamp(world_x - mx / unit_new, -1.6, 1.6)
        self.target_pan_y = clamp(world_y - my / unit_new, -1.2, 1.2)
        self.user_adjusted_camera = True

    def rotate_arcball(
        self,
        prev_pos: Tuple[float, float],
        cur_pos: Tuple[float, float],
        screen_size: tuple[int, int],
    ) -> None:
        """Rotate 360° smoothly via virtual 3D trackball (tumble + 360° circle spin)."""
        if abs(cur_pos[0] - prev_pos[0]) < 1e-3 and abs(cur_pos[1] - prev_pos[1]) < 1e-3:
            return
        v0 = _arcball_vec(prev_pos, screen_size)
        v1 = _arcball_vec(cur_pos, screen_size)
        dot = clamp(v0[0] * v1[0] + v0[1] * v1[1] + v0[2] * v1[2], -1.0, 1.0)
        cx = v0[1] * v1[2] - v0[2] * v1[1]
        cy = v0[2] * v1[0] - v0[0] * v1[2]
        cz = v0[0] * v1[1] - v0[1] * v1[0]
        cross_len = math.sqrt(cx * cx + cy * cy + cz * cz)
        if cross_len < 1e-7:
            return
        # Outside the virtual sphere perimeter, track mouse circle 1:1; inside, tumble 360° smoothly
        gain = 1.0 if (v0[2] == 0.0 and v1[2] == 0.0) else 1.8
        angle = gain * math.atan2(cross_len, dot)
        q_delta = _quat_from_axis_angle(cx, cy, cz, angle)
        self.target_rot_quat = _quat_normalize(_quat_mul(q_delta, self.target_rot_quat))
        self.user_adjusted_camera = True

    def rotate_by_pixels(
        self,
        dx_px: float,
        dy_px: float,
        screen_size: tuple[int, int],
    ) -> None:
        """Rotate the 3D scene freely 360 degrees in screen yaw/pitch with zero gimbal lock."""
        w, h = screen_size
        scale = max(240.0, float(min(w, h)))
        yaw_ang = (dx_px / scale) * 3.6
        pitch_ang = (dy_px / scale) * 3.6
        qy = _quat_from_axis_angle(0.0, 1.0, 0.0, yaw_ang)
        qx = _quat_from_axis_angle(1.0, 0.0, 0.0, pitch_ang)
        self.target_rot_quat = _quat_normalize(
            _quat_mul(_quat_mul(qy, qx), self.target_rot_quat)
        )
        self.user_adjusted_camera = True

    def roll_by_angle(self, angle_rad: float) -> None:
        """Rotate the 3D scene in a 360° circle around the screen Z-axis."""
        qz = _quat_from_axis_angle(0.0, 0.0, 1.0, angle_rad)
        self.target_rot_quat = _quat_normalize(_quat_mul(qz, self.target_rot_quat))
        self.user_adjusted_camera = True

    def pan_by_pixels(
        self,
        dx_px: float,
        dy_px: float,
        screen_size: tuple[int, int],
    ) -> None:
        """Pan camera smoothly by pixel delta."""
        _, h = screen_size
        if h <= 0:
            return
        unit = h * 0.5 * self.target_zoom
        self.target_pan_x = clamp(self.target_pan_x - dx_px / unit, -1.6, 1.6)
        self.target_pan_y = clamp(self.target_pan_y - dy_px / unit, -1.2, 1.2)
        self.user_adjusted_camera = True

    def toggle_auto_rotate(self) -> bool:
        """Toggle automatic continuous 360° turntable rotation during the heart reveal."""
        self.auto_rotate = not self.auto_rotate
        return self.auto_rotate

    def reset_camera(self) -> None:
        """Smoothly return 360° rotation, zoom (1.0x), and center pan."""
        self.target_zoom = 1.0
        self.target_pan_x = 0.0
        self.target_pan_y = 0.0
        self.target_rot_quat = _IDENT_QUAT
        self.user_adjusted_camera = False

    def update(self, raw_dt: float) -> None:
        """Advance simulation by `raw_dt` seconds (respecting pause & speed)."""
        self.entered_scene_index = None
        self.heartbeat_triggered = False

        clamped_dt = clamp(raw_dt, 0.0, 0.05)

        cam_blend = min(1.0, clamped_dt * 14.0)
        self.zoom += (self.target_zoom - self.zoom) * cam_blend
        self.pan_x += (self.target_pan_x - self.pan_x) * cam_blend
        self.pan_y += (self.target_pan_y - self.pan_y) * cam_blend
        self.rot_quat = _quat_nlerp(self.rot_quat, self.target_rot_quat, cam_blend)

        if not self.started:
            self.idle_time += clamped_dt
            self.state.parallax_x = float(pygame.math.Vector2(1, 0).rotate(self.idle_time * 4.0).x * 0.15)
            self.state.parallax_y = float(pygame.math.Vector2(0, 1).rotate(self.idle_time * 3.0).y * 0.10)
            return

        if self.paused:
            return

        dt = clamped_dt * self.speed
        self.scene_time += dt
        self.total_time += dt

        while (
            self.scene_time >= self.current_scene.duration
            and self.scene_index < len(self.scenes) - 1
        ):
            overflow = self.scene_time - self.current_scene.duration
            self.scene_index += 1
            self.scene_time = overflow
            self.current_scene.enter(self.system, self.state)
            self.entered_scene_index = self.scene_index

        if (
            self.scene_index == len(self.scenes) - 1
            and self.scene_time >= self.current_scene.duration
        ):
            self.finished = True

        progress = self.scene_progress
        self.current_scene.update(
            self.system,
            self.state,
            dt=dt,
            scene_time=self.scene_time,
            total_time=self.total_time,
            progress=progress,
        )

        # Continuous smooth 360° turntable rotation during Scene 4 & Scene 5
        if self.auto_rotate and not self.is_interacting:
            from utils.helpers import smoothstep

            spin_speed = 0.0
            if isinstance(self.current_scene, HeartFormationScene):
                spin_speed = 0.42 * smoothstep(clamp((progress - 0.35) / 0.45, 0.0, 1.0))
            elif isinstance(self.current_scene, FinalRevealScene):
                spin_speed = 0.42 + 0.14 * smoothstep(clamp(progress / 0.25, 0.0, 1.0))
            if spin_speed > 0.0:
                q_auto = _quat_from_axis_angle(0.0, 1.0, 0.0, spin_speed * dt)
                self.target_rot_quat = _quat_normalize(_quat_mul(q_auto, self.target_rot_quat))

        if isinstance(self.current_scene, FinalRevealScene):
            self.heartbeat_triggered = self.current_scene.beat_triggered_this_frame

    def render(self, surface: pygame.Surface) -> int:
        """Render deep space, all visible particles, and active scene overlays."""
        t_visual = self.total_time if self.started else self.idle_time
        rot_mat = _quat_to_mat3(self.rot_quat)
        self.backdrop.render(
            surface,
            time_sec=t_visual,
            star_visibility=self.state.star_visibility,
            nebula_visibility=self.state.nebula_visibility,
            parallax_x=self.state.parallax_x - self.pan_x * 0.35 + rot_mat[0][2] * 0.35,
            parallax_y=self.state.parallax_y - self.pan_y * 0.35 - rot_mat[1][2] * 0.35,
        )

        drawn = 0
        if self.started:
            pivot_y = 0.0
            if isinstance(self.current_scene, FinalRevealScene):
                from utils.helpers import smoothstep

                pivot_y = -0.09 * smoothstep(clamp(self.scene_progress / 0.28, 0.0, 1.0))

            drawn = self.renderer.render_particles(
                surface,
                self.system,
                bloom_boost=self.state.bloom_boost,
                heart_aura=self.state.heart_glow_center,
                zoom=self.zoom,
                pan_x=self.pan_x,
                pan_y=self.pan_y,
                rot_matrix=rot_mat,
                pivot_y=pivot_y,
            )
            self.current_scene.render_overlay(
                surface,
                scene_time=self.scene_time,
                total_time=self.total_time,
                progress=self.scene_progress,
            )
        return drawn
