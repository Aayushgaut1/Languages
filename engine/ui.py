"""
Minimal, discreet cinematic UI overlay for "22,000 Ways to Say I Love You".

Includes:
- Elegant Start Screen ("Begin Journey" button + title & tagline)
- Auto-hiding bottom HUD bar (reappears on mouse movement or when paused)
- Progress bar with 5-scene timeline markers & current scene label
- Controls for Pause/Resume, Replay, Mute/Unmute, Speed, Fullscreen, and Exit
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import pygame

import config
from engine.animation_controller import AnimationController
from scenes.base_scene import render_glowing_text_surface
from utils.helpers import clamp, smoothstep


@dataclass
class _UIButton:
    """Clickable pill button inside the minimal HUD."""

    action: str
    label: str
    rect: pygame.Rect
    accent: bool = False


class CinematicUI:
    """Manages Start Screen, auto-hiding HUD bar, and mouse/button events."""

    SPEED_STEPS: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)

    def __init__(self, app_cfg: config.AppConfig) -> None:
        self.app_cfg = app_cfg
        self._hud_alpha: float = 1.0
        self._idle_mouse_sec: float = 0.0
        self._last_mouse_pos: Tuple[int, int] = (-1, -1)

        self._title_font = pygame.font.SysFont("segoeui", 13, bold=True)
        self._btn_font = pygame.font.SysFont("segoeui", 13)
        self._hint_font = pygame.font.SysFont("segoeui", 12)

        self._cached_start_h: int = 0
        self._start_title: Optional[pygame.Surface] = None
        self._start_sub: Optional[pygame.Surface] = None
        self._start_btn_rect: pygame.Rect = pygame.Rect(0, 0, 210, 46)
        self._buttons: List[_UIButton] = []

    def notify_activity(self) -> None:
        """Reveal the discreet HUD temporarily after mouse/key activity."""
        self._idle_mouse_sec = 0.0

    def update(
        self,
        dt: float,
        controller: AnimationController,
    ) -> None:
        """Handle smooth auto-hide fading of the bottom control bar."""
        mpos = pygame.mouse.get_pos()
        if mpos != self._last_mouse_pos:
            self._last_mouse_pos = mpos
            self._idle_mouse_sec = 0.0
        else:
            self._idle_mouse_sec += dt

        # Keep HUD visible on start screen, when paused, or when hovering bottom area
        surf = pygame.display.get_surface()
        hovering_bar = False
        if surf is not None:
            _, sh = surf.get_size()
            hovering_bar = mpos[1] >= sh - 92

        should_show = (
            (not controller.started)
            or controller.paused
            or hovering_bar
            or (self._idle_mouse_sec < 2.8)
        )
        target_alpha = 1.0 if should_show else 0.0
        rate = 5.0 if should_show else 2.2
        self._hud_alpha += (target_alpha - self._hud_alpha) * min(1.0, dt * rate)

    def handle_click(
        self,
        pos: Tuple[int, int],
        controller: AnimationController,
    ) -> Optional[str]:
        """
        Test whether a mouse click hit any active UI button.

        Returns:
            Action string ('start', 'pause', 'replay', 'mute', 'speed',
            'fullscreen', 'exit') or None.
        """
        self.notify_activity()

        if not controller.started:
            if self._start_btn_rect.collidepoint(pos):
                return "start"
            for btn in self._buttons:
                if btn.rect.collidepoint(pos) and btn.action in (
                    "mute",
                    "fullscreen",
                    "exit",
                ):
                    return btn.action
            return None

        if self._hud_alpha < 0.15:
            return None

        for btn in self._buttons:
            if btn.rect.collidepoint(pos):
                return btn.action
        return None

    def _ensure_start_typography(self, screen_h: int) -> None:
        if screen_h == self._cached_start_h and self._start_title is not None:
            return
        self._cached_start_h = screen_h
        scale = screen_h / 720.0
        self._start_title = render_glowing_text_surface(
            self.app_cfg.intro_title,
            pixel_size=max(26, int(round(42 * scale))),
            color=self.app_cfg.colors["soft_white"],
            glow_color=self.app_cfg.colors["electric_violet"],
            font_candidates=("segoeuil.ttf", "segoeui.ttf", "arial.ttf"),
            letter_spacing=max(2, int(round(4 * scale))),
            glow_radius=6.5 * scale,
        )
        self._start_sub = render_glowing_text_surface(
            "22,000 expressions. Countless languages. One feeling.",
            pixel_size=max(14, int(round(20 * scale))),
            color=self.app_cfg.colors["rose_pink"],
            glow_color=self.app_cfg.colors["cosmic_pink"],
            font_candidates=("segoeuii.ttf", "georgiai.ttf", "segoeui.ttf"),
            letter_spacing=max(1, int(round(1 * scale))),
            glow_radius=4.0 * scale,
        )

    def render(
        self,
        surface: pygame.Surface,
        controller: AnimationController,
        muted: bool,
        fullscreen: bool,
    ) -> None:
        """Draw the Start Screen (if idle) and the discreet control bar."""
        w, h = surface.get_size()
        if not controller.started:
            self._render_start_screen(surface, w, h)

        self._build_hud_buttons(w, h, controller, muted, fullscreen)
        if self._hud_alpha > 0.03:
            self._render_hud_bar(surface, w, h, controller)

    def _render_start_screen(
        self,
        surface: pygame.Surface,
        w: int,
        h: int,
    ) -> None:
        self._ensure_start_typography(h)
        if self._start_title is not None:
            surface.blit(
                self._start_title,
                self._start_title.get_rect(center=(w // 2, int(h * 0.37))),
            )
        if self._start_sub is not None:
            surface.blit(
                self._start_sub,
                self._start_sub.get_rect(center=(w // 2, int(h * 0.46))),
            )

        # Glowing Start Animation button
        btn_w, btn_h = 228, 48
        self._start_btn_rect = pygame.Rect(
            w // 2 - btn_w // 2, int(h * 0.56), btn_w, btn_h
        )
        hovered = self._start_btn_rect.collidepoint(pygame.mouse.get_pos())

        btn_surf = pygame.Surface((btn_w, btn_h), pygame.SRCALPHA)
        fill_col = (255, 79, 145, 72 if hovered else 42)
        border_col = (255, 141, 184, 230 if hovered else 165)
        pygame.draw.rect(btn_surf, fill_col, (0, 0, btn_w, btn_h), border_radius=24)
        pygame.draw.rect(
            btn_surf, border_col, (0, 0, btn_w, btn_h), width=2, border_radius=24
        )
        surface.blit(btn_surf, self._start_btn_rect.topleft)

        label_font = pygame.font.SysFont("segoeui", 16, bold=True)
        txt = label_font.render("Start Animation", True, self.app_cfg.colors["soft_white"])
        surface.blit(txt, txt.get_rect(center=self._start_btn_rect.center))

        hint = self._hint_font.render(
            "Press SPACE or click Start Animation  |  F11 Fullscreen  |  M Mute",
            True,
            (185, 165, 205),
        )
        surface.blit(hint, hint.get_rect(center=(w // 2, int(h * 0.56) + 70)))

    def _build_hud_buttons(
        self,
        w: int,
        h: int,
        controller: AnimationController,
        muted: bool,
        fullscreen: bool,
    ) -> None:
        self._buttons.clear()
        bar_y = h - 46

        specs: List[Tuple[str, str, int, bool]] = []
        if controller.started:
            if controller.user_adjusted_camera:
                specs.append(("reset_zoom", f"Reset {controller.zoom:.1f}x", 90, False))
            pause_label = "Resume" if controller.paused else "Pause"
            specs.append(("pause", pause_label, 78, controller.paused))
            specs.append(("replay", "Replay", 72, False))
            specs.append(("speed", f"{controller.speed:.2g}x", 56, False))
        else:
            specs.append(("start", "Start", 72, True))

        specs.append(("mute", "Unmute" if muted else "Mute", 72, muted))
        specs.append(("fullscreen", "Windowed" if fullscreen else "Fullscreen", 92, False))
        specs.append(("exit", "Exit", 58, False))

        gap = 8
        total_w = sum(item[2] for item in specs) + gap * (len(specs) - 1)
        x = w - 22 - total_w
        for action, label, bw, accent in specs:
            rect = pygame.Rect(x, bar_y, bw, 28)
            self._buttons.append(_UIButton(action=action, label=label, rect=rect, accent=accent))
            x += bw + gap

    def _render_hud_bar(
        self,
        surface: pygame.Surface,
        w: int,
        h: int,
        controller: AnimationController,
    ) -> None:
        alpha = clamp(self._hud_alpha, 0.0, 1.0)
        bar_h = 68
        bar_surf = pygame.Surface((w, bar_h), pygame.SRCALPHA)

        # Subtle dark translucent scrim at the very bottom
        pygame.draw.rect(bar_surf, (6, 8, 22, int(145 * alpha)), (0, 0, w, bar_h))
        pygame.draw.line(
            bar_surf, (167, 123, 255, int(45 * alpha)), (0, 0), (w, 0), 1
        )

        # Progress bar across top of HUD (only active once started)
        if controller.started:
            prog_x = 22
            prog_w = max(120, w - 44)
            prog_y = 10
            pygame.draw.rect(
                bar_surf,
                (255, 255, 255, int(35 * alpha)),
                (prog_x, prog_y, prog_w, 4),
                border_radius=2,
            )
            fill_w = int(prog_w * controller.global_progress)
            if fill_w > 0:
                pygame.draw.rect(
                    bar_surf,
                    (255, 79, 145, int(215 * alpha)),
                    (prog_x, prog_y, fill_w, 4),
                    border_radius=2,
                )

            # Scene boundary ticks
            acc_t = 0.0
            for s in controller.scenes[:-1]:
                acc_t += s.duration
                tx = prog_x + int(prog_w * (acc_t / controller.total_duration))
                pygame.draw.line(
                    bar_surf,
                    (255, 240, 245, int(90 * alpha)),
                    (tx, prog_y - 2),
                    (tx, prog_y + 5),
                    1,
                )

            # Left label: Scene name & timestamp
            cur_sec = min(controller.total_time, controller.total_duration)
            status_txt = (
                f"{controller.current_scene.name}   •   "
                f"{cur_sec:04.1f}s / {controller.total_duration:04.1f}s"
            )
            if controller.paused:
                status_txt += "   [PAUSED]"
            lbl = self._title_font.render(status_txt, True, (240, 224, 238))
            lbl.set_alpha(int(230 * alpha))
            bar_surf.blit(lbl, (22, 26))

            hint = self._hint_font.render(
                "Drag: 360° Rotate  •  Scroll: Zoom  •  Right-Drag: Pan  •  T: Auto-Spin  •  0: Reset  •  SPACE Pause",
                True,
                (170, 155, 195),
            )
            hint.set_alpha(int(175 * alpha))
            bar_surf.blit(hint, (22, 46))

        # Render right-aligned pill buttons
        mpos = pygame.mouse.get_pos()
        for btn in self._buttons:
            local_rect = pygame.Rect(
                btn.rect.x, btn.rect.y - (h - bar_h), btn.rect.w, btn.rect.h
            )
            hovered = btn.rect.collidepoint(mpos)
            if btn.accent:
                bg = (255, 79, 145, int((95 if hovered else 65) * alpha))
                bd = (255, 141, 184, int(220 * alpha))
            else:
                bg = (28, 22, 56, int((185 if hovered else 125) * alpha))
                bd = (167, 123, 255, int((180 if hovered else 95) * alpha))

            pygame.draw.rect(bar_surf, bg, local_rect, border_radius=14)
            pygame.draw.rect(bar_surf, bd, local_rect, width=1, border_radius=14)

            txt = self._btn_font.render(btn.label, True, (255, 240, 245))
            txt.set_alpha(int(235 * alpha))
            bar_surf.blit(txt, txt.get_rect(center=local_rect.center))

        surface.blit(bar_surf, (0, h - bar_h))
