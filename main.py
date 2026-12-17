"""
Entry point for "22,000 Ways to Say I Love You".

Interactive Controls:
  SPACE : Start / Pause / Resume
  R     : Replay from Scene 1
  M     : Mute / Unmute audio
  F11   : Toggle Fullscreen
  ESC   : Exit

CLI Options:
  --autoplay              Skip Start screen and launch directly into Scene 1.
  --check                 Verify dependencies, directories, and configuration.
  --verify-typography     Validate the 100+ language dataset and SpriteBank.
  --benchmark-particles   Benchmark 22,000 particles across 120 simulated frames.
  --verify-scenes-1-2     Simulate and save screenshots for Scene 1 & Scene 2.
  --verify-scenes-3-4     Verify heart math and capture Scene 3 & Scene 4.
  --verify-full-timeline  Run full 5-scene AnimationController verification.
  --verify-audio-ui       Verify procedural WAV synthesis, AudioEngine & CinematicUI.
  --export                Export full 1080p MP4 video with synchronized audio.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import config
from engine.animation_controller import AnimationController
from engine.audio import AudioEngine
from engine.exporter import export_animation_mp4
from engine.particle_system import ParticleSystem
from engine.physics import step_orbital_galaxy, update_depth_and_twinkle
from engine.renderer import ParticleRenderer, SpaceBackdrop
from engine.ui import CinematicUI
from scenes.base_scene import SceneRenderState
from scenes.galaxy import GalaxyScene
from scenes.gathering import GatheringScene
from scenes.heart_formation import HeartFormationScene
from scenes.intro import IntroScene
from utils.heart_math import generate_heart_targets, heart_implicit_value
from utils.helpers import verify_dependencies
from utils.typography import (
    MultilingualTextRenderer,
    SpriteBank,
    compute_particle_distribution,
    generate_typography_contact_sheet,
    load_translations,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="22,000 Ways to Say I Love You - Cinematic Galaxy Heart"
    )
    parser.add_argument(
        "--autoplay",
        action="store_true",
        help="Skip the Start screen and begin Scene 1 immediately.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify dependencies, directories, and configuration, then exit.",
    )
    parser.add_argument(
        "--verify-typography",
        action="store_true",
        help="Validate multilingual dataset, render contact sheet, and build SpriteBank.",
    )
    parser.add_argument(
        "--benchmark-particles",
        action="store_true",
        help="Benchmark 22,000 live text particles across 120 simulated frames.",
    )
    parser.add_argument(
        "--verify-scenes-1-2",
        action="store_true",
        help="Simulate and save screenshots for Scene 1 (Intro) and Scene 2 (Galaxy).",
    )
    parser.add_argument(
        "--verify-scenes-3-4",
        action="store_true",
        help="Verify heart math and capture Scene 3 (Gathering) & Scene 4 (Heart).",
    )
    parser.add_argument(
        "--verify-full-timeline",
        action="store_true",
        help="Step through all 5 scenes with AnimationController and save Scene 5 frames.",
    )
    parser.add_argument(
        "--verify-audio-ui",
        action="store_true",
        help="Verify procedural audio synthesis, AudioEngine sync, and UI controls.",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export the animation offline to a 1080p MP4 video file.",
    )
    parser.add_argument(
        "--export-fps",
        type=int,
        default=config.EXPORT_CONFIG.fps,
        choices=(30, 60),
        help="Frame rate for MP4 export (30 or 60).",
    )
    parser.add_argument(
        "--export-out",
        type=Path,
        default=None,
        help="Optional output path for exported MP4.",
    )
    parser.add_argument(
        "--export-seconds",
        type=float,
        default=None,
        help="Optional duration cap in seconds (useful for quick test exports).",
    )
    return parser.parse_args()


def run_typography_verification(app_cfg: config.AppConfig) -> int:
    """Validate dataset, render contact sheet, and test Pygame SpriteBank build."""
    import pygame

    t0 = time.perf_counter()
    entries, rules, report = load_translations()
    distribution = compute_particle_distribution(entries, app_cfg.particle_count)

    print("Dataset Validation Passed:")
    print(f"  - Verified entries: {report.total_entries}")
    print(f"  - Unique languages: {report.unique_languages}")
    print(f"  - Writing scripts: {report.scripts_used}")
    print(f"  - RTL expressions: {report.rtl_entries}")
    print(f"  - Total particle assignments: {len(distribution):,}")

    text_renderer = MultilingualTextRenderer(rules)
    contact_path = config.SCREENSHOTS_DIR / "typography_verification.png"
    covered, missing_ids = generate_typography_contact_sheet(
        entries, text_renderer, contact_path
    )
    print(f"  - Font glyph coverage: {covered}/{len(entries)} (missing: {missing_ids})")
    print(f"  - Contact sheet saved: {contact_path}")

    pygame.init()
    pygame.display.set_mode((320, 180), pygame.HIDDEN)
    t_bank = time.perf_counter()
    bank = SpriteBank(entries, text_renderer, app_cfg.colors)
    bank_elapsed = time.perf_counter() - t_bank
    pygame.quit()

    print(
        f"  - SpriteBank cached {bank.total_surfaces:,} Pygame surfaces "
        f"in {bank_elapsed:.2f}s (total verification {time.perf_counter() - t0:.2f}s)"
    )
    return 0 if covered == len(entries) else 1


def run_particle_benchmark(app_cfg: config.AppConfig) -> int:
    """Benchmark 22,000-particle physics + batch rendering and save a sample frame."""
    import pygame

    entries, rules, _ = load_translations()
    text_renderer = MultilingualTextRenderer(rules)

    pygame.init()
    w, h = app_cfg.window_width, app_cfg.window_height
    pygame.display.set_mode((w, h), pygame.HIDDEN)
    surface = pygame.Surface((w, h)).convert()

    t_bank = time.perf_counter()
    bank = SpriteBank(entries, text_renderer, app_cfg.colors)
    print(f"SpriteBank built ({bank.total_surfaces:,} surfaces) in {time.perf_counter() - t_bank:.2f}s")

    system = ParticleSystem(entries, count=app_cfg.particle_count)
    renderer = ParticleRenderer(bank, bloom_enabled=True, bloom_strength=0.36)

    sample_p = system.get_particle(0).to_particle()
    print(
        f"Sample Particle[0]: lang={sample_p.language_id}, text='{sample_p.text}', "
        f"pos=({sample_p.x:.3f}, {sample_p.y:.3f})"
    )

    frames = 120
    sim_total = 0.0
    ren_total = 0.0
    drawn_counts = []

    for frame in range(frames):
        t_sec = frame / 60.0
        t_s0 = time.perf_counter()
        step_orbital_galaxy(system, dt=1.0 / 60.0, time_sec=t_sec)
        update_depth_and_twinkle(system, time_sec=t_sec, visibility_scale=1.0)
        sim_total += time.perf_counter() - t_s0

        surface.fill(app_cfg.colors["deep_black"])
        t_r0 = time.perf_counter()
        drawn = renderer.render_particles(surface, system)
        ren_total += time.perf_counter() - t_r0
        drawn_counts.append(drawn)

    shot_path = config.SCREENSHOTS_DIR / "particles_stage3.png"
    pygame.image.save(surface, str(shot_path))
    pygame.quit()

    avg_sim_ms = (sim_total / frames) * 1000.0
    avg_ren_ms = (ren_total / frames) * 1000.0
    total_ms = avg_sim_ms + avg_ren_ms
    est_fps = 1000.0 / total_ms if total_ms > 0 else 0.0

    print(f"Benchmark ({w}x{h}, {system.count:,} particles, {frames} frames):")
    print(f"  - Visible particles/frame avg: {sum(drawn_counts) // len(drawn_counts):,}")
    print(f"  - Avg physics step: {avg_sim_ms:.2f} ms")
    print(f"  - Avg render + bloom: {avg_ren_ms:.2f} ms")
    print(f"  - Total frame time: {total_ms:.2f} ms (~{est_fps:.1f} FPS)")
    print(f"  - Sample frame saved: {shot_path}")
    return 0


def run_scenes_1_2_verification(app_cfg: config.AppConfig) -> int:
    """Simulate Scene 1 and Scene 2 and save visual verification screenshots."""
    import pygame

    entries, rules, _ = load_translations()
    text_renderer = MultilingualTextRenderer(rules)

    pygame.init()
    w, h = app_cfg.window_width, app_cfg.window_height
    pygame.display.set_mode((w, h), pygame.HIDDEN)
    surface = pygame.Surface((w, h)).convert()

    bank = SpriteBank(entries, text_renderer, app_cfg.colors)
    system = ParticleSystem(entries, count=app_cfg.particle_count)
    backdrop = SpaceBackdrop(app_cfg.colors)
    renderer = ParticleRenderer(bank, bloom_enabled=True, bloom_strength=0.36)
    state = SceneRenderState()

    intro = IntroScene(app_cfg)
    galaxy = GalaxyScene(app_cfg)

    dt = 1.0 / 30.0
    total_t = 0.0

    intro.enter(system, state)
    s1_steps = int(round(intro.duration / dt))
    for step in range(s1_steps):
        scene_t = step * dt
        total_t += dt
        progress = min(1.0, scene_t / intro.duration)
        intro.update(system, state, dt, scene_t, total_t, progress)
        if step == s1_steps // 2:
            backdrop.render(
                surface,
                total_t,
                state.star_visibility,
                state.nebula_visibility,
                state.parallax_x,
                state.parallax_y,
            )
            drawn1 = renderer.render_particles(surface, system, bloom_boost=state.bloom_boost)
            intro.render_overlay(surface, scene_t, total_t, progress)
            p1 = config.SCREENSHOTS_DIR / "scene1_intro_stage4.png"
            pygame.image.save(surface, str(p1))
            print(f"Scene 1 frame saved ({drawn1:,} early particles visible): {p1}")

    galaxy.enter(system, state)
    s2_steps = int(round(galaxy.duration / dt))
    for step in range(s2_steps):
        scene_t = step * dt
        total_t += dt
        progress = min(1.0, scene_t / galaxy.duration)
        galaxy.update(system, state, dt, scene_t, total_t, progress)
        if step == int(s2_steps * 0.90):
            backdrop.render(
                surface,
                total_t,
                state.star_visibility,
                state.nebula_visibility,
                state.parallax_x,
                state.parallax_y,
            )
            drawn2 = renderer.render_particles(surface, system, bloom_boost=state.bloom_boost)
            galaxy.render_overlay(surface, scene_t, total_t, progress)
            p2 = config.SCREENSHOTS_DIR / "scene2_galaxy_stage4.png"
            pygame.image.save(surface, str(p2))
            print(f"Scene 2 frame saved ({drawn2:,} particles visible): {p2}")

    pygame.quit()
    return 0


def run_scenes_3_4_verification(app_cfg: config.AppConfig) -> int:
    """Verify mathematical heart targets and capture Scene 3 & Scene 4 frames."""
    import numpy as np
    import pygame

    entries, rules, _ = load_translations()
    text_renderer = MultilingualTextRenderer(rules)

    pygame.init()
    w, h = app_cfg.window_width, app_cfg.window_height
    pygame.display.set_mode((w, h), pygame.HIDDEN)
    surface = pygame.Surface((w, h)).convert()

    bank = SpriteBank(entries, text_renderer, app_cfg.colors)
    system = ParticleSystem(entries, count=app_cfg.particle_count)
    backdrop = SpaceBackdrop(app_cfg.colors)
    renderer = ParticleRenderer(bank, bloom_enabled=True, bloom_strength=0.36)
    state = SceneRenderState()

    t_heart = time.perf_counter()
    targets = generate_heart_targets(
        system.count, heart_size=app_cfg.heart_size, halo_mask=system.is_halo
    )
    heart_ms = (time.perf_counter() - t_heart) * 1000.0
    core = ~system.is_halo
    base_scale = 0.68 * app_cfg.heart_size
    persp = 1.0 + 0.035 * targets.depth[core]
    mx = targets.pos[core, 0] / (base_scale * persp)
    my = -(targets.pos[core, 1] - 0.03) / (base_scale * persp) + 0.10
    f_vals = heart_implicit_value(mx, my)
    inside_ratio = float(np.mean(f_vals <= 0.02))
    print(
        f"Heart Math Verified ({int(np.sum(core)):,} heart + {int(np.sum(system.is_halo)):,} halo "
        f"= {system.count:,} particles) in {heart_ms:.1f} ms | "
        f"inside implicit curve: {inside_ratio * 100:.2f}%"
    )

    scenes = [
        IntroScene(app_cfg),
        GalaxyScene(app_cfg),
        GatheringScene(app_cfg),
        HeartFormationScene(app_cfg),
    ]

    dt = 1.0 / 30.0
    total_t = 0.0

    for idx, scene in enumerate(scenes):
        scene.enter(system, state)
        steps = int(round(scene.duration / dt))
        for step in range(steps):
            scene_t = step * dt
            total_t += dt
            progress = min(1.0, scene_t / scene.duration)
            scene.update(system, state, dt, scene_t, total_t, progress)

            if idx == 2 and step == int(steps * 0.62):
                backdrop.render(
                    surface,
                    total_t,
                    state.star_visibility,
                    state.nebula_visibility,
                    state.parallax_x,
                    state.parallax_y,
                )
                drawn3 = renderer.render_particles(
                    surface,
                    system,
                    bloom_boost=state.bloom_boost,
                    heart_aura=state.heart_glow_center,
                )
                p3 = config.SCREENSHOTS_DIR / "scene3_gathering_stage5.png"
                pygame.image.save(surface, str(p3))
                print(f"Scene 3 frame saved ({drawn3:,} particles visible): {p3}")

            if idx == 3 and step == int(steps * 0.85):
                backdrop.render(
                    surface,
                    total_t,
                    state.star_visibility,
                    state.nebula_visibility,
                    state.parallax_x,
                    state.parallax_y,
                )
                drawn4 = renderer.render_particles(
                    surface,
                    system,
                    bloom_boost=state.bloom_boost,
                    heart_aura=state.heart_glow_center,
                )
                p4 = config.SCREENSHOTS_DIR / "scene4_heart_stage5.png"
                pygame.image.save(surface, str(p4))
                print(f"Scene 4 frame saved ({drawn4:,} particles visible): {p4}")

    pygame.quit()
    return 0


def run_full_timeline_verification(app_cfg: config.AppConfig) -> int:
    """Run all 5 scenes via AnimationController and verify Scene 5 reveal."""
    import pygame

    entries, rules, _ = load_translations()
    text_renderer = MultilingualTextRenderer(rules)

    pygame.init()
    w, h = app_cfg.window_width, app_cfg.window_height
    pygame.display.set_mode((w, h), pygame.HIDDEN)
    surface = pygame.Surface((w, h)).convert()

    bank = SpriteBank(entries, text_renderer, app_cfg.colors)
    system = ParticleSystem(entries, count=app_cfg.particle_count)
    backdrop = SpaceBackdrop(app_cfg.colors)
    renderer = ParticleRenderer(bank, bloom_enabled=True, bloom_strength=0.36)

    controller = AnimationController(
        app_cfg, system, backdrop, renderer, auto_start=True
    )

    dt = 1.0 / 24.0
    total_steps = int(round(controller.total_duration / dt)) + 12
    scenes_visited = [0]
    heartbeats = 0
    saved_stanza = False
    saved_final = False

    t0 = time.perf_counter()
    for _ in range(total_steps):
        controller.update(dt)
        if controller.entered_scene_index is not None:
            scenes_visited.append(controller.entered_scene_index)
        if controller.heartbeat_triggered:
            heartbeats += 1

        if controller.scene_index == 4:
            p = controller.scene_progress
            if not saved_stanza and p >= 0.36:
                drawn_a = controller.render(surface)
                p_stanza = config.SCREENSHOTS_DIR / "scene5_stanza_stage6.png"
                pygame.image.save(surface, str(p_stanza))
                print(f"Scene 5 stanza frame saved ({drawn_a:,} particles): {p_stanza}")
                saved_stanza = True
            if not saved_final and p >= 0.85:
                drawn_b = controller.render(surface)
                p_final = config.SCREENSHOTS_DIR / "scene5_final_stage6.png"
                pygame.image.save(surface, str(p_final))
                print(f"Scene 5 final reveal frame saved ({drawn_b:,} particles): {p_final}")
                saved_final = True

    elapsed = time.perf_counter() - t0
    pygame.quit()

    print(
        f"Full Timeline Verified in {elapsed:.2f}s | Scenes visited: {scenes_visited} | "
        f"Heartbeats fired: {heartbeats} | Finished: {controller.finished}"
    )
    assert scenes_visited == [0, 1, 2, 3, 4], f"Unexpected scene sequence: {scenes_visited}"
    assert heartbeats >= 5, f"Expected >=5 heartbeats in Scene 5, got {heartbeats}"
    assert controller.finished, "AnimationController did not reach finished state"
    return 0


def run_audio_ui_verification(app_cfg: config.AppConfig) -> int:
    """Verify procedural audio synthesis, mixer integration, and CinematicUI."""
    import pygame

    entries, rules, _ = load_translations()
    text_renderer = MultilingualTextRenderer(rules)

    pygame.init()
    w, h = app_cfg.window_width, app_cfg.window_height
    pygame.display.set_mode((w, h), pygame.HIDDEN)
    surface = pygame.Surface((w, h)).convert()

    audio = AudioEngine(app_cfg)
    wav_files = [
        config.AUDIO_DIR / "ambient_space.wav",
        config.AUDIO_DIR / "gathering_swell.wav",
        config.AUDIO_DIR / "heartbeat.wav",
        config.AUDIO_DIR / "reveal_chime.wav",
    ]
    for wf in wav_files:
        assert wf.exists() and wf.stat().st_size > 1000, f"Missing WAV asset: {wf}"

    bank = SpriteBank(entries, text_renderer, app_cfg.colors)
    system = ParticleSystem(entries, count=app_cfg.particle_count)
    backdrop = SpaceBackdrop(app_cfg.colors)
    renderer = ParticleRenderer(bank, bloom_enabled=True, bloom_strength=0.36)
    controller = AnimationController(
        app_cfg, system, backdrop, renderer, auto_start=False
    )
    ui = CinematicUI(app_cfg)

    # 1. Render Start screen and verify Start button hit-test
    controller.update(0.016)
    ui.update(0.016, controller)
    controller.render(surface)
    ui.render(surface, controller, audio.muted, False)
    start_shot = config.SCREENSHOTS_DIR / "ui_start_stage7.png"
    pygame.image.save(surface, str(start_shot))

    action = ui.handle_click(ui._start_btn_rect.center, controller)
    assert action == "start", f"Expected 'start' button hit, got {action}"

    # 2. Start animation, test mute, pause, speed, replay, and HUD render
    controller.start()
    audio.sync_with_controller(True, 0, 0.1, 0, False)
    assert audio.toggle_mute() is True
    assert audio.toggle_mute() is False
    assert controller.toggle_pause() is True
    audio.set_paused(True)
    assert controller.toggle_pause() is False
    audio.set_paused(False)
    controller.set_speed(1.5)
    assert controller.speed == 1.5

    # Advance slightly into Scene 1 and save HUD preview screenshot
    for _ in range(45):
        controller.update(1.0 / 24.0)
    ui.update(0.016, controller)
    controller.render(surface)
    ui.render(surface, controller, audio.muted, False)
    hud_shot = config.SCREENSHOTS_DIR / "ui_hud_stage7.png"
    pygame.image.save(surface, str(hud_shot))

    audio.shutdown()
    pygame.quit()

    print(
        f"Audio & UI Verified | Mixer available: {audio.available} | "
        f"WAV assets: {len(wav_files)} | Start screenshot: {start_shot} | HUD screenshot: {hud_shot}"
    )
    return 0


def run_interactive_app(app_cfg: config.AppConfig, auto_start: bool = False) -> int:
    """Launch the full interactive cinematic application."""
    import pygame

    entries, rules, _ = load_translations()
    text_renderer = MultilingualTextRenderer(rules)

    pygame.init()
    flags = pygame.RESIZABLE
    if app_cfg.fullscreen:
        flags |= pygame.FULLSCREEN

    screen = pygame.display.set_mode(
        (app_cfg.window_width, app_cfg.window_height), flags
    )
    pygame.display.set_caption(config.PROJECT_TITLE)
    clock = pygame.time.Clock()

    bank = SpriteBank(entries, text_renderer, app_cfg.colors)
    system = ParticleSystem(entries, count=app_cfg.particle_count)
    backdrop = SpaceBackdrop(app_cfg.colors)
    renderer = ParticleRenderer(bank, bloom_enabled=True, bloom_strength=0.36)

    controller = AnimationController(
        app_cfg, system, backdrop, renderer, auto_start=auto_start
    )
    audio = AudioEngine(app_cfg)
    ui = CinematicUI(app_cfg)

    fullscreen = app_cfg.fullscreen
    running = True
    rotating = False
    panning = False

    def _apply_action(act: str | None) -> None:
        nonlocal fullscreen, running
        if act == "start":
            controller.start()
            audio.reset_timeline_triggers()
        elif act == "pause":
            paused_now = controller.toggle_pause()
            audio.set_paused(paused_now)
        elif act == "replay":
            controller.replay()
            audio.reset_timeline_triggers()
        elif act == "mute":
            audio.toggle_mute()
        elif act == "reset_zoom":
            controller.reset_camera()
        elif act == "speed":
            steps = CinematicUI.SPEED_STEPS
            try:
                cur_i = min(range(len(steps)), key=lambda i: abs(steps[i] - controller.speed))
                next_speed = steps[(cur_i + 1) % len(steps)]
            except ValueError:
                next_speed = 1.0
            controller.set_speed(next_speed)
        elif act == "fullscreen":
            pygame.display.toggle_fullscreen()
            fullscreen = not fullscreen
        elif act == "exit":
            running = False

    while running:
        raw_dt = clock.tick(app_cfg.target_fps) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEWHEEL:
                ui.notify_activity()
                if controller.started:
                    controller.zoom_at_screen_pos(
                        event.y, pygame.mouse.get_pos(), screen.get_size()
                    )
            elif event.type == pygame.MOUSEMOTION:
                ui.notify_activity()
                if rotating and controller.started and pygame.mouse.get_pressed()[0]:
                    prev_pos = (
                        event.pos[0] - event.rel[0],
                        event.pos[1] - event.rel[1],
                    )
                    controller.rotate_arcball(
                        prev_pos, event.pos, screen.get_size()
                    )
                elif panning and controller.started and pygame.mouse.get_pressed()[2]:
                    controller.pan_by_pixels(
                        event.rel[0], event.rel[1], screen.get_size()
                    )
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    clicked_action = ui.handle_click(event.pos, controller)
                    if clicked_action is not None:
                        _apply_action(clicked_action)
                    elif controller.started:
                        rotating = True
                        controller.is_interacting = True
                elif event.button == 2 and controller.started:
                    controller.reset_camera()
                elif event.button == 3 and controller.started:
                    panning = True
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    rotating = False
                    controller.is_interacting = False
                elif event.button == 3:
                    panning = False
            elif event.type == pygame.KEYDOWN:
                ui.notify_activity()
                if event.key == pygame.K_ESCAPE:
                    _apply_action("exit")
                elif event.key == pygame.K_F11:
                    _apply_action("fullscreen")
                elif event.key == pygame.K_SPACE:
                    if not controller.started:
                        _apply_action("start")
                    else:
                        _apply_action("pause")
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and not controller.started:
                    _apply_action("start")
                elif event.key == pygame.K_r:
                    _apply_action("replay")
                elif event.key == pygame.K_m:
                    _apply_action("mute")
                elif event.key == pygame.K_t:
                    controller.toggle_auto_rotate()
                elif event.key in (pygame.K_0, pygame.K_KP0, pygame.K_HOME):
                    controller.reset_camera()
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    w, h = screen.get_size()
                    controller.zoom_at_screen_pos(1.5, (w // 2, h // 2), (w, h))
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    w, h = screen.get_size()
                    controller.zoom_at_screen_pos(-1.5, (w // 2, h // 2), (w, h))

        # Smooth arrow-key & Q/E 360° trackball / circular rotation alongside mouse drag
        if controller.started:
            keys = pygame.key.get_pressed()
            k_dx = (1 if keys[pygame.K_RIGHT] else 0) - (1 if keys[pygame.K_LEFT] else 0)
            k_dy = (1 if keys[pygame.K_DOWN] else 0) - (1 if keys[pygame.K_UP] else 0)
            if k_dx != 0 or k_dy != 0:
                controller.rotate_by_pixels(
                    k_dx * 240.0 * raw_dt, k_dy * 240.0 * raw_dt, screen.get_size()
                )
            k_roll = (1 if keys[pygame.K_q] else 0) - (1 if keys[pygame.K_e] else 0)
            if k_roll != 0:
                controller.roll_by_angle(k_roll * 1.8 * raw_dt)

        controller.update(raw_dt)
        audio.sync_with_controller(
            started=controller.started,
            scene_index=controller.scene_index,
            scene_progress=controller.scene_progress,
            entered_scene=controller.entered_scene_index,
            heartbeat_triggered=controller.heartbeat_triggered,
        )
        ui.update(raw_dt, controller)

        controller.render(screen)
        ui.render(screen, controller, audio.muted, fullscreen)
        pygame.display.flip()

    audio.shutdown()
    pygame.quit()
    return 0


def main() -> int:
    """Initialize configuration, verify dependencies, and run selected mode."""
    args = parse_args()
    config.ensure_directories()
    versions = verify_dependencies()
    app_cfg = config.AppConfig()

    print(f"{config.PROJECT_TITLE} - Dependency Check Passed:")
    for pkg, ver in versions.items():
        print(f"  - {pkg}: {ver}")

    if args.check:
        return 0
    if args.verify_typography:
        return run_typography_verification(app_cfg)
    if args.benchmark_particles:
        return run_particle_benchmark(app_cfg)
    if args.verify_scenes_1_2:
        return run_scenes_1_2_verification(app_cfg)
    if args.verify_scenes_3_4:
        return run_scenes_3_4_verification(app_cfg)
    if args.verify_full_timeline:
        return run_full_timeline_verification(app_cfg)
    if args.verify_audio_ui:
        return run_audio_ui_verification(app_cfg)
    if args.export:
        export_animation_mp4(
            app_cfg,
            output_path=args.export_out,
            fps=args.export_fps,
            max_seconds=args.export_seconds,
        )
        return 0
    return run_interactive_app(app_cfg, auto_start=args.autoplay)


if __name__ == "__main__":
    sys.exit(main())
