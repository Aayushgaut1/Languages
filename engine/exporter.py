"""
Offline 1080p MP4 video exporter for "22,000 Ways to Say I Love You".

Uses PyAV (FFmpeg C libraries) so high-quality H.264 + AAC MP4 export works
out of the box on Windows without requiring a separate ffmpeg.exe binary.
Decoupled completely from real-time interactive playback so every exported frame
renders deterministically at 1920x1080 @ 30 or 60 FPS with synchronized audio.
"""

from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path
from typing import Optional

import av
import numpy as np
import pygame

import config
from engine.animation_controller import AnimationController
from engine.audio import render_full_soundtrack_pcm
from engine.particle_system import ParticleSystem
from engine.renderer import ParticleRenderer, SpaceBackdrop
from utils.typography import (
    MultilingualTextRenderer,
    SpriteBank,
    load_translations,
)


def export_animation_mp4(
    app_cfg: config.AppConfig,
    output_path: Optional[Path] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[int] = None,
    max_seconds: Optional[float] = None,
    include_audio: bool = True,
) -> Path:
    """
    Render the entire 5-scene animation offline to a high-quality MP4 video.

    Args:
        app_cfg: Application configuration (colors, personalization, particle count).
        output_path: Destination `.mp4` path (defaults to `output/videos/...`).
        width: Output width (defaults to `app_cfg.export.width`, i.e., 1920).
        height: Output height (defaults to `app_cfg.export.height`, i.e., 1080).
        fps: Frame rate (`30` or `60`; defaults to `app_cfg.export.fps`).
        max_seconds: Optional duration cap for quick preview exports.
        include_audio: Mux synthesized synchronized stereo AAC soundtrack.

    Returns:
        Path to the completed MP4 file.
    """
    w = int(width or app_cfg.export.width)
    h = int(height or app_cfg.export.height)
    target_fps = int(fps or app_cfg.export.fps)
    if target_fps not in (24, 25, 30, 50, 60):
        raise ValueError(f"Export FPS should be 30 or 60 (got {target_fps}).")

    out_path = Path(output_path or (config.VIDEOS_DIR / app_cfg.export.output_filename))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entries, rules, _ = load_translations()
    text_renderer = MultilingualTextRenderer(rules)

    pygame.init()
    pygame.display.set_mode((w, h), pygame.HIDDEN)
    render_surface = pygame.Surface((w, h)).convert()

    bank = SpriteBank(entries, text_renderer, app_cfg.colors)
    system = ParticleSystem(entries, count=app_cfg.particle_count)
    backdrop = SpaceBackdrop(app_cfg.colors)
    renderer = ParticleRenderer(bank, bloom_enabled=True, bloom_strength=0.36)

    controller = AnimationController(
        app_cfg, system, backdrop, renderer, auto_start=True
    )

    duration = controller.total_duration
    if max_seconds is not None and max_seconds > 0:
        duration = min(duration, float(max_seconds))

    total_frames = max(1, int(round(duration * target_fps)))
    dt = 1.0 / float(target_fps)

    print(
        f"Exporting MP4: {out_path} ({w}x{h} @ {target_fps} FPS, "
        f"{duration:.1f}s = {total_frames:,} frames, {app_cfg.particle_count:,} particles)"
    )

    container = av.open(str(out_path), mode="w")
    try:
        v_stream = container.add_stream(app_cfg.export.codec, rate=target_fps)
        v_stream.width = w
        v_stream.height = h
        v_stream.pix_fmt = "yuv420p"
        v_stream.options = {
            "crf": str(app_cfg.export.crf),
            "preset": "medium",
            "movflags": "+faststart",
        }

        a_stream = None
        audio_pcm = None
        if include_audio and app_cfg.audio.enabled and not app_cfg.audio.muted:
            sr = app_cfg.audio.sample_rate
            a_stream = container.add_stream("aac", rate=sr)
            a_stream.layout = "stereo"
            audio_pcm = render_full_soundtrack_pcm(app_cfg, duration)

        t_start = time.perf_counter()
        log_interval = max(1, total_frames // 15)

        for frame_idx in range(total_frames):
            # Step simulation in <=0.05s increments (always <=0.033s at 30/60 FPS)
            controller.update(dt)
            controller.render(render_surface)

            # Pygame surfarray returns (W, H, 3); transpose to (H, W, 3) RGB for PyAV
            rgb_whc = pygame.surfarray.array3d(render_surface)
            rgb_hwc = np.transpose(rgb_whc, (1, 0, 2)).copy()

            frame = av.VideoFrame.from_ndarray(rgb_hwc, format="rgb24")
            frame.pts = frame_idx
            frame.time_base = Fraction(1, target_fps)
            for packet in v_stream.encode(frame):
                container.mux(packet)

            if (frame_idx + 1) % log_interval == 0 or frame_idx == total_frames - 1:
                pct = ((frame_idx + 1) / total_frames) * 100.0
                elapsed = time.perf_counter() - t_start
                rate = (frame_idx + 1) / max(1e-4, elapsed)
                eta = (total_frames - (frame_idx + 1)) / max(1e-4, rate)
                print(
                    f"  Progress: {frame_idx + 1:,}/{total_frames:,} ({pct:5.1f}%) | "
                    f"{rate:.1f} fps encode | ETA {eta:.1f}s"
                )

        # Flush video encoder
        for packet in v_stream.encode():
            container.mux(packet)

        # Encode & mux synchronized stereo audio
        if a_stream is not None and audio_pcm is not None:
            sr = app_cfg.audio.sample_rate
            pcm_i16 = np.clip(audio_pcm * 32767.0, -32768, 32767).astype(np.int16)
            # Interleaved s16 stereo requires shape (1, samples * 2) for av.AudioFrame
            chunk_samples = 1024
            pts = 0
            for start in range(0, len(pcm_i16), chunk_samples):
                chunk = pcm_i16[start : start + chunk_samples]
                interleaved = chunk.reshape(1, -1)
                aframe = av.AudioFrame.from_ndarray(
                    interleaved, format="s16", layout="stereo"
                )
                aframe.sample_rate = sr
                aframe.pts = pts
                aframe.time_base = Fraction(1, sr)
                pts += len(chunk)
                for packet in a_stream.encode(aframe):
                    container.mux(packet)

            for packet in a_stream.encode():
                container.mux(packet)
    finally:
        container.close()
        pygame.quit()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"MP4 Export Complete: {out_path} ({size_mb:.2f} MB)")
    return out_path
