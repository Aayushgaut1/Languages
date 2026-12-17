"""
Procedural cinematic audio engine for "22,000 Ways to Say I Love You".

Synthesizes all ambient space atmosphere, gentle emotional chord pads, rising
gathering swells, soft heartbeat ("lub-dub") effects, and final resolve chimes
mathematically using NumPy/SciPy (zero copyrighted audio files required).

Audio files are cached as WAVs in `assets/audio/` and played through
`pygame.mixer`. If no audio hardware is available, every method degrades
gracefully without raising errors.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pygame

import config
from utils.helpers import clamp


def _write_stereo_wav(path: Path, stereo: np.ndarray, sample_rate: int) -> None:
    """Write a float32 [-1, 1] stereo NumPy array (N, 2) to a 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def synthesize_ambient_loop(duration_sec: float = 16.0, sr: int = 44100) -> np.ndarray:
    """
    Generate a seamless 16-second warm cosmic pad + gentle emotional progression:
    Fmaj7 -> Cmaj7 -> Am9 -> G6.
    """
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)
    out = np.zeros((n, 2), dtype=np.float64)

    # Four 4-second chords in warm low-register frequencies (Hz)
    chords = (
        (174.61, 220.00, 261.63, 329.63),  # Fmaj7
        (130.81, 196.00, 246.94, 329.63),  # Cmaj7
        (110.00, 164.81, 246.94, 261.63),  # Am9
        (196.00, 246.94, 293.66, 329.63),  # G6
    )
    seg = duration_sec / len(chords)

    # Deep space sub-drone (root F2 + C3 fifth)
    sub = 0.14 * np.sin(2.0 * np.pi * 65.41 * t) + 0.08 * np.sin(2.0 * np.pi * 98.0 * t)
    lfo = 0.85 + 0.15 * np.sin(2.0 * np.pi * (t / 8.0))
    out[:, 0] += sub * lfo
    out[:, 1] += sub * lfo

    # Smooth crossfading chord pads with gentle stereo detune
    for idx, freqs in enumerate(chords):
        center = (idx + 0.5) * seg
        dist = np.abs(t - center)
        dist = np.minimum(dist, duration_sec - dist)  # wrap seamlessly
        env = np.clip(1.0 - (dist / (seg * 0.65)) ** 2, 0.0, 1.0)
        env = env * env * (3.0 - 2.0 * env)

        pad_l = np.zeros(n, dtype=np.float64)
        pad_r = np.zeros(n, dtype=np.float64)
        for v_i, f in enumerate(freqs):
            detune = 0.35 + 0.12 * v_i
            pad_l += np.sin(2.0 * np.pi * (f - detune) * t + v_i * 0.7) * 0.11
            pad_r += np.sin(2.0 * np.pi * (f + detune) * t + v_i * 1.1) * 0.11
            # Soft octave shimmer
            pad_l += np.sin(2.0 * np.pi * (f * 2.0) * t) * 0.025
            pad_r += np.sin(2.0 * np.pi * (f * 2.0 + 0.2) * t) * 0.025

        out[:, 0] += pad_l * env
        out[:, 1] += pad_r * env

    # Normalize gently so music stays warm and unobtrusive
    peak = max(1e-5, float(np.max(np.abs(out))))
    out = (out / peak) * 0.42
    return out.astype(np.float32)


def synthesize_gathering_swell(duration_sec: float = 6.5, sr: int = 44100) -> np.ndarray:
    """Generate a subtle rising cosmic harmonic swell for Scene 3 gathering."""
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)
    u = t / duration_sec

    # Smooth rise then soft tail release
    rise = np.clip(u / 0.78, 0.0, 1.0) ** 1.8
    tail = np.clip((1.0 - u) / 0.25, 0.0, 1.0)
    env = rise * (tail * tail * (3.0 - 2.0 * tail))

    # Gentle upward pitch glide on fifth + octave shimmer
    phase_1 = 2.0 * np.pi * np.cumsum((196.0 + 65.0 * u) / sr)
    phase_2 = 2.0 * np.pi * np.cumsum((293.66 + 98.0 * u) / sr)
    phase_3 = 2.0 * np.pi * np.cumsum((523.25 + 130.0 * u) / sr)

    sig_l = 0.24 * np.sin(phase_1) + 0.16 * np.sin(phase_2 + 0.4) + 0.08 * np.sin(phase_3)
    sig_r = 0.24 * np.sin(phase_1 + 0.3) + 0.16 * np.sin(phase_2) + 0.08 * np.sin(phase_3 + 0.8)

    stereo = np.column_stack((sig_l * env, sig_r * env))
    return np.clip(stereo, -0.95, 0.95).astype(np.float32)


def synthesize_heartbeat(duration_sec: float = 0.85, sr: int = 44100) -> np.ndarray:
    """Generate a soft, warm double-beat ('lub-dub') heartbeat sound."""
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)

    def _thump(t_arr: np.ndarray, center: float, f0: float, decay: float, amp: float) -> np.ndarray:
        dt = np.maximum(0.0, t_arr - center)
        active = t_arr >= center
        freq = f0 * np.exp(-dt * 7.5) + 34.0
        phase = 2.0 * np.pi * np.cumsum(freq / sr)
        env = np.where(active, (1.0 - np.exp(-dt * 120.0)) * np.exp(-dt * decay), 0.0)
        return amp * env * np.sin(phase)

    lub = _thump(t, center=0.06, f0=78.0, decay=14.0, amp=0.58)
    dub = _thump(t, center=0.29, f0=66.0, decay=16.5, amp=0.38)
    mono = lub + dub
    stereo = np.column_stack((mono, mono))
    return np.clip(stereo, -0.95, 0.95).astype(np.float32)


def synthesize_reveal_chime(duration_sec: float = 4.5, sr: int = 44100) -> np.ndarray:
    """Generate a gentle warm harmonic chime for the emotional reveal."""
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)
    attack = np.clip(t / 0.18, 0.0, 1.0)
    decay = np.exp(-t * 0.95)
    env = attack * decay

    notes = (261.63, 329.63, 392.00, 493.88, 659.25)  # Cmaj9
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(notes):
        delay = idx * 0.11
        dt = np.maximum(0.0, t - delay)
        active = t >= delay
        n_env = np.where(active, np.clip(dt / 0.08, 0.0, 1.0) * np.exp(-dt * (0.85 + 0.12 * idx)), 0.0)
        pan_l = 0.65 - 0.08 * idx
        pan_r = 0.35 + 0.08 * idx
        tone = 0.14 * np.sin(2.0 * np.pi * f * dt)
        sig_l += tone * n_env * pan_l
        sig_r += tone * n_env * pan_r

    stereo = np.column_stack((sig_l * env, sig_r * env))
    return np.clip(stereo, -0.95, 0.95).astype(np.float32)


def render_full_soundtrack_pcm(
    app_cfg: config.AppConfig,
    total_duration: float,
) -> np.ndarray:
    """
    Build the complete timeline-synchronized stereo soundtrack for offline
    MP4 video export (returns float32 array of shape (N, 2)).
    """
    sr = app_cfg.audio.sample_rate
    total_samples = max(1, int(round(total_duration * sr)))
    mix = np.zeros((total_samples, 2), dtype=np.float32)

    if not app_cfg.audio.enabled or app_cfg.audio.muted:
        return mix

    # 1. Tile seamless ambient music across the full duration with gentle fade-in/out
    loop = synthesize_ambient_loop(16.0, sr)
    pos = 0
    while pos < total_samples:
        chunk = min(len(loop), total_samples - pos)
        mix[pos : pos + chunk] += loop[:chunk] * app_cfg.audio.ambient_volume
        pos += chunk

    # Fade in first 2.0s and fade out last 2.5s
    fade_in = min(total_samples, int(2.0 * sr))
    fade_out = min(total_samples, int(2.5 * sr))
    if fade_in > 0:
        mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
    if fade_out > 0:
        mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]

    def _overlay(clip: np.ndarray, start_sec: float, gain: float) -> None:
        s0 = max(0, int(round(start_sec * sr)))
        if s0 >= total_samples:
            return
        length = min(len(clip), total_samples - s0)
        mix[s0 : s0 + length] += clip[:length] * gain

    d = app_cfg.scene_durations
    t_s3 = d.intro + d.galaxy
    t_s4 = t_s3 + d.gathering
    t_s5 = t_s4 + d.heart_formation

    # 2. Gathering swell at Scene 3 curved launch
    swell = synthesize_gathering_swell(6.5, sr)
    _overlay(swell, t_s3 + d.gathering * 0.20, 0.60 * app_cfg.audio.sfx_volume)

    # 3. Reveal chime at Scene 5 start & emotional closing message
    chime = synthesize_reveal_chime(4.5, sr)
    _overlay(chime, t_s5, 0.65 * app_cfg.audio.sfx_volume)
    _overlay(chime, t_s5 + d.final_reveal * 0.52, 0.48 * app_cfg.audio.sfx_volume)

    # 4. Soft heartbeat pulses throughout Scene 5
    beat = synthesize_heartbeat(0.85, sr)
    beat_t = t_s5
    while beat_t < total_duration - 0.5:
        _overlay(beat, beat_t, 0.65 * app_cfg.audio.sfx_volume)
        beat_t += 1.45

    mix *= app_cfg.audio.master_volume
    return np.clip(mix, -0.98, 0.98).astype(np.float32)


class AudioEngine:
    """
    Manages ambient music and timeline-synchronized sound effects via Pygame Mixer.
    """

    def __init__(self, app_cfg: config.AppConfig) -> None:
        self.cfg = app_cfg.audio
        self.available: bool = False
        self.muted: bool = bool(self.cfg.muted)

        self._ambient_path = config.AUDIO_DIR / "ambient_space.wav"
        self._swell_sound: Optional[pygame.mixer.Sound] = None
        self._heartbeat_sound: Optional[pygame.mixer.Sound] = None
        self._chime_sound: Optional[pygame.mixer.Sound] = None
        self._music_started: bool = False
        self._swell_played: bool = False
        self._reveal_chime_played: bool = False

        if not self.cfg.enabled:
            return

        self._ensure_audio_assets()
        self._init_mixer()

    def _ensure_audio_assets(self) -> None:
        """Synthesize WAV files on disk if they are missing."""
        sr = self.cfg.sample_rate
        swell_path = config.AUDIO_DIR / "gathering_swell.wav"
        beat_path = config.AUDIO_DIR / "heartbeat.wav"
        chime_path = config.AUDIO_DIR / "reveal_chime.wav"

        if not self._ambient_path.exists():
            _write_stereo_wav(self._ambient_path, synthesize_ambient_loop(16.0, sr), sr)
        if not swell_path.exists():
            _write_stereo_wav(swell_path, synthesize_gathering_swell(6.5, sr), sr)
        if not beat_path.exists():
            _write_stereo_wav(beat_path, synthesize_heartbeat(0.85, sr), sr)
        if not chime_path.exists():
            _write_stereo_wav(chime_path, synthesize_reveal_chime(4.5, sr), sr)

    def _init_mixer(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=self.cfg.sample_rate, size=-16, channels=2, buffer=1024)
            pygame.mixer.music.load(str(self._ambient_path))
            self._swell_sound = pygame.mixer.Sound(str(config.AUDIO_DIR / "gathering_swell.wav"))
            self._heartbeat_sound = pygame.mixer.Sound(str(config.AUDIO_DIR / "heartbeat.wav"))
            self._chime_sound = pygame.mixer.Sound(str(config.AUDIO_DIR / "reveal_chime.wav"))
            self.available = True
            self._apply_volumes()
        except Exception:
            self.available = False

    def _apply_volumes(self) -> None:
        if not self.available:
            return
        vol_scale = 0.0 if self.muted else clamp(self.cfg.master_volume, 0.0, 1.0)
        try:
            pygame.mixer.music.set_volume(vol_scale * self.cfg.ambient_volume)
            sfx_vol = vol_scale * self.cfg.sfx_volume
            for snd in (self._swell_sound, self._heartbeat_sound, self._chime_sound):
                if snd is not None:
                    snd.set_volume(sfx_vol)
        except Exception:
            pass

    def start_ambient(self) -> None:
        """Start looping the ambient space music bed."""
        if not self.available or self._music_started:
            return
        try:
            pygame.mixer.music.play(loops=-1, fade_ms=1600)
            self._apply_volumes()
            self._music_started = True
        except Exception:
            pass

    def reset_timeline_triggers(self) -> None:
        """Reset one-shot timeline triggers on Replay."""
        self._swell_played = False
        self._reveal_chime_played = False
        if self.available:
            try:
                pygame.mixer.stop()
                if not self._music_started:
                    self.start_ambient()
                else:
                    pygame.mixer.music.rewind()
                    pygame.mixer.music.play(loops=-1, fade_ms=900)
            except Exception:
                pass

    def set_paused(self, paused: bool) -> None:
        """Pause or resume ambient music playback."""
        if not self.available:
            return
        try:
            if paused:
                pygame.mixer.music.pause()
            else:
                pygame.mixer.music.unpause()
        except Exception:
            pass

    def toggle_mute(self) -> bool:
        """Toggle mute state and return the new `muted` boolean."""
        self.muted = not self.muted
        self._apply_volumes()
        return self.muted

    def sync_with_controller(
        self,
        started: bool,
        scene_index: int,
        scene_progress: float,
        entered_scene: int | None,
        heartbeat_triggered: bool,
    ) -> None:
        """Synchronize music and sound effects with the animation timeline."""
        if not self.available or not started:
            return

        if not self._music_started:
            self.start_ambient()

        if entered_scene == 4 and self._chime_sound is not None:
            try:
                self._chime_sound.play()
            except Exception:
                pass

        if scene_index == 2 and scene_progress >= 0.20 and not self._swell_played:
            self._swell_played = True
            if self._swell_sound is not None:
                try:
                    self._swell_sound.play()
                except Exception:
                    pass

        if scene_index == 4 and scene_progress >= 0.52 and not self._reveal_chime_played:
            self._reveal_chime_played = True
            if self._chime_sound is not None:
                try:
                    self._chime_sound.play()
                except Exception:
                    pass

        if heartbeat_triggered and self._heartbeat_sound is not None:
            try:
                self._heartbeat_sound.play()
            except Exception:
                pass

    def shutdown(self) -> None:
        """Cleanly stop audio playback on application exit."""
        if not self.available:
            return
        try:
            pygame.mixer.music.stop()
            pygame.mixer.stop()
        except Exception:
            pass
