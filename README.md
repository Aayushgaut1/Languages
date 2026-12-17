# 22,000 Ways to Say I Love You
### A Cinematic Multilingual Galaxy Heart Animation

A modular, object-oriented Python application that visualizes **22,000 individual text particles**—each carrying a verified expression of *"I Love You"* in native scripts across **114 languages** (`123` verified entries including gender-dependent forms)—awakening in a 4-arm spiral galaxy and converging along curved trajectories into a glowing, breathing 3D heart formed **entirely out of the words themselves**.

---

## Project Structure

```text
galaxy_heart/
├── main.py                     # Entry point, interactive loop, keyboard shortcuts & CLI flags
├── config.py                   # Personalization, color palette, timeline, audio & export settings
├── requirements.txt            # Python dependencies
├── README.md                   # Setup, controls, personalization & export guide
├── engine/
│   ├── particle.py             # OOP Particle & zero-copy ParticleView handle
│   ├── particle_system.py      # Vectorized NumPy 22,000-particle engine
│   ├── physics.py              # Orbital motion, spring attraction, KD-Tree repulsion & Bezier paths
│   ├── renderer.py             # Deep-space parallax backdrop, fblits batch renderer & pure-C bloom
│   ├── animation_controller.py # 5-scene timeline state machine
│   ├── audio.py                # Procedural ambient space music, swells, heartbeat & resolve chime
│   ├── ui.py                   # Start screen & auto-hiding HUD bar
│   └── exporter.py             # Offline 1080p 30/60 FPS MP4 exporter (PyAV / FFmpeg libraries)
├── scenes/
│   ├── base_scene.py           # Base scene interface & Pillow glowing display typography
│   ├── intro.py                # Scene 1: The Silent Universe (~5.5s)
│   ├── galaxy.py               # Scene 2: The Galaxy Awakens (~11.0s)
│   ├── gathering.py            # Scene 3: The Gathering (~10.0s)
│   ├── heart_formation.py      # Scene 4: The Heart Formation (~11.0s)
│   └── final_reveal.py         # Scene 5: The Emotional Reveal (~14.0s)
├── data/
│   ├── translations.json       # 123 verified expressions across 114 languages
│   └── language_metadata.json  # Script rules, RTL flags & Unicode font fallback chains
├── utils/
│   ├── heart_math.py           # Implicit heart equation (x^2+y^2-1)^3 - x^2*y^3 = 0 & 3D relief
│   ├── typography.py           # Dataset validator, Unicode/RTL shaping & SpriteBank cache
│   └── helpers.py              # Easing functions, color utilities & dependency verifier
├── assets/
│   ├── fonts/                  # Optional custom fonts (auto-resolves Windows system fonts too)
│   ├── audio/                  # Procedurally synthesized WAVs (generated automatically)
│   └── textures/               # Texture cache directory
└── output/
    ├── screenshots/            # Verification screenshots
    └── videos/                 # Exported 1080p MP4 videos
```

---

## Quick Start (Windows / Python 3.11+)

```powershell
cd C:\Users\aayus\.gemini\antigravity\scratch\galaxy_heart
python -m pip install -r requirements.txt
python main.py
```

To skip the Start screen and play immediately from Scene 1:
```powershell
python main.py --autoplay
```

---

## Controls & Keyboard Shortcuts

| Key / Control | Action |
| :--- | :--- |
| `SPACE` | Start animation / Pause / Resume |
| `R` | Replay from Scene 1 |
| `M` | Mute / Unmute audio |
| `F11` | Toggle Fullscreen |
| `ESC` | Exit |
| **Left-Click & Drag** (or Arrow keys / `Q` & `E`) | Rotate 360° in 3D (drag across center) or spin in a 360° circle (drag around outer edges); heart also auto-spins 360° during the reveal |
| `T` | Toggle automatic 360° turntable rotation on / off |
| **Mouse Wheel** | Smoothly zoom in / out toward the cursor (`0.45x` to `5.0x`) |
| **Right-Click & Drag** | Pan around when zoomed in |
| `0` / `HOME` / Middle Click | Reset 360° rotation, zoom & center view |
| **HUD Buttons** | **Start**, **Pause/Resume**, **Replay**, **0.5x–2x Speed**, **Mute**, **Fullscreen**, **Reset**, **Exit** |

---

## Personalization (`config.py`)

Open [`config.py`](config.py) and edit the **PERSONALIZATION** section:
- `RECIPIENT_NAME`: Leave `""` to omit any name, or set e.g. `"Aanya"` to display `"For Aanya"` gently during the final reveal.
- `FINAL_MESSAGE`: Customize the closing line (default: `"22,000 times. Countless languages. One feeling. Just for you."`).
- `PARTICLE_COUNT`: Default `22_000`.
- `HEART_SIZE`, `ANIMATION_SPEED`, `COLORS`, `AUDIO_CONFIG`, and `EXPORT_CONFIG`.

---

## Export as 1080p MP4 Video

Export the complete ~51.5-second animation at **1920x1080** with synchronized stereo audio (`output/videos/22000_ways_to_say_i_love_you.mp4`):

```powershell
# High quality 1080p @ 60 FPS (default)
python main.py --export

# Or 1080p @ 30 FPS to a custom path
python main.py --export --export-fps 30 --export-out output/videos/my_heart.mp4
```

---

## Verification & Diagnostic Commands

```powershell
python main.py --check
python main.py --verify-typography
python main.py --benchmark-particles
python main.py --verify-scenes-1-2
python main.py --verify-scenes-3-4
python main.py --verify-full-timeline
python main.py --verify-audio-ui
```
