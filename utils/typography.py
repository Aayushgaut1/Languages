"""
Multilingual typography, Unicode font fallback, RTL/complex-script shaping,
and cached sprite-bank rendering for "22,000 Ways to Say I Love You".

Design notes for beginners:
- Creating text textures every frame for 22,000 particles would make Python run
  at ~1 FPS. Instead, we render each unique phrase once at startup across
  multiple size tiers and palette colors, then reuse those cached surfaces.
- Pillow handles all image compositing, padding, soft glow halos, and RGBA
  tinting. When Pillow lacks `libraqm` for complex scripts (such as Hindi,
  Bengali, Tamil, Thai, or Arabic), we use Qt's HarfBuzz/DirectWrite text
  shaper (via PySide6, if installed) to rasterize accurate glyph shapes into a
  Pillow Image, and fall back to `arabic-reshaper` + `python-bidi` + Pillow
  otherwise.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import arabic_reshaper
import numpy as np
from bidi.algorithm import get_display
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features as pil_features

import config


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass(frozen=True)
class ScriptRule:
    """Rendering rules and font fallback chain for a writing system."""

    name: str
    rtl: bool
    complex_shaping: bool
    scale_factor: float
    font_candidates: Tuple[str, ...]


@dataclass(frozen=True)
class TranslationEntry:
    """A single validated expression of 'I Love You'."""

    id: str
    language: str
    native_name: str
    iso_code: str
    script: str
    rtl: bool
    gender_note: str
    text: str
    verified: bool


@dataclass(frozen=True)
class DatasetReport:
    """Summary metrics produced after validating the translation dataset."""

    total_entries: int
    unique_languages: int
    rtl_entries: int
    scripts_used: int


# =============================================================================
# DATASET LOADING & VALIDATION
# =============================================================================

def load_script_rules(metadata_path: Path = config.LANGUAGE_METADATA_FILE) -> Dict[str, ScriptRule]:
    """Load script shaping rules and font priorities from JSON."""
    with metadata_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    rules: Dict[str, ScriptRule] = {}
    for script_name, info in raw.get("scripts", {}).items():
        rules[script_name] = ScriptRule(
            name=script_name,
            rtl=bool(info.get("rtl", False)),
            complex_shaping=bool(info.get("complex_shaping", False)),
            scale_factor=float(info.get("scale_factor", 1.0)),
            font_candidates=tuple(info.get("font_candidates", [])),
        )
    return rules


def load_translations(
    translations_path: Path = config.TRANSLATIONS_FILE,
    metadata_path: Path = config.LANGUAGE_METADATA_FILE,
) -> Tuple[List[TranslationEntry], Dict[str, ScriptRule], DatasetReport]:
    """
    Load and strictly validate the multilingual translation dataset.

    Validation enforces:
    - Non-empty text and language names
    - `verified` flag must be True
    - No duplicate IDs or identical repeated phrases falsely labeled
    - Script exists in `language_metadata.json`
    """
    rules = load_script_rules(metadata_path)
    with translations_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    seen_ids: Set[str] = set()
    seen_texts: Dict[str, str] = {}
    entries: List[TranslationEntry] = []

    for idx, item in enumerate(raw.get("entries", [])):
        entry_id = str(item.get("id", "")).strip()
        language = str(item.get("language", "")).strip()
        native_name = str(item.get("native_name", "")).strip()
        iso_code = str(item.get("iso_code", "")).strip()
        script = str(item.get("script", "")).strip()
        rtl = bool(item.get("rtl", False))
        gender_note = str(item.get("gender_note", "neutral")).strip()
        text = str(item.get("text", "")).strip()
        verified = bool(item.get("verified", False))

        if not entry_id or not language or not text or not iso_code:
            raise ValueError(f"Translation entry #{idx} has empty required fields: {item}")
        if not verified:
            raise ValueError(f"Unverified translation found: '{entry_id}' ({language})")
        if entry_id in seen_ids:
            raise ValueError(f"Duplicate translation id: '{entry_id}'")
        if script not in rules:
            raise ValueError(f"Unknown script '{script}' for '{entry_id}'")

        normalized_text = " ".join(text.split()).casefold()
        if normalized_text in seen_texts:
            raise ValueError(
                f"Duplicate phrase '{text}' in '{entry_id}' ({language}) "
                f"already used by '{seen_texts[normalized_text]}'"
            )

        seen_ids.add(entry_id)
        seen_texts[normalized_text] = f"{entry_id} ({language})"

        entries.append(
            TranslationEntry(
                id=entry_id,
                language=language,
                native_name=native_name or language,
                iso_code=iso_code,
                script=script,
                rtl=rtl or rules[script].rtl,
                gender_note=gender_note,
                text=text,
                verified=verified,
            )
        )

    unique_langs = len({e.language for e in entries})
    if unique_langs < 100:
        raise ValueError(
            f"Expected at least 100 verified languages, found only {unique_langs}."
        )

    report = DatasetReport(
        total_entries=len(entries),
        unique_languages=unique_langs,
        rtl_entries=sum(1 for e in entries if e.rtl),
        scripts_used=len({e.script for e in entries}),
    )
    return entries, rules, report


def compute_particle_distribution(
    entries: Sequence[TranslationEntry],
    total_particles: int = config.PARTICLE_COUNT,
) -> np.ndarray:
    """
    Assign every particle (0..total_particles-1) an index into `entries`.

    Distributes particles as evenly as possible across all verified entries
    while guaranteeing the exact total count equals `total_particles`.
    """
    n_entries = len(entries)
    if n_entries == 0:
        raise ValueError("Cannot distribute particles across 0 translations.")

    base_count, remainder = divmod(total_particles, n_entries)
    counts = np.full(n_entries, base_count, dtype=np.int32)
    if remainder > 0:
        counts[:remainder] += 1

    phrase_ids = np.repeat(np.arange(n_entries, dtype=np.int32), counts)
    # Deterministic shuffle so adjacent particle indices showcase diverse scripts
    rng = np.random.default_rng(seed=22000)
    rng.shuffle(phrase_ids)
    return phrase_ids


# =============================================================================
# UNICODE FONT RESOLVER & GLYPH COVERAGE CHECKER
# =============================================================================

class FontResolver:
    """Locates system/project TTF & TTC fonts and verifies character glyph coverage."""

    def __init__(self, extra_font_dirs: Optional[Sequence[Path]] = None) -> None:
        search_dirs: List[Path] = [config.FONTS_DIR]
        if extra_font_dirs:
            search_dirs.extend(extra_font_dirs)

        win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        if win_fonts.exists():
            search_dirs.append(win_fonts)

        # Common cross-platform fallback paths
        for unix_dir in (
            Path("/usr/share/fonts"),
            Path("/Library/Fonts"),
            Path("/System/Library/Fonts"),
        ):
            if unix_dir.exists():
                search_dirs.append(unix_dir)

        self._search_dirs = search_dirs
        self._path_index: Dict[str, Path] = {}
        self._cmap_cache: Dict[Path, Set[int]] = {}
        self._pil_font_cache: Dict[Tuple[Path, int], ImageFont.FreeTypeFont] = {}
        self._build_index()

        # Broad Unicode fallback fonts searched if a script's primary font misses a glyph
        self._global_fallbacks: Tuple[str, ...] = (
            "segoeui.ttf",
            "l_10646.ttf",
            "arial.ttf",
            "tahoma.ttf",
            "Nirmala.ttc",
            "seguisym.ttf",
            "msyh.ttc",
        )

    def _build_index(self) -> None:
        for directory in self._search_dirs:
            if not directory.exists():
                continue
            for path in directory.iterdir():
                if path.is_file() and path.suffix.lower() in {".ttf", ".otf", ".ttc"}:
                    self._path_index.setdefault(path.name.lower(), path)

    def find_font_path(self, filename: str) -> Optional[Path]:
        """Resolve a font filename (case-insensitive) to a local file path."""
        return self._path_index.get(filename.lower())

    def get_supported_codepoints(self, font_path: Path) -> Set[int]:
        """Read and cache all Unicode codepoints supported by a font file."""
        cached = self._cmap_cache.get(font_path)
        if cached is not None:
            return cached

        codepoints: Set[int] = set()
        try:
            font_number = 0 if font_path.suffix.lower() == ".ttc" else -1
            tt = TTFont(str(font_path), fontNumber=font_number, lazy=True)
            cmap = tt.getBestCmap()
            if cmap:
                codepoints.update(cmap.keys())
            tt.close()
        except Exception:
            codepoints = set()

        self._cmap_cache[font_path] = codepoints
        return codepoints

    def supports_text(self, font_path: Path, text: str) -> bool:
        """Check whether every non-whitespace, non-control character exists in font."""
        codepoints = self.get_supported_codepoints(font_path)
        if not codepoints:
            return False
        for ch in text:
            if ch.isspace() or ord(ch) in (0x200C, 0x200D, 0xFE0F):
                continue
            if ord(ch) not in codepoints:
                return False
        return True

    def resolve_for_text(self, text: str, candidates: Sequence[str]) -> Tuple[Path, bool]:
        """
        Return the best font path for `text` and whether full coverage was found.
        """
        ordered = list(candidates) + list(self._global_fallbacks)
        seen: Set[str] = set()
        first_existing: Optional[Path] = None

        for name in ordered:
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            path = self.find_font_path(name)
            if path is None:
                continue
            if first_existing is None:
                first_existing = path
            if self.supports_text(path, text):
                return path, True

        if first_existing is not None:
            return first_existing, False
        raise FileNotFoundError(
            f"No usable Unicode font found for text '{text}' among {ordered}."
        )

    def get_pil_font(self, font_path: Path, pixel_size: int) -> ImageFont.FreeTypeFont:
        """Load and cache a Pillow FreeTypeFont at the requested pixel height."""
        key = (font_path, pixel_size)
        font = self._pil_font_cache.get(key)
        if font is None:
            font = ImageFont.truetype(str(font_path), size=pixel_size)
            self._pil_font_cache[key] = font
        return font


# =============================================================================
# COMPLEX SCRIPT & RTL SHAPER + PILLOW GLYPH COMPOSITOR
# =============================================================================

class _QtComplexShaper:
    """
    Optional HarfBuzz/DirectWrite text rasterizer via PySide6.

    Used automatically when Pillow is built without `libraqm` so complex Indic,
    Southeast Asian, Tibetan, and Arabic scripts render with accurate vowel
    reordering, conjunct ligatures, and cursive connections.
    """

    def __init__(self) -> None:
        self.available = False
        self._loaded_families: Dict[Path, str] = {}
        try:
            from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication, QImage, QPainter, QColor
            from PySide6.QtCore import Qt

            self._QFont = QFont
            self._QFontDatabase = QFontDatabase
            self._QGuiApplication = QGuiApplication
            self._QImage = QImage
            self._QPainter = QPainter
            self._QColor = QColor
            self._Qt = Qt

            if QGuiApplication.instance() is None:
                self._app = QGuiApplication(["galaxy_heart"])
            else:
                self._app = QGuiApplication.instance()
            self.available = True
        except Exception:
            self.available = False

    def _family_for_path(self, font_path: Path) -> Optional[str]:
        if font_path in self._loaded_families:
            return self._loaded_families[font_path]
        font_id = self._QFontDatabase.addApplicationFont(str(font_path))
        if font_id >= 0:
            families = self._QFontDatabase.applicationFontFamilies(font_id)
            if families:
                self._loaded_families[font_path] = families[0]
                return families[0]
        return None

    def rasterize_white_mask(
        self,
        text: str,
        font_path: Path,
        pixel_size: int,
    ) -> Optional[Image.Image]:
        """Render shaped crisp white text onto a transparent Pillow RGBA image."""
        if not self.available:
            return None

        family = self._family_for_path(font_path)
        font = self._QFont(family) if family else self._QFont()
        font.setPixelSize(max(8, pixel_size))
        font.setStyleStrategy(self._QFont.StyleStrategy.PreferAntialias)

        from PySide6.QtGui import QFontMetrics

        metrics = QFontMetrics(font)
        rect = metrics.tightBoundingRect(text)
        advance_w = metrics.horizontalAdvance(text)
        width = max(rect.width(), advance_w, 8) + 16
        height = max(rect.height(), metrics.height(), 8) + 14

        img = self._QImage(
            width, height, self._QImage.Format.Format_RGBA8888_Premultiplied
        )
        img.fill(self._QColor(0, 0, 0, 0))

        painter = self._QPainter(img)
        painter.setRenderHint(self._QPainter.RenderHint.TextAntialiasing, True)
        painter.setFont(font)
        painter.setPen(self._QColor(255, 255, 255, 255))
        baseline_y = 7 + metrics.ascent()
        painter.drawText(8, baseline_y, text)
        painter.end()

        # Convert premultiplied RGBA QImage -> straight RGBA PIL Image
        ptr = img.bits()
        arr = np.frombuffer(ptr, dtype=np.uint8, count=width * height * 4).reshape(
            (height, width, 4)
        ).copy()

        # Un-premultiply alpha cleanly where alpha > 0
        alpha = arr[:, :, 3:4].astype(np.float32)
        rgb = arr[:, :, :3].astype(np.float32)
        mask = alpha > 0
        rgb[mask[:, :, 0]] = np.clip(
            rgb[mask[:, :, 0]] * (255.0 / alpha[mask[:, :, 0]]), 0.0, 255.0
        )
        out = np.dstack((rgb.astype(np.uint8), arr[:, :, 3]))
        return Image.fromarray(out, mode="RGBA")


def shape_rtl_for_pillow(text: str, script: str, rtl: bool) -> str:
    """Apply Arabic glyph joining and Unicode BiDi reordering for Pillow fallback."""
    if not rtl:
        return text
    processed = text
    if script == "arabic":
        processed = arabic_reshaper.reshape(processed)
    return get_display(processed)


class MultilingualTextRenderer:
    """
    Renders verified multilingual phrases to RGBA Pillow images with optional
    subtle glow halos and palette tinting.
    """

    def __init__(self, rules: Dict[str, ScriptRule]) -> None:
        self.rules = rules
        self.font_resolver = FontResolver()
        self._has_raqm = bool(pil_features.check("raqm"))
        self._qt_shaper = _QtComplexShaper() if not self._has_raqm else None

    def _render_white_glyph_pil(
        self,
        entry: TranslationEntry,
        pixel_size: int,
    ) -> Tuple[Image.Image, Path, bool]:
        rule = self.rules[entry.script]
        scaled_size = max(8, int(round(pixel_size * rule.scale_factor)))
        font_path, exact_coverage = self.font_resolver.resolve_for_text(
            entry.text, rule.font_candidates
        )

        # Complex scripts without libraqm use Qt's HarfBuzz/DirectWrite shaper
        if (
            not self._has_raqm
            and rule.complex_shaping
            and self._qt_shaper is not None
            and self._qt_shaper.available
        ):
            shaped_img = self._qt_shaper.rasterize_white_mask(
                entry.text, font_path, scaled_size
            )
            if shaped_img is not None:
                return shaped_img, font_path, exact_coverage

        # Standard Pillow FreeType path (with arabic-reshaper + python-bidi if RTL)
        pil_font = self.font_resolver.get_pil_font(font_path, scaled_size)
        display_text = (
            entry.text
            if self._has_raqm
            else shape_rtl_for_pillow(entry.text, entry.script, entry.rtl)
        )

        dummy = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
        draw = ImageDraw.Draw(dummy)
        bbox = draw.textbbox((0, 0), display_text, font=pil_font)
        w = max(8, (bbox[2] - bbox[0]) + 10)
        h = max(8, (bbox[3] - bbox[1]) + 10)

        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        canvas_draw = ImageDraw.Draw(canvas)
        canvas_draw.text(
            (5 - bbox[0], 5 - bbox[1]),
            display_text,
            font=pil_font,
            fill=(255, 255, 255, 255),
        )
        return canvas, font_path, exact_coverage

    def render_phrase_image(
        self,
        entry: TranslationEntry,
        pixel_size: int,
        color: Tuple[int, int, int],
        glow_strength: float = 0.45,
        glow_radius: float = 1.6,
    ) -> Tuple[Image.Image, Path, bool]:
        """
        Render a phrase with tight alpha cropping, palette color, and soft glow.
        """
        white_glyph, font_path, exact_coverage = self._render_white_glyph_pil(
            entry, pixel_size
        )

        # Tightly crop empty padding around the glyph, then add controlled glow margin
        alpha_bbox = white_glyph.getbbox()
        if alpha_bbox:
            white_glyph = white_glyph.crop(alpha_bbox)

        margin = max(2, int(round(glow_radius * 2.5)))
        padded = Image.new(
            "RGBA",
            (white_glyph.width + margin * 2, white_glyph.height + margin * 2),
            (0, 0, 0, 0),
        )
        padded.paste(white_glyph, (margin, margin), white_glyph)

        # Tint glyph alpha with target RGB color
        arr = np.array(padded, dtype=np.uint8)
        alpha_ch = arr[:, :, 3]

        tinted = np.zeros_like(arr)
        tinted[:, :, 0] = color[0]
        tinted[:, :, 1] = color[1]
        tinted[:, :, 2] = color[2]
        tinted[:, :, 3] = alpha_ch
        crisp_img = Image.fromarray(tinted, mode="RGBA")

        if glow_strength <= 0.0:
            return crisp_img, font_path, exact_coverage

        # Subtle halo behind text for atmospheric depth
        glow_alpha = np.clip(alpha_ch.astype(np.float32) * glow_strength, 0, 255).astype(
            np.uint8
        )
        glow_arr = np.zeros_like(arr)
        glow_arr[:, :, 0] = min(255, int(color[0] * 0.9 + 25))
        glow_arr[:, :, 1] = min(255, int(color[1] * 0.9 + 15))
        glow_arr[:, :, 2] = min(255, int(color[2] * 0.9 + 25))
        glow_arr[:, :, 3] = glow_alpha
        glow_img = Image.fromarray(glow_arr, mode="RGBA").filter(
            ImageFilter.GaussianBlur(radius=glow_radius)
        )

        composed = Image.alpha_composite(glow_img, crisp_img)
        return composed, font_path, exact_coverage


# =============================================================================
# VERIFICATION CONTACT SHEET GENERATOR
# =============================================================================

def generate_typography_contact_sheet(
    entries: Sequence[TranslationEntry],
    renderer: MultilingualTextRenderer,
    output_path: Path,
    columns: int = 4,
) -> Tuple[int, List[str]]:
    """
    Render every entry in the dataset onto a dark contact sheet PNG so we can
    visually verify all 100+ languages and check for missing glyphs.

    Returns:
        (covered_count, missing_coverage_ids)
    """
    rows = (len(entries) + columns - 1) // columns
    cell_w, cell_h = 440, 64
    margin = 24
    sheet_w = columns * cell_w + margin * 2
    sheet_h = rows * cell_h + margin * 2 + 56

    sheet = Image.new("RGBA", (sheet_w, sheet_h), (6, 8, 22, 255))
    draw = ImageDraw.Draw(sheet)

    label_font_path, _ = renderer.font_resolver.resolve_for_text(
        "English 123", ("segoeui.ttf", "arial.ttf")
    )
    title_font = renderer.font_resolver.get_pil_font(label_font_path, 24)
    label_font = renderer.font_resolver.get_pil_font(label_font_path, 13)

    draw.text(
        (margin, 16),
        f"Multilingual Typography Verification — {len(entries)} Verified Expressions",
        font=title_font,
        fill=(255, 240, 245, 255),
    )

    palette = [
        config.COLORS["soft_white"],
        config.COLORS["rose_pink"],
        config.COLORS["cosmic_pink"],
        config.COLORS["electric_violet"],
    ]

    covered = 0
    missing_ids: List[str] = []

    for idx, entry in enumerate(entries):
        r = idx // columns
        c = idx % columns
        x0 = margin + c * cell_w
        y0 = margin + 52 + r * cell_h

        draw.rectangle(
            (x0 + 4, y0 + 4, x0 + cell_w - 6, y0 + cell_h - 4),
            fill=(13, 17, 42, 255),
            outline=(68, 32, 95, 180),
            width=1,
        )

        label = f"{idx + 1}. {entry.language}"
        if entry.gender_note != "neutral":
            label += f" [{entry.gender_note}]"
        draw.text((x0 + 14, y0 + 8), label, font=label_font, fill=(180, 170, 210, 255))

        color = palette[idx % len(palette)]
        phrase_img, _, exact = renderer.render_phrase_image(
            entry, pixel_size=19, color=color, glow_strength=0.30, glow_radius=1.2
        )
        if exact:
            covered += 1
        else:
            missing_ids.append(entry.id)

        # Fit smoothly inside cell width if phrase is very long
        max_w = cell_w - 28
        if phrase_img.width > max_w:
            ratio = max_w / phrase_img.width
            phrase_img = phrase_img.resize(
                (max_w, max(8, int(phrase_img.height * ratio))),
                Image.Resampling.LANCZOS,
            )

        sheet.alpha_composite(phrase_img, (x0 + 14, y0 + 26))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(output_path, format="PNG")
    return covered, missing_ids


# =============================================================================
# PYGAME SPRITE BANK (PRE-RENDERED TEXT SURFACES FOR 22,000 PARTICLES)
# =============================================================================

class SpriteBank:
    """
    Pre-renders every multilingual expression across discrete size tiers,
    palette colors, and opacity levels into Pygame RGBA Surfaces.

    Why pre-render?
    Drawing text with fonts or calling `.set_alpha()` 22,000 times per frame
    would bottleneck Python. Pre-rendering cached surfaces lets `Renderer` draw
    all 22,000 twinkling, fading particles in a single C-level `fblits()` call.
    """

    DEFAULT_TIERS: Tuple[int, ...] = (6, 10, 15, 22, 30)
    DEFAULT_ALPHAS: Tuple[float, ...] = (0.24, 0.48, 0.76, 1.0)
    DEFAULT_COLOR_KEYS: Tuple[str, ...] = (
        "soft_white",
        "rose_pink",
        "cosmic_pink",
        "electric_violet",
        "deep_crimson",
    )

    def __init__(
        self,
        entries: Sequence[TranslationEntry],
        renderer: MultilingualTextRenderer,
        colors: Dict[str, Tuple[int, int, int]],
        tier_sizes: Tuple[int, ...] = DEFAULT_TIERS,
        alpha_levels: Tuple[float, ...] = DEFAULT_ALPHAS,
        color_keys: Tuple[str, ...] = DEFAULT_COLOR_KEYS,
    ) -> None:
        import pygame

        self.entries = list(entries)
        self.tier_sizes = tier_sizes
        self.alpha_levels = alpha_levels
        self.color_keys = color_keys
        self.palette: Tuple[Tuple[int, int, int], ...] = tuple(
            colors[k] for k in color_keys
        )

        # surfaces[phrase_idx][tier_idx][color_idx][alpha_idx] -> pygame.Surface
        self.surfaces: List[List[List[List[pygame.Surface]]]] = []
        self.half_sizes: np.ndarray = np.zeros(
            (len(self.entries), len(self.tier_sizes), 2), dtype=np.float32
        )
        flat_list: List[pygame.Surface] = []

        max_tier = max(self.tier_sizes)
        has_display = pygame.display.get_surface() is not None

        for p_idx, entry in enumerate(self.entries):
            master_white, _, _ = renderer._render_white_glyph_pil(entry, max_tier)
            bbox = master_white.getbbox()
            if bbox:
                master_white = master_white.crop(bbox)

            tier_list: List[List[List[pygame.Surface]]] = []
            for t_idx, tier_px in enumerate(self.tier_sizes):
                scale = tier_px / float(max_tier)
                tw = max(4, int(round(master_white.width * scale)))
                th = max(4, int(round(master_white.height * scale)))
                resized = (
                    master_white
                    if tier_px == max_tier
                    else master_white.resize((tw, th), Image.Resampling.LANCZOS)
                )

                pad = 1 if tier_px <= 10 else 3
                padded = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
                padded.paste(resized, (pad, pad), resized)
                base_alpha = np.array(padded, dtype=np.uint8)[:, :, 3]
                sh, sw = base_alpha.shape
                self.half_sizes[p_idx, t_idx, 0] = sw * 0.5
                self.half_sizes[p_idx, t_idx, 1] = sh * 0.5

                # Readable tiers (>=15px) get a subtle dark cosmic shadow cushion
                # behind crisp letters so text stays legible over bright regions.
                shadow_alpha = None
                if tier_px >= 15:
                    sh_img = Image.fromarray(base_alpha, mode="L").filter(
                        ImageFilter.GaussianBlur(radius=1.3)
                    )
                    shadow_alpha = np.clip(
                        np.array(sh_img, dtype=np.float32) * 0.85, 0, 255
                    )

                fg_alpha = base_alpha.astype(np.float32)
                color_list: List[List[pygame.Surface]] = []
                for rgb in self.palette:
                    alpha_list: List[pygame.Surface] = []
                    for alpha_mul in self.alpha_levels:
                        rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
                        a_fg = np.clip(fg_alpha * alpha_mul, 0, 255)
                        if shadow_alpha is not None:
                            a_bg = np.clip(shadow_alpha * alpha_mul, 0, 255)
                            fg_w = a_fg / 255.0
                            bg_w = (a_bg / 255.0) * (1.0 - fg_w)
                            out_a = np.clip(fg_w + bg_w, 1e-5, 1.0)
                            # Deep space shadow RGB = (4, 4, 16)
                            rgba[:, :, 0] = np.clip(
                                (rgb[0] * fg_w + 4.0 * bg_w) / out_a, 0, 255
                            ).astype(np.uint8)
                            rgba[:, :, 1] = np.clip(
                                (rgb[1] * fg_w + 4.0 * bg_w) / out_a, 0, 255
                            ).astype(np.uint8)
                            rgba[:, :, 2] = np.clip(
                                (rgb[2] * fg_w + 16.0 * bg_w) / out_a, 0, 255
                            ).astype(np.uint8)
                            rgba[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
                        else:
                            rgba[:, :, 0] = rgb[0]
                            rgba[:, :, 1] = rgb[1]
                            rgba[:, :, 2] = rgb[2]
                            rgba[:, :, 3] = a_fg.astype(np.uint8)

                        surf = pygame.image.frombuffer(
                            rgba.tobytes(), (sw, sh), "RGBA"
                        )
                        if has_display:
                            surf = surf.convert_alpha()
                        alpha_list.append(surf)
                        flat_list.append(surf)
                    color_list.append(alpha_list)
                tier_list.append(color_list)
            self.surfaces.append(tier_list)

        self.flat_surfaces: Tuple[pygame.Surface, ...] = tuple(flat_list)

    @property
    def total_surfaces(self) -> int:
        return len(self.flat_surfaces)


