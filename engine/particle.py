"""
Object-oriented Particle model and zero-copy Particle view.

Design notes for beginners:
- Storing 22,000 separate Python `Particle` objects in a list and updating them
  one by one in a Python `for` loop is slow. Instead, `ParticleSystem` stores
  all 22,000 particles side-by-side in fast NumPy arrays.
- This module provides both a standalone `Particle` data object and a
  `ParticleView` wrapper so you can inspect or manipulate any individual particle
  by index using clean object-oriented properties (`p.x`, `p.text`, `p.opacity`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    from engine.particle_system import ParticleSystem


@dataclass
class Particle:
    """Standalone object-oriented representation of a single text particle."""

    index: int
    x: float
    y: float
    target_x: float
    target_y: float
    vx: float
    vy: float
    ax: float
    ay: float
    rotation: float
    opacity: float
    scale: float
    depth: float
    glow: float
    language_id: str
    text: str
    phase: float


class ParticleView:
    """
    Lightweight OOP handle backed directly by `ParticleSystem` NumPy buffers.

    Reading or updating attributes on a `ParticleView` reads/writes directly into
    the underlying NumPy array without duplicating memory.
    """

    __slots__ = ("_system", "index")

    def __init__(self, system: ParticleSystem, index: int) -> None:
        self._system = system
        self.index = index

    @property
    def position(self) -> Tuple[float, float]:
        return (
            float(self._system.pos[self.index, 0]),
            float(self._system.pos[self.index, 1]),
        )

    @position.setter
    def position(self, value: Tuple[float, float]) -> None:
        self._system.pos[self.index, 0] = value[0]
        self._system.pos[self.index, 1] = value[1]

    @property
    def target_position(self) -> Tuple[float, float]:
        return (
            float(self._system.target[self.index, 0]),
            float(self._system.target[self.index, 1]),
        )

    @target_position.setter
    def target_position(self, value: Tuple[float, float]) -> None:
        self._system.target[self.index, 0] = value[0]
        self._system.target[self.index, 1] = value[1]

    @property
    def velocity(self) -> Tuple[float, float]:
        return (
            float(self._system.vel[self.index, 0]),
            float(self._system.vel[self.index, 1]),
        )

    @property
    def acceleration(self) -> Tuple[float, float]:
        return (
            float(self._system.acc[self.index, 0]),
            float(self._system.acc[self.index, 1]),
        )

    @property
    def rotation(self) -> float:
        return float(self._system.rotation[self.index])

    @property
    def opacity(self) -> float:
        return float(self._system.opacity[self.index])

    @property
    def scale(self) -> float:
        return float(self._system.scale[self.index])

    @property
    def depth(self) -> float:
        return float(self._system.depth[self.index])

    @property
    def glow(self) -> float:
        return float(self._system.glow[self.index])

    @property
    def phase(self) -> float:
        return float(self._system.phase[self.index])

    @property
    def language_id(self) -> str:
        p_idx = int(self._system.phrase_idx[self.index])
        return self._system.entries[p_idx].id

    @property
    def text(self) -> str:
        p_idx = int(self._system.phrase_idx[self.index])
        return self._system.entries[p_idx].text

    def to_particle(self) -> Particle:
        """Materialize a standalone `Particle` snapshot from the array buffers."""
        i = self.index
        s = self._system
        p_idx = int(s.phrase_idx[i])
        return Particle(
            index=i,
            x=float(s.pos[i, 0]),
            y=float(s.pos[i, 1]),
            target_x=float(s.target[i, 0]),
            target_y=float(s.target[i, 1]),
            vx=float(s.vel[i, 0]),
            vy=float(s.vel[i, 1]),
            ax=float(s.acc[i, 0]),
            ay=float(s.acc[i, 1]),
            rotation=float(s.rotation[i]),
            opacity=float(s.opacity[i]),
            scale=float(s.scale[i]),
            depth=float(s.depth[i]),
            glow=float(s.glow[i]),
            language_id=s.entries[p_idx].id,
            text=s.entries[p_idx].text,
            phase=float(s.phase[i]),
        )
