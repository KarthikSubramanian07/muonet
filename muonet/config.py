"""YAML-driven run configuration.

A run config pins everything a result depends on: the scene, the detector
preset, the dosage, and the seed. Point the CLI at one of these and the number
it prints is reproducible. Scenes may be a built-in name or a full inline
specification of primitives, so users can describe their own geometry without
touching Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .geometry import Primitive, Scene, VoxelGrid
from .scenes import BUILTIN_SCENES

# Guard against a config that would allocate an absurd voxel grid (local OOM).
MAX_VOXELS = 128**3


@dataclass
class RunConfig:
    scene: str | dict[str, Any] = "tungsten_cube"
    detector: str = "realistic_sipm"
    dosage: int = 1024
    seed: int = 0
    grid_shape: tuple[int, int, int] = (32, 32, 32)
    grid_size_cm: tuple[float, float, float] = (32.0, 32.0, 32.0)

    def grid(self) -> VoxelGrid:
        return build_grid(self.grid_shape, self.grid_size_cm)

    def build_scene(self) -> Scene:
        return scene_from_spec(self.scene, self.grid())


def build_grid(shape: Any, size_cm: Any) -> VoxelGrid:
    """Build a voxel grid from config values, rejecting absurd sizes."""
    shape = tuple(int(s) for s in shape)
    if len(shape) != 3 or any(s < 1 for s in shape):
        raise ValueError(f"grid_shape must be three positive integers, got {shape}")
    if int(np.prod(shape)) > MAX_VOXELS:
        raise ValueError(
            f"grid_shape {shape} exceeds {MAX_VOXELS} voxels; refusing to allocate. "
            f"Keep the grid at or below 128^3."
        )
    return VoxelGrid(shape=shape, size_cm=tuple(float(s) for s in size_cm))


def scene_from_spec(spec: str | dict[str, Any], grid: VoxelGrid) -> Scene:
    """Build a scene from a built-in name or an inline primitive specification."""
    if isinstance(spec, str):
        if spec not in BUILTIN_SCENES:
            known = ", ".join(BUILTIN_SCENES)
            raise KeyError(f"unknown scene {spec!r}; known: {known}")
        return Scene.from_primitives(grid, "air", BUILTIN_SCENES[spec])
    if not isinstance(spec, dict):
        raise ValueError(
            f"scene must be a built-in name or a mapping with 'primitives', got "
            f"{type(spec).__name__}"
        )
    background = spec.get("background", "air")
    primitives = [_primitive_from_dict(p) for p in spec.get("primitives", [])]
    return Scene.from_primitives(grid, background, primitives)


def _primitive_from_dict(data: dict[str, Any]) -> Primitive:
    kwargs: dict[str, Any] = {"shape": data["shape"], "material": data["material"]}
    for key in ("center_cm", "size_cm"):
        if key in data:
            kwargs[key] = tuple(data[key])
    for key in ("radius_cm", "height_cm"):
        if key in data:
            kwargs[key] = float(data[key])
    return Primitive(**kwargs)


def load_run_config(path: str) -> RunConfig:
    """Load a run config from a YAML file."""
    try:
        data = yaml.safe_load(Path(path).read_text()) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    known = list(RunConfig.__dataclass_fields__)
    unknown = [str(k) for k in data if k not in known]
    if unknown:
        raise ValueError(
            f"{path} has unknown settings: {', '.join(unknown)}; known: {', '.join(known)}"
        )
    for key in ("grid_shape", "grid_size_cm"):
        if key in data:
            data[key] = tuple(data[key])
    return RunConfig(**data)
