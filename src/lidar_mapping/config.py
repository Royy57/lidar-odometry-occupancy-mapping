"""Typed run configuration with YAML loading, dotted overrides and validation."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import ConfigError


@dataclass(frozen=True)
class PreprocessingConfig:
    min_range_m: float = 2.0
    """Minimum horizontal distance from the sensor; drops returns from the vehicle itself."""
    max_range_m: float = 35.0
    voxel_size_m: float = 0.4
    max_registration_points: int = 12_000
    registration_min_height_m: float | None = 0.3
    """Ego-frame height below which points are left out of ICP. None keeps all points.

    Ground rings travel with the sensor and bias ICP towards zero motion."""
    sampling_seed: int = 0


@dataclass(frozen=True)
class RegistrationConfig:
    max_correspondence_distance_m: float = 1.5
    max_iterations: int = 30
    relative_fitness: float = 1e-6
    relative_rmse: float = 1e-6
    min_points: int = 100
    min_fitness: float = 0.25
    max_rmse_m: float = 0.8
    local_map_radius_m: float | None = 50.0
    """Align each scan to all earlier points within this horizontal distance of the
    vehicle. None aligns to the previous scan only."""
    local_map_voxel_m: float = 0.4
    """The local map keeps one point per voxel of this size."""


@dataclass(frozen=True)
class MappingConfig:
    size_m: float = 100.0
    """Side length of the square map centred on the world origin."""
    resolution_m: float = 0.2
    min_height_m: float = 0.3
    max_height_m: float = 2.5
    azimuth_bin_deg: float = 0.5
    p_hit: float = 0.7
    """Inverse sensor model: occupancy probability of a cell containing a return."""
    p_free: float = 0.4
    """Inverse sensor model: occupancy probability of a cell crossed by a ray."""
    log_odds_limit: float = 4.0


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 7
    step_m: float = 0.5
    """Distance travelled between scans; 0.5 m at 20 Hz is 10 m/s."""
    yaw_amplitude_deg: float = 8.0
    yaw_period_scans: float = 60.0
    n_beams: int = 32
    n_azimuths: int = 1080
    range_noise_std_m: float = 0.02
    moving_vehicle: bool = True


@dataclass(frozen=True)
class Config:
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    mapping: MappingConfig = field(default_factory=MappingConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)

    def __post_init__(self) -> None:
        _validate(self)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Config:
        """Build a configuration from nested mappings; unknown keys are errors."""
        data = data or {}
        if not isinstance(data, dict):
            raise ConfigError("configuration must be a mapping of sections")
        sections = {f.name: f.default_factory for f in dataclasses.fields(cls)}
        _reject_unknown(data, sections, "section")
        return cls(
            **{name: _build_section(sections[name], name, data[name] or {}) for name in data}
        )


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load defaults, then a YAML file, then ``section.key=value`` overrides."""
    data: Any = {}
    if path is not None:
        try:
            data = yaml.safe_load(Path(path).read_text()) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"cannot read configuration {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"{path}: configuration must be a mapping of sections")
    for item in overrides or []:
        key, separator, raw = item.partition("=")
        section, dot, name = key.strip().partition(".")
        if not (separator and dot and section and name):
            raise ConfigError(f"override must look like section.key=value, got {item!r}")
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise ConfigError(f"cannot parse override {item!r}") from exc
        if not isinstance(data.setdefault(section, {}), dict):
            raise ConfigError(f"section {section!r} must be a mapping")
        data[section][name] = value
    return Config.from_dict(data)


def _reject_unknown(data: dict, known: dict, kind: str) -> None:
    unknown = sorted(str(key) for key in set(data) - set(known))
    if unknown:
        raise ConfigError(f"unknown {kind} {', '.join(unknown)}; expected {', '.join(known)}")


def _build_section(section_type: Any, section: str, values: Any) -> Any:
    if not isinstance(values, dict):
        raise ConfigError(f"section {section!r} must be a mapping")
    fields = {f.name: f for f in dataclasses.fields(section_type)}
    _reject_unknown(values, fields, f"key in {section!r}:")
    return section_type(
        **{
            name: _coerce(f"{section}.{name}", value, str(fields[name].type))
            for name, value in values.items()
        }
    )


def _coerce(name: str, value: Any, annotation: str) -> Any:
    if value is None and "None" in annotation:
        return None
    if annotation == "bool":
        if isinstance(value, bool):
            return value
    elif annotation == "int":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif not isinstance(value, bool):
        # YAML 1.1 reads "1e-6" as a string, so numeric strings are accepted here.
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        if math.isfinite(number):
            return number
    raise ConfigError(f"{name}: expected {annotation}, got {value!r}")


def _validate(config: Config) -> None:
    pre, reg, grid, syn = (
        config.preprocessing,
        config.registration,
        config.mapping,
        config.synthetic,
    )
    cells = grid.size_m / grid.resolution_m if grid.resolution_m > 0 else 0.0
    bins = 360.0 / grid.azimuth_bin_deg if grid.azimuth_bin_deg > 0 else 0.0
    checks = [
        (0 <= pre.min_range_m < pre.max_range_m, "need 0 <= min_range_m < max_range_m"),
        (pre.voxel_size_m > 0, "voxel_size_m must be positive"),
        (reg.min_points >= 3, "min_points must be at least 3"),
        (
            pre.max_registration_points >= reg.min_points,
            "max_registration_points must be at least min_points",
        ),
        (reg.max_correspondence_distance_m > 0, "max_correspondence_distance_m must be positive"),
        (reg.max_iterations >= 1, "max_iterations must be at least 1"),
        (0 <= reg.min_fitness <= 1, "min_fitness must lie in [0, 1]"),
        (reg.max_rmse_m > 0, "max_rmse_m must be positive"),
        (
            reg.local_map_radius_m is None or reg.local_map_radius_m > 0,
            "local_map_radius_m must be positive or null",
        ),
        (reg.local_map_voxel_m > 0, "local_map_voxel_m must be positive"),
        (
            cells >= 1 and math.isclose(cells, round(cells), rel_tol=1e-9),
            "size_m must be a positive whole multiple of resolution_m",
        ),
        (grid.min_height_m < grid.max_height_m, "need min_height_m < max_height_m"),
        (
            bins >= 1 and math.isclose(bins, round(bins), rel_tol=1e-9),
            "azimuth_bin_deg must divide 360 evenly",
        ),
        (0.5 < grid.p_hit < 1, "p_hit must lie in (0.5, 1)"),
        (0 < grid.p_free < 0.5, "p_free must lie in (0, 0.5)"),
        (grid.log_odds_limit > 0, "log_odds_limit must be positive"),
        (syn.n_beams >= 1 and syn.n_azimuths >= 1, "synthetic scan must contain rays"),
        (syn.range_noise_std_m >= 0, "range_noise_std_m must not be negative"),
        (syn.yaw_period_scans > 0, "yaw_period_scans must be positive"),
    ]
    problems = [message for ok, message in checks if not ok]
    if problems:
        raise ConfigError("invalid configuration: " + "; ".join(problems))
