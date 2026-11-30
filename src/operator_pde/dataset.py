"""Generate solver-backed HDF5 datasets with reproducible sample splits."""

from dataclasses import asdict, dataclass
import json
from numbers import Integral, Real
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from . import __version__
from .one_d import solve_advection, solve_burgers, solve_heat, solve_wave
from .one_d import solve_poisson as solve_poisson_1d
from .two_d import solve_allen_cahn, solve_darcy, solve_reaction_diffusion
from .two_d import solve_poisson as solve_poisson_2d


@dataclass(frozen=True)
class DatasetConfig:
    equation: str
    samples: int = 32
    nx: int = 64
    ny: int = 64
    t_final: float = 0.5
    snapshots: int = 11
    seed: int = 0
    dtype: str = "float32"
    train_fraction: float = 0.8
    val_fraction: float = 0.1


@dataclass(frozen=True)
class Equation:
    channels: tuple[str, ...]
    dimensions: int
    temporal: bool
    grid_placement: str


EQUATIONS = {
    "poisson1d": Equation(("source",), 1, False, "nodes"),
    "heat1d": Equation(("initial", "diffusivity"), 1, True, "nodes"),
    "burgers1d": Equation(("initial", "viscosity"), 1, True, "cell_centers"),
    "advection1d": Equation(("initial", "velocity"), 1, True, "cell_centers"),
    "wave1d": Equation(("displacement", "velocity", "wave_speed"), 1, True, "nodes"),
    "poisson2d": Equation(("source",), 2, False, "nodes"),
    "darcy2d": Equation(("permeability", "source"), 2, False, "nodes"),
    "reaction_diffusion2d": Equation(
        ("initial", "diffusivity", "reaction_rate"), 2, True, "nodes"
    ),
    "allen_cahn2d": Equation(("initial", "diffusivity", "reaction_rate"), 2, True, "nodes"),
}


def _validate(config: DatasetConfig) -> Equation:
    if config.equation not in EQUATIONS:
        raise ValueError(f"Unknown equation {config.equation!r}. Choose from {', '.join(EQUATIONS)}.")
    equation = EQUATIONS[config.equation]
    integers = {"samples": 3, "nx": 8, "seed": 0}
    if equation.dimensions == 2:
        integers["ny"] = 8
    if equation.temporal:
        integers["snapshots"] = 2
    for name, minimum in integers.items():
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")

    if equation.temporal and (
        not isinstance(config.t_final, Real)
        or not np.isfinite(config.t_final)
        or config.t_final <= 0
    ):
        raise ValueError("t_final must be positive and finite.")
    if config.dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64.")
    fractions = (config.train_fraction, config.val_fraction)
    if (
        not all(
            isinstance(fraction, Real) and np.isfinite(fraction) and 0 < fraction < 1
            for fraction in fractions
        )
        or sum(fractions) >= 1
    ):
        raise ValueError("Train and validation fractions must be positive and sum to less than 1.")
    return equation


def _split_indices(
    rng: np.random.Generator, config: DatasetConfig
) -> dict[str, np.ndarray]:
    train_fraction, val_fraction = config.train_fraction, config.val_fraction
    fractions = [train_fraction, val_fraction, 1.0 - (train_fraction + val_fraction)]
    counts = np.asarray(fractions) * config.samples
    allocated = np.maximum(np.floor(counts).astype(int), 1)
    while allocated.sum() > config.samples:
        excess = np.where(allocated > 1, allocated - counts, -np.inf)
        allocated[np.argmax(excess)] -= 1
    while allocated.sum() < config.samples:
        allocated[np.argmax(counts - allocated)] += 1
    indices = rng.permutation(config.samples)
    train, val, test = np.split(indices, np.cumsum(allocated)[:2])
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def _sine_modes(grid: np.ndarray, count: int) -> np.ndarray:
    mode = np.arange(1, count + 1)[:, None]
    return np.sin(np.pi * mode * grid) / mode


def _periodic_modes(grid: np.ndarray, count: int) -> np.ndarray:
    mode = np.arange(1, count + 1)[:, None]
    phase = 2 * np.pi * mode * grid
    return np.concatenate((np.cos(phase) / mode, np.sin(phase) / mode))


def _sample(
    rng: np.random.Generator,
    name: str,
    x: np.ndarray,
    y: np.ndarray | None,
    t: np.ndarray | None,
) -> tuple[list[np.ndarray | float], np.ndarray]:
    dx = x[1] - x[0]
    x_modes = min(4, (x.size - 1) // 2)
    if name == "poisson1d":
        basis = _sine_modes(x, x_modes)
        source = rng.normal(size=x_modes) @ basis
        return [source], solve_poisson_1d(source, dx)
    if y is None:
        basis = _periodic_modes(x, x_modes)
        if name in ("burgers1d", "advection1d"):
            # Use cell averages of the continuous Fourier input.
            basis *= np.tile(np.sinc(np.arange(1, x_modes + 1) * dx), 2)[:, None]
        initial = rng.normal(scale=0.25) + rng.normal(scale=0.5, size=len(basis)) @ basis
        if name == "heat1d":
            diffusivity = rng.uniform(0.005, 0.05)
            return [initial, diffusivity], solve_heat(initial, dx, t, diffusivity)
        if name == "burgers1d":
            viscosity = rng.uniform(0.001, 0.02)
            return [initial, viscosity], solve_burgers(initial, dx, t, viscosity)
        if name == "advection1d":
            velocity = rng.uniform(0.2, 1.5) * rng.choice((-1, 1))
            return [initial, velocity], solve_advection(initial, dx, t, velocity)
        velocity = rng.normal(scale=0.2) + rng.normal(scale=0.5, size=len(basis)) @ basis
        wave_speed = rng.uniform(0.5, 2.0)
        return [initial, velocity, wave_speed], solve_wave(initial, velocity, dx, t, wave_speed)

    dy = y[1] - y[0]
    y_modes = min(4, (y.size - 1) // 2)
    if name in ("darcy2d", "poisson2d"):
        bx, by = _sine_modes(x, x_modes), _sine_modes(y, y_modes)
        if name == "poisson2d":
            source = by.T @ rng.normal(size=(len(by), len(bx))) @ bx
            return [source], solve_poisson_2d(source, dx, dy)
        coefficients = rng.normal(scale=0.55, size=(len(by), len(bx)))
        permeability = np.exp(np.clip(rng.normal(scale=0.3) + by.T @ coefficients @ bx, -3, 3))
        source_coefficients = rng.normal(size=(len(by), len(bx)))
        source = 1.0 + 0.4 * (by.T @ source_coefficients @ bx)
        return [permeability, source], solve_darcy(permeability, source, dx, dy)

    bx, by = _periodic_modes(x, x_modes), _periodic_modes(y, y_modes)
    coefficients = rng.normal(scale=0.6, size=(len(by), len(bx)))
    if name == "allen_cahn2d":
        initial = np.tanh(rng.uniform(-0.35, 0.35) + by.T @ coefficients @ bx)
        diffusivity = rng.uniform(0.001, 0.01)
        reaction_rate = rng.uniform(0.5, 3.0)
        result = solve_allen_cahn(initial, dx, dy, t, diffusivity, reaction_rate)
        return [initial, diffusivity, reaction_rate], result

    logits = rng.uniform(-2, -0.5) + by.T @ coefficients @ bx
    initial = 1.0 / (1.0 + np.exp(-logits))
    diffusivity = rng.uniform(0.001, 0.02)
    reaction_rate = rng.uniform(0.5, 3.0)
    result = solve_reaction_diffusion(initial, dx, dy, t, diffusivity, reaction_rate)
    return [initial, diffusivity, reaction_rate], result


def _write_dataset(path: Path, config: DatasetConfig, equation: Equation) -> None:
    x = np.linspace(0, 1, config.nx, endpoint=not equation.temporal)
    y = None
    if equation.dimensions == 2:
        y = np.linspace(0, 1, config.ny, endpoint=not equation.temporal)
    t = np.linspace(0, config.t_final, config.snapshots) if equation.temporal else None
    spatial_axes = ("x",) if y is None else ("y", "x")
    spatial_shape = (config.nx,) if y is None else (config.ny, config.nx)
    inputs_shape = (config.samples, len(equation.channels), *spatial_shape)
    targets_shape = (config.samples, 1, *spatial_shape)
    target_axes = ("sample", "channel", *spatial_axes)
    if equation.temporal:
        targets_shape = (config.samples, config.snapshots, 1, *spatial_shape)
        target_axes = ("sample", "time", "channel", *spatial_axes)

    sample_seed, split_seed = np.random.SeedSequence(int(config.seed)).spawn(2)
    sample_rng = np.random.default_rng(sample_seed)
    splits = _split_indices(np.random.default_rng(split_seed), config)
    config_values = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in asdict(config).items()
    }
    with h5py.File(path, "w") as dataset:
        dataset.attrs["schema_version"] = 1
        dataset.attrs["generator_version"] = __version__
        dataset.attrs["equation"] = config.equation
        dataset.attrs["boundary"] = "periodic" if equation.temporal else "zero_dirichlet"
        dataset.attrs["grid_placement"] = equation.grid_placement
        dataset.attrs["config_json"] = json.dumps(config_values, sort_keys=True)
        dataset.attrs["input_channels_json"] = json.dumps(equation.channels)
        dataset.attrs["input_axes_json"] = json.dumps(("sample", "channel", *spatial_axes))
        dataset.attrs["target_axes_json"] = json.dumps(target_axes)
        grid = dataset.create_group("grid")
        grid["x"] = x
        if y is not None:
            grid["y"] = y
        if t is not None:
            grid["t"] = t
        split_group = dataset.create_group("splits")
        for name, indices in splits.items():
            split_group[name] = indices.astype(np.int64, copy=False)

        # Separate time slices in 2D to keep single-time reads inexpensive.
        if equation.temporal:
            target_chunk = (1, 1, 1, *spatial_shape)
        else:
            target_chunk = (1, 1, *spatial_shape)
        options = {"dtype": config.dtype, "compression": "gzip", "shuffle": True}
        inputs = dataset.create_dataset(
            "inputs", inputs_shape, chunks=(1, *inputs_shape[1:]), **options
        )
        targets = dataset.create_dataset("targets", targets_shape, chunks=target_chunk, **options)

        for index in range(config.samples):
            channels, solution = _sample(sample_rng, config.equation, x, y, t)
            fields = np.stack(np.broadcast_arrays(*channels)).astype(config.dtype, copy=False)
            target = np.expand_dims(solution, axis=1 if equation.temporal else 0)
            target = target.astype(config.dtype, copy=False)
            if not np.isfinite(fields).all() or not np.isfinite(target).all():
                raise FloatingPointError(f"Sample {index} contains non-finite values.")
            inputs[index] = fields
            targets[index] = target


def generate_dataset(config: DatasetConfig, output_path: str | os.PathLike[str]) -> Path:
    """Write a dataset one sample at a time and publish it without overwriting."""
    equation = _validate(config)
    path = Path(output_path)
    if os.path.lexists(path):
        raise FileExistsError(f"{path} already exists.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix=".operator-pde-", suffix=".h5", delete=False
    ) as file:
        temporary_path = Path(file.name)
    try:
        _write_dataset(temporary_path, config, equation)
        if os.name == "nt":
            # On Windows rename fails if the destination already exists.
            temporary_path.rename(path)
        else:
            os.link(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path
