"""Numerical solvers on rectangular grids with spatial axes ordered as (y, x)."""

from collections.abc import Callable
from math import ceil

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import dstn, idstn
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

FloatArray = NDArray[np.float64]


def _field(values: ArrayLike, name: str, minimum_points: int) -> FloatArray:
    values = np.asarray(values)
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < minimum_points:
        raise ValueError(f"{name} must be a 2D array with at least {minimum_points} points per axis")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    return values


def _spacing(dx: float, dy: float) -> tuple[float, float]:
    dx, dy = float(dx), float(dy)
    if not (0.0 < dx < np.inf and 0.0 < dy < np.inf):
        raise ValueError("dx and dy must be finite and positive")
    return dx, dy


def _harmonic_mean(first: FloatArray, second: FloatArray) -> FloatArray:
    lower = np.minimum(first, second)
    upper = np.maximum(first, second)
    return lower * (2.0 / (1.0 + lower / upper))


def solve_poisson(source: ArrayLike, dx: float, dy: float) -> FloatArray:
    """Solve -Laplacian(u) = source with zero Dirichlet data.

    The nodal grid includes all four boundary edges and has shape (ny, nx).
    The centered five-point difference operator is diagonalized by the
    type-I discrete sine transform on the interior nodes.
    """
    source = _field(source, "source", 3)
    dx, dy = _spacing(dx, dy)
    ny, nx = source.shape
    eigen_x = (2.0 * np.sin(np.pi * np.arange(1, nx - 1) / (2 * (nx - 1))) / dx) ** 2
    eigen_y = (2.0 * np.sin(np.pi * np.arange(1, ny - 1) / (2 * (ny - 1))) / dy) ** 2
    coefficients = dstn(source[1:-1, 1:-1], type=1, norm="ortho")
    coefficients /= eigen_y[:, None] + eigen_x[None, :]
    result = np.zeros_like(source)
    result[1:-1, 1:-1] = idstn(coefficients, type=1, norm="ortho")
    return result


def solve_darcy(permeability: ArrayLike, source: ArrayLike, dx: float, dy: float) -> FloatArray:
    """Solve -div(permeability * grad(u)) = source with zero Dirichlet data.

    Both arrays have shape (ny, nx) and include all four boundary edges.
    Positive nodal permeability is averaged harmonically at each face.
    Balancing face fluxes gives a symmetric five-point system for the
    interior unknowns. The result has the same shape as the input fields.
    """
    permeability = _field(permeability, "permeability", 3)
    source = _field(source, "source", 3)
    dx, dy = _spacing(dx, dy)
    if permeability.shape != source.shape:
        raise ValueError("permeability and source must have the same shape")
    if np.any(permeability <= 0.0):
        raise ValueError("permeability must be strictly positive")

    horizontal_faces = _harmonic_mean(permeability[1:-1, :-1], permeability[1:-1, 1:]) / dx**2
    vertical_faces = _harmonic_mean(permeability[:-1, 1:-1], permeability[1:, 1:-1]) / dy**2
    diagonal = (
        horizontal_faces[:, :-1] + horizontal_faces[:, 1:]
        + vertical_faces[:-1, :] + vertical_faces[1:, :]
    )

    ids = np.arange(diagonal.size).reshape(diagonal.shape)
    west, east = ids[:, :-1].ravel(), ids[:, 1:].ravel()
    south, north = ids[:-1, :].ravel(), ids[1:, :].ravel()
    horizontal_coupling = -horizontal_faces[:, 1:-1].ravel()
    vertical_coupling = -vertical_faces[1:-1, :].ravel()
    rows = np.concatenate((ids.ravel(), west, east, south, north))
    cols = np.concatenate((ids.ravel(), east, west, north, south))
    coefficients = np.concatenate((
        diagonal.ravel(), horizontal_coupling, horizontal_coupling,
        vertical_coupling, vertical_coupling,
    ))
    operator = coo_matrix((coefficients, (rows, cols)), shape=(ids.size, ids.size)).tocsc()
    result = np.zeros_like(source)
    interior = spsolve(operator, source[1:-1, 1:-1].ravel())
    result[1:-1, 1:-1] = interior.reshape(ids.shape)
    return result


def _logistic(state: FloatArray, reaction_time: float) -> FloatArray:
    denominator = state + (1.0 - state) * np.exp(-reaction_time)
    return np.divide(state, denominator, out=np.zeros_like(state), where=denominator > 0.0)


def _cubic_reaction(state: FloatArray, reaction_time: float) -> FloatArray:
    decay = np.exp(-reaction_time)
    denominator = np.hypot(state, np.sqrt(1.0 - state**2) * decay)
    return np.divide(state, denominator, out=np.zeros_like(state), where=denominator > 0.0)


def solve_reaction_diffusion(
    initial: ArrayLike,
    dx: float,
    dy: float,
    times: ArrayLike,
    diffusivity: float,
    reaction_rate: float,
    *,
    max_step: float = 0.01,
) -> FloatArray:
    """Solve u_t = diffusivity * Laplacian(u) + reaction_rate * u * (1 - u).

    The periodic grid excludes the repeated endpoint on each axis. Initial
    values must be in [0, 1]. The returned array has shape (nt, ny, nx), with
    the input field at time zero. Snapshot times are strictly increasing.

    Strang splitting combines exact logistic reaction and exact integration
    of the centered discrete Laplacian in Fourier space. When both terms are
    active, each output interval is divided into equal integration steps of
    at most max_step. Decrease max_step to reduce the temporal splitting error.
    """
    return _solve_periodic_reaction_diffusion(
        initial, dx, dy, times, diffusivity, reaction_rate, max_step,
        _logistic, bounds=(0, 1),
    )


def solve_allen_cahn(
    initial: ArrayLike,
    dx: float,
    dy: float,
    times: ArrayLike,
    diffusivity: float,
    reaction_rate: float,
    *,
    max_step: float = 0.01,
) -> FloatArray:
    """Solve u_t = diffusivity * Laplacian(u) + reaction_rate * (u - u**3).

    The periodic grid excludes the repeated endpoint on each axis. Initial
    values must be in [-1, 1]. Times must start at zero and increase strictly.
    The result has shape (nt, ny, nx).

    Strang splitting uses the exact pointwise cubic reaction flow and the
    Fourier solution of the centered discrete diffusion equation. When both
    terms are active, max_step bounds the splitting step size.
    """
    return _solve_periodic_reaction_diffusion(
        initial, dx, dy, times, diffusivity, reaction_rate, max_step,
        _cubic_reaction, bounds=(-1, 1),
    )


def _solve_periodic_reaction_diffusion(
    initial: ArrayLike,
    dx: float,
    dy: float,
    times: ArrayLike,
    diffusivity: float,
    reaction_rate: float,
    max_step: float,
    reaction: Callable[[FloatArray, float], FloatArray],
    bounds: tuple[int, int],
) -> FloatArray:
    initial = _field(initial, "initial", 2)
    dx, dy = _spacing(dx, dy)
    lower, upper = bounds
    if np.any((initial < lower) | (initial > upper)):
        raise ValueError(f"initial must lie in [{lower}, {upper}]")

    times = np.asarray(times)
    if np.iscomplexobj(times):
        raise ValueError("times must be real")
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or times.size == 0 or times[0] != 0.0:
        raise ValueError("times must be a nonempty 1D array starting at zero")
    if not np.isfinite(times).all() or np.any(times[1:] <= times[:-1]):
        raise ValueError("times must be finite and strictly increasing")

    diffusivity, reaction_rate, max_step = map(float, (diffusivity, reaction_rate, max_step))
    if not 0.0 <= diffusivity < np.inf:
        raise ValueError("diffusivity must be finite and nonnegative")
    if not 0.0 <= reaction_rate < np.inf:
        raise ValueError("reaction_rate must be finite and nonnegative")
    if not 0.0 < max_step < np.inf:
        raise ValueError("max_step must be finite and positive")

    trajectory = np.empty((times.size, *initial.shape), dtype=np.float64)
    trajectory[0] = initial
    if diffusivity == 0.0:
        for index, time in enumerate(times[1:], start=1):
            trajectory[index] = reaction(initial, float(time) * reaction_rate)
        return trajectory

    ny, nx = initial.shape
    wave_x = (2.0 * np.sin(np.pi * np.arange(nx // 2 + 1) / nx) / dx) ** 2
    wave_y = (2.0 * np.sin(np.pi * np.fft.fftfreq(ny)) / dy) ** 2
    decay = diffusivity * (wave_y[:, None] + wave_x[None, :])
    axes = (-2, -1)
    if reaction_rate == 0.0:
        coefficients = np.fft.rfft2(initial)
        for index, time in enumerate(times[1:], start=1):
            field = np.fft.irfft2(coefficients * np.exp(-time * decay), s=initial.shape, axes=axes)
            np.clip(field, lower, upper, out=trajectory[index])
        return trajectory

    state = initial
    for index, interval in enumerate(np.diff(times), start=1):
        step_count = ceil(float(interval) / max_step)
        step = float(interval) / step_count
        diffusion_multiplier = np.exp(-step * decay)
        half_reaction_time = (step / 2.0) * reaction_rate
        for _ in range(step_count):
            state = reaction(state, half_reaction_time)
            coefficients = np.fft.rfft2(state) * diffusion_multiplier
            state = np.fft.irfft2(coefficients, s=initial.shape, axes=axes)
            # The discrete diffusion step preserves this range in exact arithmetic.
            np.clip(state, lower, upper, out=state)
            state = reaction(state, half_reaction_time)
        trajectory[index] = state
    return trajectory
