"""Numerical solvers on uniform one-dimensional grids."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_banded


def _real_vector(values: ArrayLike, name: str, minimum_size: int) -> NDArray[np.float64]:
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real")
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != 1 or array.size < minimum_size or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite vector with at least {minimum_size} entries")
    return array


def _real_scalar(value: float, name: str, *, allow_zero: bool = False) -> float:
    array = np.asarray(value)
    if array.ndim != 0 or np.iscomplexobj(array):
        raise ValueError(f"{name} must be a real scalar")
    result = float(array)
    if not np.isfinite(result) or result < 0 or (result == 0 and not allow_zero):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return result


def _output_times(times: ArrayLike) -> NDArray[np.float64]:
    times = _real_vector(times, "times", 1)
    if times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("times must start at zero and strictly increase")
    return times


def solve_poisson(source: ArrayLike, dx: float) -> NDArray[np.float64]:
    """Solve ``-u_xx = source`` using centered differences and zero endpoint values.

    ``source`` and the returned solution use the same endpoint-inclusive grid.
    The forcing enters the linear system at the interior nodes.
    """
    source = _real_vector(source, "source", 3)
    dx = _real_scalar(dx, "dx")
    interior_size = source.size - 2
    bands = np.full((3, interior_size), -1.0)
    bands[1] = 2.0
    solution = np.zeros_like(source)
    solution[1:-1] = solve_banded((1, 1), bands, (dx * dx) * source[1:-1])
    return solution


def solve_heat(
    initial: ArrayLike, dx: float, times: ArrayLike, diffusivity: float
) -> NDArray[np.float64]:
    """Solve ``u_t = diffusivity * u_xx`` on a periodic Fourier grid.

    The periodic grid has spacing ``dx`` and excludes the repeated endpoint.
    Each Fourier mode is evolved exactly in time. The output has shape
    ``(len(times), len(initial))``, with the initial condition in the first row.
    """
    initial = _real_vector(initial, "initial", 3)
    dx = _real_scalar(dx, "dx")
    times = _output_times(times)
    diffusivity = _real_scalar(diffusivity, "diffusivity", allow_zero=True)
    if diffusivity == 0:
        return np.broadcast_to(initial, (times.size, initial.size)).copy()

    spectrum = np.fft.rfft(initial)
    angular_frequencies = 2.0 * np.pi * np.fft.rfftfreq(initial.size, d=dx)
    decay_rates = diffusivity * angular_frequencies**2
    solution = np.empty((times.size, initial.size), dtype=np.float64)
    solution[0] = initial
    for index, time in enumerate(times[1:], start=1):
        solution[index] = np.fft.irfft(spectrum * np.exp(-time * decay_rates), n=initial.size)
    return solution


def _burgers_rhs(state: NDArray[np.float64], dx: float, viscosity: float) -> NDArray[np.float64]:
    right = np.roll(state, -1)
    jump = right - state
    speed = np.maximum(np.abs(state), np.abs(right))
    flux = 0.25 * (state**2 + right**2) - 0.5 * speed * jump - (viscosity / dx) * jump
    return (np.roll(flux, 1) - flux) / dx


def solve_burgers(
    initial: ArrayLike, dx: float, times: ArrayLike, viscosity: float
) -> NDArray[np.float64]:
    """Solve ``u_t + (u²/2)_x = viscosity * u_xx`` on a periodic grid.

    Initial values are cell averages on the equally spaced periodic cells.
    The conservative spatial discretization combines a Rusanov convective flux
    and centered diffusive flux. SSP RK2 uses a combined advective-diffusive
    time-step limit and lands on each requested output time.
    """
    state = _real_vector(initial, "initial", 3)
    dx = _real_scalar(dx, "dx")
    times = _output_times(times)
    viscosity = _real_scalar(viscosity, "viscosity", allow_zero=True)
    solution = np.empty((times.size, state.size), dtype=np.float64)
    solution[0] = state

    diffusion_rate = (2.0 * (viscosity / dx)) / dx
    current_time = 0.0
    for index, target_time in enumerate(times[1:], start=1):
        while current_time < target_time:
            rate = float(np.max(np.abs(state))) / dx + diffusion_rate
            remaining = target_time - current_time
            step = min(remaining, 0.45 / rate) if rate > 0 else remaining
            next_time = target_time if step == remaining else current_time + step
            if next_time <= current_time:
                raise ValueError("Burgers time step is too small to advance the solution")
            stage = state + step * _burgers_rhs(state, dx, viscosity)
            state = 0.5 * state + 0.5 * (stage + step * _burgers_rhs(stage, dx, viscosity))
            if not np.all(np.isfinite(state)):
                raise FloatingPointError("Burgers solution contains nonfinite values")
            current_time = next_time
        solution[index] = state
    return solution
