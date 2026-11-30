import numpy as np
import pytest

from operator_pde.one_d import solve_burgers, solve_heat, solve_poisson


def test_poisson_zero_boundaries_and_second_order_convergence():
    errors = []
    for cells in (16, 32, 64):
        x = np.linspace(0.0, 1.0, cells + 1)
        exact = np.sin(np.pi * x)
        solution = solve_poisson(np.pi**2 * exact, dx=1.0 / cells)
        assert solution.dtype == np.float64
        assert (solution[0], solution[-1]) == (0.0, 0.0)
        errors.append(np.max(np.abs(solution - exact)))

    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.02)
    assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.02)


def test_poisson_accepts_one_interior_node():
    np.testing.assert_array_equal(solve_poisson([0.0, 8.0, 0.0], dx=0.5), [0.0, 1.0, 0.0])


@pytest.mark.parametrize("cells", [31, 32])
def test_heat_matches_periodic_fourier_mode(cells):
    x = np.arange(cells) / cells
    times = np.array([0.0, 0.01, 0.06, 0.25])
    diffusivity = 0.12
    mode = np.sin(4.0 * np.pi * x)
    initial = 0.3 + mode
    solution = solve_heat(initial, 1.0 / cells, times, diffusivity)
    exact = 0.3 + np.exp(-diffusivity * (4 * np.pi) ** 2 * times[:, None]) * mode
    np.testing.assert_array_equal(solution[0], initial)
    np.testing.assert_allclose(solution, exact, atol=1e-14, rtol=0)


def test_heat_zero_diffusivity_keeps_initial_state():
    initial = np.array([1.0, 2.0, -1.0])
    solution = solve_heat(initial, 0.2, [0.0, 0.1, 10.0], 0.0)
    np.testing.assert_array_equal(solution, np.stack([initial, initial, initial]))


@pytest.mark.parametrize("viscosity", [0.0, 0.05])
def test_burgers_conserves_mean_and_respects_bounds(viscosity):
    cells = 64
    x = np.arange(cells) / cells
    initial = 0.2 + np.sin(2.0 * np.pi * x)
    solution = solve_burgers(initial, 1.0 / cells, [0.0, 0.013, 0.15, 0.28], viscosity)
    np.testing.assert_array_equal(solution[0], initial)
    np.testing.assert_allclose(np.mean(solution, axis=1), np.mean(initial), atol=1e-14, rtol=0)
    assert np.min(solution) >= np.min(initial) - 1e-14
    assert np.max(solution) <= np.max(initial) + 1e-14
    assert np.max(np.abs(solution[-1] - initial)) > 0.1


def test_burgers_converges_to_smooth_characteristic_solution():
    final_time = 0.07
    errors = []
    for cells in (32, 64, 128):
        x = np.arange(cells) / cells
        initial = np.sin(2.0 * np.pi * x)
        exact = initial.copy()
        for _ in range(8):
            phase = 2.0 * np.pi * (x - final_time * exact)
            exact -= (exact - np.sin(phase)) / (1.0 + 2.0 * np.pi * final_time * np.cos(phase))
        solution = solve_burgers(initial, 1.0 / cells, [0.0, final_time], 0.0)
        errors.append(np.mean(np.abs(solution[-1] - exact)))

    assert errors[0] / errors[1] > 1.7
    assert errors[1] / errors[2] > 1.7


@pytest.mark.parametrize("solver", [solve_heat, solve_burgers])
def test_time_dependent_solvers_reject_invalid_inputs(solver):
    initial = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="times"):
        solver(initial, 0.1, [0.0, 0.5, 0.5], 0.1)
    with pytest.raises(ValueError, match="times"):
        solver(initial, 0.1, [0.1, 0.5], 0.1)
    with pytest.raises(ValueError, match="initial"):
        solver([1.0, np.nan, 3.0], 0.1, [0.0], 0.1)
    with pytest.raises(ValueError, match="dx"):
        solver(initial, 0.0, [0.0], 0.1)
    with pytest.raises(ValueError, match="nonnegative"):
        solver(initial, 0.1, [0.0], -0.1)
