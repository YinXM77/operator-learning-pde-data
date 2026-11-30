import numpy as np
import pytest

from operator_pde.two_d import solve_allen_cahn, solve_darcy, solve_poisson, solve_reaction_diffusion


def test_poisson_solves_the_five_point_system_on_a_rectangular_grid():
    nx, ny = 14, 17
    x = np.linspace(0.0, 2.0, nx)
    y = np.linspace(0.0, 1.5, ny)
    xx, yy = np.meshgrid(x, y)
    source = np.sin(7.0 * xx) * np.cos(3.0 * yy) + 0.4
    dx, dy = x[1], y[1]

    solution = solve_poisson(source, dx, dy)
    interior = solution[1:-1, 1:-1]
    derivative_x = (solution[1:-1, :-2] + solution[1:-1, 2:] - 2.0 * interior) / dx**2
    derivative_y = (solution[:-2, 1:-1] + solution[2:, 1:-1] - 2.0 * interior) / dy**2
    np.testing.assert_allclose(-(derivative_x + derivative_y), source[1:-1, 1:-1], atol=1e-13)
    np.testing.assert_array_equal(solution[[0, -1], :], 0.0)
    np.testing.assert_array_equal(solution[:, [0, -1]], 0.0)


def test_poisson_converges_at_second_order_with_a_manufactured_solution():
    errors = []
    for nx, ny in ((17, 13), (33, 25)):
        x = np.linspace(0.0, 2.0, nx)
        y = np.linspace(0.0, 1.5, ny)
        xx, yy = np.meshgrid(x, y)
        kx, ky = np.pi / x[-1], 2.0 * np.pi / y[-1]
        exact = np.sin(kx * xx) * np.sin(ky * yy)
        source = (kx**2 + ky**2) * exact
        errors.append(np.max(np.abs(solve_poisson(source, x[1], y[1]) - exact)))

    assert errors[0] / errors[1] > 3.8


def test_darcy_converges_at_second_order_on_a_rectangular_grid():
    errors = []
    for nx, ny in ((17, 13), (33, 25)):
        x = np.linspace(0.0, 2.0, nx)
        y = np.linspace(0.0, 1.5, ny)
        xx, yy = np.meshgrid(x, y)
        frequency_x = np.pi / x[-1]
        frequency_y = 2.0 * np.pi / y[-1]
        exact = np.sin(frequency_x * xx) * np.sin(frequency_y * yy)
        derivative_x = frequency_x * np.cos(frequency_x * xx) * np.sin(frequency_y * yy)
        permeability = 1.0 + xx
        source = permeability * (frequency_x**2 + frequency_y**2) * exact - derivative_x

        solution = solve_darcy(permeability, source, x[1], y[1])
        np.testing.assert_array_equal(solution[[0, -1], :], 0.0)
        np.testing.assert_array_equal(solution[:, [0, -1]], 0.0)
        errors.append(np.max(np.abs(solution - exact)))

    assert errors[0] / errors[1] > 3.8


def test_darcy_uses_harmonic_flux_across_a_permeability_jump():
    permeability = np.tile([1.0, 1.0, 4.0, 4.0], (3, 1))
    source = np.full_like(permeability, 10.0)
    source[1, 1:-1] = [91.2, -163.2]

    solution = solve_darcy(permeability, source, dx=0.5, dy=0.25)

    expected = np.zeros((3, 4))
    expected[1, 1:-1] = [2.0, -1.0]
    np.testing.assert_allclose(solution, expected, atol=1e-13, rtol=0.0)


def test_reaction_diffusion_matches_a_discrete_fourier_mode():
    nx, ny = 11, 8
    dx, dy = 0.15, 0.09
    kx, ky = 2, 1
    xx, yy = np.meshgrid(np.arange(nx) / nx, np.arange(ny) / ny)
    mode = np.cos(2.0 * np.pi * (kx * xx + ky * yy))
    times = np.array([0.0, 0.03, 0.2])
    diffusivity = 0.14
    eigenvalue = 4.0 * ((np.sin(np.pi * kx / nx) / dx)**2 + (np.sin(np.pi * ky / ny) / dy)**2)

    result = solve_reaction_diffusion(0.45 + 0.2 * mode, dx, dy, times, diffusivity, 0.0)

    expected = 0.45 + 0.2 * np.exp(-times * diffusivity * eigenvalue)[:, None, None] * mode
    np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("diffusivity", [0.0, 0.13])
def test_reaction_diffusion_matches_logistic_growth_for_constant_fields(diffusivity):
    initial = np.full((4, 5), 0.2)
    times = np.array([0.0, 0.03, 0.14])

    trajectory = solve_reaction_diffusion(initial, 0.1, 0.2, times, diffusivity, 2.3)

    exact = 1.0 / (1.0 + 4.0 * np.exp(-2.3 * times))
    expected = np.broadcast_to(exact[:, None, None], trajectory.shape)
    np.testing.assert_allclose(trajectory, expected, rtol=0.0, atol=1e-14)


def test_reaction_diffusion_preserves_bounds_for_discontinuous_initial_data():
    initial = np.zeros((7, 8))
    initial[:3, :3] = 1.0
    trajectory = solve_reaction_diffusion(initial, 0.1, 0.2, [0.0, 0.07, 0.19], 0.12, 2.9)

    np.testing.assert_array_equal(trajectory[0], initial)
    assert np.all((trajectory[1:] > 0.0) & (trajectory[1:] < 1.0))


def test_reaction_diffusion_splitting_has_second_order_temporal_accuracy():
    nx, ny = 16, 12
    xx, yy = np.meshgrid(np.arange(nx) / nx, np.arange(ny) / ny)
    initial = 0.35 + 0.15 * np.cos(2 * np.pi * xx) * np.sin(4 * np.pi * yy)
    params = (initial, 1 / nx, 1 / ny, [0.0, 0.4], 0.03, 3.5)

    reference = solve_reaction_diffusion(*params, max_step=0.00078125)[-1]
    coarse = solve_reaction_diffusion(*params, max_step=0.05)[-1]
    fine = solve_reaction_diffusion(*params, max_step=0.025)[-1]

    coarse_error = np.max(np.abs(coarse - reference))
    fine_error = np.max(np.abs(fine - reference))
    assert coarse_error / fine_error > 3.7


def test_allen_cahn_matches_exact_reaction_for_signed_fields():
    initial = np.tile([-1.0, -0.4, 0.0, 0.2, 1.0], (3, 1))
    times = np.array([0.0, 0.07, 0.23])
    reaction_rate = 2.1

    trajectory = solve_allen_cahn(initial, 0.1, 0.2, times, 0.0, reaction_rate)

    factor = np.exp(-2.0 * reaction_rate * times)[:, None, None]
    expected = initial / np.sqrt(initial**2 + (1.0 - initial**2) * factor)
    np.testing.assert_allclose(trajectory, expected, rtol=0.0, atol=1e-14)


def test_allen_cahn_splitting_converges_and_preserves_bounds():
    nx, ny = 16, 11
    xx, yy = np.meshgrid(np.arange(nx) / nx, np.arange(ny) / ny)
    initial = 0.15 + 0.85 * np.cos(2 * np.pi * xx) * np.cos(4 * np.pi * yy)
    params = (initial, 1 / nx, 1 / ny, [0.0, 0.2, 0.4], 0.03, 3.5)

    reference = solve_allen_cahn(*params, max_step=0.00078125)
    coarse = solve_allen_cahn(*params, max_step=0.05)
    fine = solve_allen_cahn(*params, max_step=0.025)

    np.testing.assert_array_equal(fine[0], initial)
    assert np.all(np.abs(fine) <= 1.0)
    coarse_error = np.max(np.abs(coarse - reference))
    fine_error = np.max(np.abs(fine - reference))
    assert coarse_error / fine_error > 3.7


def test_two_dimensional_solvers_reject_invalid_inputs():
    grid = np.ones((4, 5))
    with pytest.raises(ValueError, match="strictly positive"):
        solve_darcy(np.zeros_like(grid), grid, 0.1, 0.1)
    with pytest.raises(ValueError, match="same shape"):
        solve_darcy(grid, grid.T, 0.1, 0.1)
    with pytest.raises(ValueError, match="strictly increasing"):
        solve_reaction_diffusion(grid, 0.1, 0.1, [0.0, 0.1, 0.1], 0.1, 1.0)
    with pytest.raises(ValueError, match="initial must lie"):
        solve_reaction_diffusion(grid + 0.1, 0.1, 0.1, [0.0, 0.1], 0.1, 1.0)
    with pytest.raises(ValueError, match="at least 3 points"):
        solve_poisson(grid[:2], 0.1, 0.1)
    with pytest.raises(ValueError, match=r"initial must lie in \[-1, 1\]"):
        solve_allen_cahn(-1.1 * grid, 0.1, 0.1, [0.0, 0.1], 0.1, 1.0)
