import json

import h5py
import numpy as np
import pytest

import operator_pde.dataset as dataset_module
from operator_pde.dataset import DatasetConfig, generate_dataset


@pytest.mark.parametrize(
    ("equation", "spatial_axes", "channels", "temporal"),
    [
        ("poisson1d", ("x",), ("source",), False),
        ("heat1d", ("x",), ("initial", "diffusivity"), True),
        ("burgers1d", ("x",), ("initial", "viscosity"), True),
        ("advection1d", ("x",), ("initial", "velocity"), True),
        ("wave1d", ("x",), ("displacement", "velocity", "wave_speed"), True),
        ("poisson2d", ("y", "x"), ("source",), False),
        ("darcy2d", ("y", "x"), ("permeability", "source"), False),
        (
            "reaction_diffusion2d",
            ("y", "x"),
            ("initial", "diffusivity", "reaction_rate"),
            True,
        ),
        ("allen_cahn2d", ("y", "x"), ("initial", "diffusivity", "reaction_rate"), True),
    ],
)
def test_dataset_schema_and_operator_inputs(tmp_path, equation, spatial_axes, channels, temporal):
    config = DatasetConfig(
        equation=equation, samples=10, nx=16, ny=12, t_final=0.08, snapshots=4, seed=7
    )
    output = tmp_path / f"{equation}.h5"
    assert generate_dataset(config, output) == output

    with h5py.File(output, "r") as dataset:
        inputs = dataset["inputs"][:]
        targets = dataset["targets"][:]
        spatial_shape = (config.ny, config.nx) if "y" in spatial_axes else (config.nx,)
        assert inputs.shape == (config.samples, len(channels), *spatial_shape)
        target_prefix = (config.samples, config.snapshots, 1) if temporal else (config.samples, 1)
        assert targets.shape == (*target_prefix, *spatial_shape)
        assert inputs.dtype == targets.dtype == np.dtype(config.dtype)
        assert np.all(np.isfinite(inputs)) and np.all(np.isfinite(targets))
        assert not np.array_equal(inputs[0], inputs[1])
        assert not np.array_equal(targets[0], targets[1])

        assert dataset.attrs["schema_version"] == 1
        assert dataset.attrs["equation"] == equation
        assert dataset.attrs["boundary"] == ("periodic" if temporal else "zero_dirichlet")
        placement = "cell_centers" if equation in {"burgers1d", "advection1d"} else "nodes"
        assert dataset.attrs["grid_placement"] == placement
        assert tuple(json.loads(dataset.attrs["input_channels_json"])) == channels
        assert tuple(json.loads(dataset.attrs["input_axes_json"])[-len(spatial_axes) :]) == spatial_axes
        assert tuple(json.loads(dataset.attrs["target_axes_json"])[-len(spatial_axes) :]) == spatial_axes
        metadata = json.loads(dataset.attrs["config_json"])
        assert metadata["seed"] == config.seed and metadata["samples"] == config.samples

        for axis, size in zip(spatial_axes, spatial_shape):
            expected_grid = np.linspace(0.0, 1.0, size, endpoint=not temporal)
            np.testing.assert_allclose(dataset[f"grid/{axis}"][:], expected_grid)

        if temporal:
            np.testing.assert_allclose(dataset["grid/t"][:], np.linspace(0, config.t_final, config.snapshots))
            np.testing.assert_array_equal(targets[:, 0, 0], inputs[:, 0])
            assert not np.array_equal(targets[:, -1, 0], inputs[:, 0])
            first_scalar_input = 2 if equation == "wave1d" else 1
            scalar_inputs = inputs[:, first_scalar_input:]
            flat_parameters = scalar_inputs.reshape(config.samples, scalar_inputs.shape[1], -1)
            np.testing.assert_array_equal(
                flat_parameters, np.broadcast_to(flat_parameters[..., :1], flat_parameters.shape)
            )
            if equation == "advection1d":
                assert np.all(flat_parameters != 0)
                assert np.any(flat_parameters > 0) and np.any(flat_parameters < 0)
            else:
                assert np.all(flat_parameters > 0)
        else:
            assert "t" not in dataset["grid"]
            np.testing.assert_array_equal(targets[..., 0], 0)
            np.testing.assert_array_equal(targets[..., -1], 0)
            if "y" in spatial_axes:
                np.testing.assert_array_equal(targets[..., 0, :], 0)
                np.testing.assert_array_equal(targets[..., -1, :], 0)

        if equation == "darcy2d":
            assert np.all(inputs[:, 0] > 0)
        elif equation == "reaction_diffusion2d":
            assert np.all((0 <= targets) & (targets <= 1))
        elif equation == "allen_cahn2d":
            assert np.all((-1 <= targets) & (targets <= 1))
        elif equation in {"burgers1d", "advection1d"}:
            means = targets[:, :, 0].mean(axis=-1, dtype=np.float64)
            np.testing.assert_allclose(means, np.broadcast_to(means[:, :1], means.shape), atol=2e-7)
        elif equation == "wave1d":
            velocity = inputs[:, 1]
            assert np.all(velocity.std(axis=-1) > 0)
            times = dataset["grid/t"][:]
            initial_mean = inputs[:, 0].mean(axis=-1, dtype=np.float64)
            velocity_mean = velocity.mean(axis=-1, dtype=np.float64)
            expected_means = initial_mean[:, None] + velocity_mean[:, None] * times
            np.testing.assert_allclose(
                targets[:, :, 0].mean(axis=-1, dtype=np.float64), expected_means, atol=2e-7
            )
        elif equation == "poisson2d":
            dx = dataset["grid/x"][1] - dataset["grid/x"][0]
            dy = dataset["grid/y"][1] - dataset["grid/y"][0]
            solution = targets[:, 0].astype(np.float64)
            center = solution[:, 1:-1, 1:-1]
            dxx = (solution[:, 1:-1, :-2] - 2 * center + solution[:, 1:-1, 2:]) / dx**2
            dyy = (solution[:, :-2, 1:-1] - 2 * center + solution[:, 2:, 1:-1]) / dy**2
            np.testing.assert_allclose(-(dxx + dyy), inputs[:, 0, 1:-1, 1:-1], atol=5e-6)


def test_seed_reproduces_data_and_disjoint_splits(tmp_path):
    config = DatasetConfig(equation="poisson1d", samples=10, nx=16, seed=42, dtype="float64")
    first = generate_dataset(config, tmp_path / "first.h5")
    second = generate_dataset(config, tmp_path / "second.h5")
    with h5py.File(first, "r") as left, h5py.File(second, "r") as right:
        split_paths = ("splits/train", "splits/val", "splits/test")
        for key in ("inputs", "targets", "grid/x", *split_paths):
            np.testing.assert_array_equal(left[key][:], right[key][:])

        splits = [left[key][:] for key in split_paths]
        assert all(split.ndim == 1 and len(split) > 0 and split.dtype.kind in "iu" for split in splits)
        np.testing.assert_array_equal(np.sort(np.concatenate(splits)), np.arange(config.samples))

        dx = left["grid/x"][1] - left["grid/x"][0]
        source = left["inputs"][:, 0]
        solution = left["targets"][:, 0]
        discrete_laplacian = (solution[:, :-2] - 2 * solution[:, 1:-1] + solution[:, 2:]) / dx**2
        np.testing.assert_allclose(-discrete_laplacian, source[:, 1:-1], atol=1e-11)


def test_generation_preserves_existing_output(tmp_path):
    path = tmp_path / "existing.h5"
    path.write_bytes(b"existing contents")
    config = DatasetConfig(equation="poisson1d", samples=10, nx=16)
    with pytest.raises(FileExistsError):
        generate_dataset(config, path)
    assert path.read_bytes() == b"existing contents"


def test_generation_does_not_replace_concurrent_output(tmp_path, monkeypatch):
    path = tmp_path / "concurrent.h5"
    config = DatasetConfig(equation="poisson1d", samples=3, nx=8)
    write_dataset = dataset_module._write_dataset

    def write_with_competing_output(*args):
        write_dataset(*args)
        path.write_bytes(b"concurrent contents")

    monkeypatch.setattr(dataset_module, "_write_dataset", write_with_competing_output)
    with pytest.raises(FileExistsError):
        generate_dataset(config, path)
    assert path.read_bytes() == b"concurrent contents"
    assert list(tmp_path.iterdir()) == [path]


def test_solver_failure_discards_unfinished_dataset(tmp_path, monkeypatch):
    path = tmp_path / "unfinished.h5"
    config = DatasetConfig(equation="poisson1d", samples=3, nx=8)

    def fail_solver(*args):
        raise FloatingPointError("solver failure")

    monkeypatch.setattr(dataset_module, "solve_poisson_1d", fail_solver)
    with pytest.raises(FloatingPointError, match="solver failure"):
        generate_dataset(config, path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "overrides",
    [{"equation": "unknown"}, {"samples": 0}, {"nx": 2}, {"snapshots": 1}, {"dtype": "int64"}],
)
def test_invalid_config_leaves_no_output(tmp_path, overrides):
    path = tmp_path / "invalid.h5"
    arguments = {"equation": "heat1d", "samples": 10, "nx": 16, "snapshots": 4}
    arguments.update(overrides)

    with pytest.raises(ValueError):
        generate_dataset(DatasetConfig(**arguments), path)

    assert list(tmp_path.iterdir()) == []
