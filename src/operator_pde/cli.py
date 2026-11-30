"""Command-line interface for generating and inspecting datasets."""

import argparse
import json
from pathlib import Path

import h5py

from .dataset import EQUATIONS, DatasetConfig, generate_dataset


def _inspect(path: Path) -> None:
    with h5py.File(path, "r") as dataset:
        inputs = dataset["inputs"]
        targets = dataset["targets"]
        summary = {
            "equation": dataset.attrs["equation"],
            "schema_version": int(dataset.attrs["schema_version"]),
            "config": json.loads(dataset.attrs["config_json"]),
            "input_channels": json.loads(dataset.attrs["input_channels_json"]),
            "inputs": {"shape": inputs.shape, "dtype": str(inputs.dtype)},
            "targets": {"shape": targets.shape, "dtype": str(targets.dtype)},
            "grid": {name: len(axis) for name, axis in dataset["grid"].items()},
            "splits": {name: len(indices) for name, indices in dataset["splits"].items()},
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List the available equations and their input channels.")
    generate = commands.add_parser("generate", help="Generate a new HDF5 dataset.")
    generate.add_argument("equation", choices=EQUATIONS)
    generate.add_argument("--output", required=True, type=Path)
    generate.add_argument("--samples", type=int, default=32)
    generate.add_argument("--nx", type=int, default=64, help="Grid points along x.")
    generate.add_argument("--ny", type=int, default=64, help="Grid points along y for 2D tasks.")
    generate.add_argument("--t-final", type=float, default=0.5, help="Final time for temporal tasks.")
    generate.add_argument("--snapshots", type=int, default=11, help="Saved times including t=0.")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    generate.add_argument("--train-fraction", type=float, default=0.8)
    generate.add_argument("--val-fraction", type=float, default=0.1)
    inspect = commands.add_parser("inspect", help="Read dataset metadata without loading samples.")
    inspect.add_argument("path", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "list":
            for name, equation in EQUATIONS.items():
                print(f"{name:22} {equation.dimensions}D  {', '.join(equation.channels)}")
        elif args.command == "inspect":
            _inspect(args.path)
        else:
            options = vars(args).copy()
            del options["command"]
            output = options.pop("output")
            print(generate_dataset(DatasetConfig(**options), output))
    except (OSError, ValueError, FloatingPointError, KeyError) as error:
        parser.exit(1, f"pde-data: {error}\n")
    return 0
