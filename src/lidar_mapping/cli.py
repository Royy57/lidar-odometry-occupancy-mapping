"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config, load_config
from .errors import ConfigError, DataError
from .outputs import write_run
from .pipeline import Status, run
from .scans import ReferenceSource, ScanSource

EXIT_CODES = {
    Status.COMPLETED: 0,
    Status.DATA_ERROR: 3,
    Status.REGISTRATION_REJECTED: 4,
    Status.LEFT_MAP: 5,
    Status.INTERRUPTED: 130,
}
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lidar-mapping",
        description="Frame-to-frame LiDAR odometry and occupancy grid mapping.",
        epilog="Exit status: 0 completed, 2 bad arguments or configuration, 3 data error, "
        "4 registration rejected, 5 sensor left the map, 130 interrupted.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, required=True, help="directory for results")
    common.add_argument("--overwrite", action="store_true", help="allow a non-empty --output")
    common.add_argument("--config", type=Path, help="YAML configuration file")
    common.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override one configuration value; repeatable",
    )

    synthetic = commands.add_parser(
        "synthetic", parents=[common], help="run on the generated test scene"
    )
    synthetic.add_argument("--scans", type=_positive, default=60, help="scans to generate")

    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--data-root", type=Path, required=True, help="extracted dataset")
    data.add_argument("--version", default="v1.0-mini", help="default: %(default)s")
    data.add_argument("--scene", default="0", help="scene name or index; default: first scene")
    data.add_argument("--max-scans", type=_positive, help="stop after this many sweeps")
    commands.add_parser("nuscenes", parents=[common, data], help="run on one nuScenes scene")
    commands.add_parser(
        "showcase",
        parents=[common, data],
        help="draw animations and a bird's-eye view of one nuScenes scene",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config, args.set)
        if args.output.exists() and not args.output.is_dir():
            raise ConfigError(f"{args.output} is not a directory")
        if args.output.is_dir() and any(args.output.iterdir()) and not args.overwrite:
            raise ConfigError(f"{args.output} is not empty; pass --overwrite to replace results")
        if args.command == "showcase":
            return _showcase(args, config)
        source, reference, description, limit = _open_source(args, config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CODES[Status.DATA_ERROR]

    result = run(source, config, limit)
    metadata = write_run(args.output, result, config, description, reference)
    _report(metadata, args.output)
    return EXIT_CODES[result.status]


def _showcase(args: argparse.Namespace, config: Config) -> int:
    from .nuscenes_source import NuScenesScanSource, open_dataset
    from .showcase import write_showcase

    dataset = open_dataset(args.data_root, args.version)
    source = NuScenesScanSource(dataset, args.scene)
    for path in write_showcase(args.output, dataset, source, config, args.max_scans):
        print(f"{path}  {path.stat().st_size / 1e6:.1f} MB")
    return 0


def _open_source(
    args: argparse.Namespace, config: Config
) -> tuple[ScanSource, ReferenceSource, dict, int | None]:
    if args.command == "synthetic":
        from .synthetic import SyntheticReference, SyntheticScanSource, SyntheticWorld

        world = SyntheticWorld(config.synthetic, args.scans)
        description = {"kind": "synthetic", "label": "Synthetic scene (not nuScenes data)"}
        return SyntheticScanSource(world), SyntheticReference(world), description, args.scans

    from .nuscenes_source import NuScenesReference, NuScenesScanSource, open_dataset

    dataset = open_dataset(args.data_root, args.version)
    source = NuScenesScanSource(dataset, args.scene)
    description = {
        "kind": "nuscenes",
        "label": f"nuScenes {args.version} {source.scene['name']}",
        "version": args.version,
        "scene": source.scene["name"],
        "data_root": str(args.data_root),
    }
    return source, NuScenesReference(dataset), description, args.max_scans


def _report(metadata: dict, output: Path) -> None:
    scans, evaluation = metadata["scans"], metadata["evaluation"]
    print(f"{metadata['source']['label']}: {metadata['status']}")
    print(f"  scans read {scans['read']}, posed {scans['posed']}, mapped {scans['mapped']}")
    if evaluation["available"]:
        print(
            f"  final position error {evaluation['final_position_error_m']:.2f} m "
            f"(horizontal {evaluation['final_horizontal_error_m']:.2f} m) "
            f"after {evaluation['reference_path_m']:.1f} m"
        )
    else:
        print(f"  not evaluated: {evaluation['reason']}")
    print(f"  results in {output}")
    if metadata["reason"]:
        print(f"stopped early: {metadata['reason']}", file=sys.stderr)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


if __name__ == "__main__":
    sys.exit(main())
