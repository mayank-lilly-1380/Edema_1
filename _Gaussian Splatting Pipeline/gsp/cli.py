"""Command line entrypoint for the Gaussian splatting pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import run_paths
from .io_utils import write_json
from .stages.s01_frames import ingest
from .stages.s02_prepare import prepare_nerfstudio_data
from .stages.s03_train import export_gaussian_splat, train_splatfacto


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Image/video to 3D Gaussian Splatting pipeline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run ingest, COLMAP/Nerfstudio prepare, train, and export.")
    add_common(run_p)
    run_p.add_argument("--fps", type=float, default=2.0, help="Frame extraction FPS for video input.")
    run_p.add_argument("--frame-backend", default="auto", choices=["auto", "ffmpeg", "opencv"])
    run_p.add_argument("--matching-method", default="sequential", choices=["sequential", "exhaustive", "vocab_tree"])
    run_p.add_argument("--camera-type", default="perspective")
    run_p.add_argument("--iterations", type=int, default=30000)
    run_p.add_argument("--overwrite-frames", action="store_true")
    run_p.add_argument("--viewer", action="store_true", help="Keep Nerfstudio viewer enabled during training.")

    ingest_p = sub.add_parser("ingest", help="Only copy images or extract video frames.")
    add_common(ingest_p)
    ingest_p.add_argument("--fps", type=float, default=2.0)
    ingest_p.add_argument("--frame-backend", default="auto", choices=["auto", "ffmpeg", "opencv"])
    ingest_p.add_argument("--overwrite-frames", action="store_true")

    prep_p = sub.add_parser("prepare", help="Only prepare Nerfstudio data from existing frames.")
    add_run_name(prep_p)
    prep_p.add_argument("--matching-method", default="sequential", choices=["sequential", "exhaustive", "vocab_tree"])
    prep_p.add_argument("--camera-type", default="perspective")

    train_p = sub.add_parser("train", help="Only train and export from prepared Nerfstudio data.")
    add_run_name(train_p)
    train_p.add_argument("--iterations", type=int, default=30000)
    train_p.add_argument("--viewer", action="store_true")

    export_p = sub.add_parser("export", help="Only export the newest trained Gaussian splat.")
    add_run_name(export_p)
    export_p.add_argument("--config", type=Path, default=None, help="Optional explicit Nerfstudio config.yml.")
    return parser


def add_run_name(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--root", type=Path, default=None, help="Project root override.")


def add_common(parser: argparse.ArgumentParser) -> None:
    add_run_name(parser)
    parser.add_argument("--input", type=Path, required=True, help="Image directory or video file.")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    paths = run_paths(args.run_name, args.root)

    if args.cmd in {"run", "ingest"}:
        frames = ingest(
            Path(args.input),
            paths.frames,
            fps=args.fps,
            overwrite=args.overwrite_frames,
            backend=args.frame_backend,
        )
        print(f"Ingested {len(frames)} frames into {paths.frames}")

    if args.cmd in {"run", "prepare"}:
        prepare_nerfstudio_data(
            paths.frames,
            paths.nerfstudio_data,
            camera_type=args.camera_type,
            matching_method=args.matching_method,
        )
        print(f"Prepared Nerfstudio dataset at {paths.nerfstudio_data}")

    config = None
    if args.cmd in {"run", "train"}:
        config = train_splatfacto(
            paths.nerfstudio_data,
            paths.train,
            experiment_name=args.run_name,
            max_num_iterations=args.iterations,
            viewer=args.viewer,
        )
        print(f"Training config: {config}")

    if args.cmd in {"run", "train", "export"}:
        if args.cmd == "export":
            config = args.config
            if config is None:
                from .stages.s03_train import newest_config

                config = newest_config(paths.train)
        splat = export_gaussian_splat(config, paths.exports)
        write_json(paths.manifest, {"run_name": args.run_name, "splat_ply": str(splat), "config": str(config)})
        print(f"Exported Gaussian splat: {splat}")


if __name__ == "__main__":
    main()
