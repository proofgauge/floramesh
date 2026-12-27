"""Command-line interface for floramesh."""

from __future__ import annotations

import argparse
import json
import sys

from ._mesh_export import check_generation_settings
from .exporter import export_glb, export_obj, export_paths, export_report
from .generator import FloraParams, generate_flora
from .presets import PRESETS, list_presets
from .renderer import (
    _camera_angles,
    _image_path,
    _preview_size,
    _save_image,
    render_demo_gif,
    render_flora,
    render_proof_sheet,
)
from .studio import run_studio


def _add_flora_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--preset",
        default="sakura-cherry",
        choices=list(PRESETS.keys()),
        help="Botanical species preset slug",
    )
    parser.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed")
    parser.add_argument("--depth", type=int, default=None, help="Recursive branch depth (2-5)")
    parser.add_argument("--spread", type=float, default=None, help="Crown spread multiplier (0.5-1.8)")
    parser.add_argument("--foliage", type=float, default=None, help="Foliage density multiplier (0.35-2.0)")
    parser.add_argument("--wind", type=float, default=None, help="Wind lean strength (-0.7 to 0.7)")
    parser.add_argument("--no-plinth", action="store_true", help="Omit the circular ground plinth")


def _params_from_args(args: argparse.Namespace) -> FloraParams:
    return FloraParams(
        preset=args.preset,
        seed=args.seed,
        branch_depth=args.depth,
        crown_spread=args.spread,
        foliage_density=args.foliage,
        wind_lean=args.wind,
        include_plinth=not args.no_plinth,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="floramesh",
        description="Commercial-use procedural 3D tree & botanical mesh generator (.glb / .obj).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all built-in botanical species presets")

    p_exp = sub.add_parser("export", help="Export a 3D tree mesh as binary glTF 2.0 (.glb) or Wavefront (.obj)")
    _add_flora_args(p_exp)
    p_exp.add_argument("--format", choices=["glb", "obj"], help="Defaults to the output filename extension")
    p_exp.add_argument("--overwrite", action="store_true", help="Replace existing regular output files, including the MTL")
    p_exp.add_argument("--json", action="store_true", help="Print generation parameters, bounds in metres and file digests")
    p_exp.add_argument("-o", "--output", required=True, help="Output file path (.glb or .obj)")

    p_ren = sub.add_parser("render", help="Render a 3D studio-turntable PNG preview on CPU")
    _add_flora_args(p_ren)
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG file path")
    p_ren.add_argument("--width", type=int, default=800, help="Image width in pixels")
    p_ren.add_argument("--height", type=int, default=600, help="Image height in pixels")
    p_ren.add_argument("--azimuth", type=float, default=None, help="Camera azimuth angle in degrees")
    p_ren.add_argument("--elevation", type=float, default=None, help="Camera elevation in degrees (-90 to 90)")
    p_ren.add_argument(
        "--supersample", type=int, choices=(1, 2), default=2,
        help="Use 1 to match the default Studio preview or 2 for smoother edges (default)",
    )
    p_ren.add_argument(
        "--transparent", action="store_true",
        help="Save an RGBA PNG without the backdrop, ground shadow or labels",
    )
    p_ren.add_argument("--no-hud", action="store_true", help="Hide HUD overlay")

    p_sheet = sub.add_parser("sheet", help="Render a 3x2 comparison proof sheet across all 6 species")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png", help="Output PNG path")

    p_demo = sub.add_parser("demo", help="Render a 3D studio-turntable demo GIF")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif", help="Output GIF path")
    p_demo.add_argument("--width", type=int, default=480, help="GIF width")
    p_demo.add_argument("--height", type=int, default=270, help="GIF height")
    p_demo.add_argument("--fps", type=int, default=10, help="Frames per second")

    for preview in (p_ren, p_sheet, p_demo):
        preview.add_argument("--overwrite", action="store_true", help="Replace an existing regular image file")

    p_studio = sub.add_parser("studio", help="Launch the local dark-mode interactive web studio")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_studio.add_argument("--port", type=int, default=8765, help="Bind port")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError, OverflowError) as exc:
        print(f"floramesh: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:

    if args.command == "list":
        print(f"{'PRESET':<16} {'SPECIES':<24} {'SCIENTIFIC NAME':<22} DESCRIPTION")
        print("-" * 96)
        for p in list_presets():
            print(f"{p.name:<16} {p.display_name:<24} {p.scientific_name:<22} {p.description}")
        return 0

    if args.command == "export":
        paths = export_paths(args.output, args.format, overwrite=args.overwrite)
        params = _params_from_args(args)
        check_generation_settings(params)
        flora = generate_flora(params)
        if len(paths) == 1:
            export_glb(flora, paths[0], overwrite=args.overwrite)
        else:
            export_obj(flora, paths[0], overwrite=args.overwrite)
        if args.json:
            print(json.dumps(export_report(flora, paths), indent=2, allow_nan=False))
        else:
            print(
                f"Exported {' + '.join(map(str, paths))} | "
                f"{flora.stats.vertex_count:,} verts, {flora.stats.triangle_count:,} tris, "
                f"{flora.stats.branch_count} branches | Y up, metres"
            )
        return 0

    if args.command == "render":
        out = _image_path(args.output, ".png", args.overwrite)
        _preview_size(args.width, args.height)
        _camera_angles(PRESETS[args.preset], args.azimuth, args.elevation)
        params = _params_from_args(args)
        check_generation_settings(params)
        flora = generate_flora(params)
        img = render_flora(
            flora,
            width=args.width,
            height=args.height,
            azimuth=args.azimuth,
            elevation=args.elevation,
            hud=not args.no_hud,
            supersample=args.supersample,
            transparent=args.transparent,
        )
        _save_image(img, out, args.overwrite)
        print(f"Rendered {out} ({img.width}x{img.height})")
        return 0

    if args.command == "sheet":
        img = render_proof_sheet(args.output, overwrite=args.overwrite)
        print(f"Rendered proof sheet {args.output} ({img.width}x{img.height})")
        return 0

    if args.command == "demo":
        out = render_demo_gif(
            args.output, width=args.width, height=args.height, fps=args.fps, overwrite=args.overwrite,
        )
        print(f"Rendered demo GIF {out} ({out.stat().st_size:,} bytes)")
        return 0

    if args.command == "studio":
        run_studio(host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
