import argparse
import os
from pathlib import Path

from bspline.core import basis
from bspline.core import reconstruction
from bspline.image.processor import ImageProcessor
from bspline.image.processor import generate_s_curve_demo
from bspline.io import bspline_file
from bspline.io import pixel_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "data" / "input.png"
DEFAULT_PIXEL_FILE = PROJECT_ROOT / "data" / "diempixel.dat"
DEFAULT_BSPLINE_FILE = PROJECT_ROOT / "data" / "bsplinecurve.dat"


def main() -> None:
    args = parse_args()

    image_path = resolve_path(args.image)
    pixel_path = resolve_path(args.pixel_file)
    bspline_path = resolve_path(args.bspline_file)
    os.makedirs(pixel_path.parent, exist_ok=True)
    os.makedirs(bspline_path.parent, exist_ok=True)

    print("=================================================")
    print("  B-Spline Road Curve Reconstruction (Python LST)")
    print("=================================================")

    if image_path and image_path.exists():
        print(f"\n[Step 1] Process image: {image_path}")
        processor = ImageProcessor()
        processor.set_threshold(args.threshold)
        processor.process_image(str(image_path))
        raw_points = processor.get_data_array()
    else:
        print("\n[Step 1] Image not found. Use demo S-curve data.")
        raw_points = generate_s_curve_demo(args.demo_points, 500.0, 300.0)

    if len(raw_points) < 8:
        print("Error: not enough data points.")
        return

    print("\n[Step 2] Write pixel file.")
    pixel_file.write_pixel_file(str(pixel_path), raw_points)

    print("\n[Step 3] Read pixel file.")
    points = pixel_file.read_pixel_file(str(pixel_path))

    if args.smooth:
        print(f"\n[Step 4] Gaussian smoothing, sigma={args.sigma}.")
        points = reconstruction.gaussian_smooth(points, args.sigma)
    else:
        print("\n[Step 4] Skip smoothing.")

    min_ctrl = args.degree + 2
    num_ctrl_pts = min(args.max_ctrl_pts, max(args.num_ctrl_pts, len(points) // 8))
    data_count = len(points) // 2
    if num_ctrl_pts > data_count:
        num_ctrl_pts = data_count
    if num_ctrl_pts < min_ctrl:
        print(f"Adjust num_ctrl_pts from {num_ctrl_pts} to {min_ctrl}")
        num_ctrl_pts = min_ctrl

    print("\n[Step 5] Reconstruct B-Spline by LST.")
    print(f"  Data points    : {data_count}")
    print(f"  Control points : {num_ctrl_pts}")
    print(f"  Degree         : {args.degree}")

    curve = reconstruction.reconstruct(points, num_ctrl_pts, args.degree, args.z)
    print("\n  Reconstruction result:")
    print(curve)

    error = compute_approximation_error(curve, points)
    print(f"  Average approximation error: {error:.4f} pixel")

    print("\n[Step 6] Write bsplinecurve.dat.")
    bspline_file.write_curves(str(bspline_path), [curve])

    print("\n[Check] Read bsplinecurve.dat back.")
    read_back = bspline_file.read_curves(str(bspline_path))
    print(f"  Curves read: {len(read_back)}")

    print("\n=================================================")
    print("  DONE")
    print(f"  -> {pixel_path}")
    print(f"  -> {bspline_path}")
    print("=================================================")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct a non-uniform B-Spline curve from a input image."
    )
    parser.add_argument("--image", default=str(DEFAULT_IMAGE_PATH), help="Input image path.")
    parser.add_argument("--pixel-file", default=str(DEFAULT_PIXEL_FILE), help="Output diempixel.dat path.")
    parser.add_argument("--bspline-file", default=str(DEFAULT_BSPLINE_FILE), help="Output bsplinecurve.dat path.")
    parser.add_argument("--num-ctrl-pts", type=int, default=20, help="Minimum control point count.")
    parser.add_argument("--max-ctrl-pts", type=int, default=60, help="Maximum control point count.")
    parser.add_argument("--degree", type=int, default=3, help="B-Spline degree.")
    parser.add_argument("--z", type=float, default=0.0, help="Z coordinate for 2D image data.")
    parser.add_argument("--threshold", type=int, default=-1, help="Binary threshold; <=0 uses Otsu.")
    parser.add_argument("--smooth", action="store_true", help="Apply Gaussian smoothing before reconstruction.")
    parser.add_argument("--sigma", type=float, default=1.0, help="Gaussian smoothing sigma.")
    parser.add_argument("--demo-points", type=int, default=80, help="Demo point count when image is missing.")
    return parser.parse_args()


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def compute_approximation_error(curve, data_points: list[float]) -> float:
    m = len(data_points) // 2
    qx = [data_points[k * 2] for k in range(m)]
    qy = [data_points[k * 2 + 1] for k in range(m)]
    uk = reconstruction.chord_length_parameterize(qx, qy, m)

    total_error = 0.0
    for k in range(m):
        point = basis.evaluate(uk[k], curve)
        dx = point[0] - qx[k]
        dy = point[1] - qy[k]
        total_error += (dx * dx + dy * dy) ** 0.5
    return total_error / m

if __name__ == "__main__":
    main()

