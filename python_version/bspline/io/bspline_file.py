from bspline.core.curve import BSplineCurve


def write_curves(file_path: str, curves: list[BSplineCurve]) -> None:
    """Write B-Spline curves in DUTMod/DISCO-compatible .dat format."""
    with open(file_path, "w", encoding="utf-8") as file:
        for curve in curves:
            _write_single_curve(file, curve)
    print(f"Wrote {len(curves)} curve(s) -> {file_path}")


def write_curve(file_path: str, curve: BSplineCurve) -> None:
    write_curves(file_path, [curve])


def _write_single_curve(file, curve: BSplineCurve) -> None:
    file.write("==========================\n")
    file.write("[BSPLINECURVE]\n\n")
    file.write(f"{curve.unum}, {curve.udegree}, {curve.uknot_type} // UNum, UDegree, UKnotType\n\n")

    file.write("// Control Points\n")
    for i in range(curve.unum):
        flag = curve.point_flags[i] if i < len(curve.point_flags) else 0
        file.write(
            f"{curve.get_x(i):.8f} {curve.get_y(i):.8f} "
            f"{curve.get_z(i):.8f} {curve.get_w(i):.8f} {flag}\n"
        )
    file.write("\n")

    file.write("// UKnot\n")
    for knot in curve.uknot:
        file.write(f"{knot:.8f}\n")
    file.write("\n")


def read_curves(file_path: str) -> list[BSplineCurve]:
    """Read all [BSPLINECURVE] blocks from a DUTMod/DISCO-compatible .dat file."""
    curves: list[BSplineCurve] = []
    with open(file_path, "r", encoding="utf-8") as file:
        lines = list(file)

    i = 0
    while i < len(lines):
        if lines[i].strip() == "[BSPLINECURVE]":
            curve, i = _parse_curve(lines, i + 1)
            if curve is not None:
                curves.append(curve)
        else:
            i += 1

    print(f"Read {len(curves)} curve(s) <- {file_path}")
    return curves


def _parse_curve(lines: list[str], start: int) -> tuple[BSplineCurve | None, int]:
    curve = BSplineCurve()
    points: list[list[float]] = []
    flags: list[int] = []
    knots: list[float] = []

    reading_points = False
    reading_knots = False
    i = start

    while i < len(lines):
        line = lines[i].strip()
        i += 1

        if line == "==========================":
            break
        if not line:
            continue
        if line.startswith("//"):
            if "Control Points" in line:
                reading_points = True
                reading_knots = False
            elif "UKnot" in line:
                reading_points = False
                reading_knots = True
            continue

        if not reading_points and not reading_knots and "," in line:
            cleaned = line.split("//", 1)[0].strip()
            parts = [p for p in cleaned.replace(",", " ").split() if p]
            if len(parts) >= 3:
                curve.unum = int(parts[0])
                curve.udegree = int(parts[1])
                curve.uknot_type = int(parts[2])
                curve.p4 = [0.0] * (curve.unum * 4)
                curve.point_flags = [0] * curve.unum
            continue

        if reading_points:
            parts = line.split()
            if len(parts) >= 4:
                points.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
                flags.append(int(parts[4]) if len(parts) >= 5 else 0)
            continue

        if reading_knots:
            try:
                knots.append(float(line))
            except ValueError:
                pass

    for idx, point in enumerate(points[: curve.unum]):
        curve.set_point(idx, point[0], point[1], point[2], point[3])
        if idx < len(flags):
            curve.point_flags[idx] = flags[idx]

    curve.uknot = knots
    return (curve if curve.unum > 0 else None), i

