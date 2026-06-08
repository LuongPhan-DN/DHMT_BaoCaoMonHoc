def write_pixel_file(file_path: str, points: list[float]) -> None:
    """Write [x0,y0, x1,y1, ...] pixel points to diempixel.dat."""
    count = len(points) // 2
    with open(file_path, "w", encoding="utf-8") as file:
        file.write("// Tap diem pixel trich xuat tu anh duong giao thong\n")
        file.write(f"// So diem: {count}\n")
        for i in range(count):
            file.write(f"{points[i * 2]:.6f} {points[i * 2 + 1]:.6f}\n")
    print(f"Wrote {count} pixel points -> {file_path}")


def read_pixel_file(file_path: str) -> list[float]:
    """Read diempixel.dat into [x0,y0, x1,y1, ...]."""
    points: list[float] = []
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                points.append(float(parts[0]))
                points.append(float(parts[1]))
    print(f"Read {len(points) // 2} pixel points <- {file_path}")
    return points

