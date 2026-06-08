import math
import struct
import zlib
from collections import deque


class ImageProcessor:
    """Extract ordered road pixels from a clear map/road image."""

    def __init__(self, threshold: int = 128) -> None:
        self.threshold = threshold
        self.pixel_points: list[list[float]] = []

    def set_threshold(self, threshold: int) -> None:
        self.threshold = threshold

    def process_image(self, image_path: str) -> None:
        gray, width, height = read_grayscale_image(image_path)
        print(f"Read image: {image_path}")
        print(f"Image size: {width} x {height}")

        binary = self._binarize(gray, width, height, self.threshold)
        skeleton = self._zhang_suen_thinning(binary, width, height)
        self.pixel_points = self._extract_ordered_points(skeleton, width, height)

        print(f"Extracted pixel points: {len(self.pixel_points)}")

    def set_manual_points(self, points: list[float]) -> None:
        self.pixel_points = []
        for i in range(len(points) // 2):
            self.pixel_points.append([points[i * 2], points[i * 2 + 1]])
        print(f"Loaded manual points: {len(self.pixel_points)}")

    def get_data_array(self) -> list[float]:
        data: list[float] = []
        for point in self.pixel_points:
            data.extend(point)
        return data

    def get_pixel_points(self) -> list[list[float]]:
        return self.pixel_points

    def _binarize(self, gray: list[list[int]], width: int, height: int, threshold: int) -> list[list[bool]]:
        if threshold <= 0:
            threshold = compute_otsu_threshold(gray, width, height)
            print(f"  - Otsu threshold: {threshold}")

        binary = [[False] * width for _ in range(height)]
        dark_count = 0
        total_count = width * height

        for y in range(height):
            row = gray[y]
            out_row = binary[y]
            for x in range(width):
                is_road = row[x] < threshold
                if is_road:
                    dark_count += 1
                out_row[x] = is_road

        if dark_count > total_count // 2:
            print("  - Dark background detected; inverting binary image.")
            for y in range(height):
                for x in range(width):
                    binary[y][x] = not binary[y][x]

        return binary

    def _zhang_suen_thinning(self, source: list[list[bool]], width: int, height: int) -> list[list[bool]]:
        image = [row[:] for row in source]
        changed = True

        while changed:
            changed = False

            to_remove: list[tuple[int, int]] = []
            for y in range(1, height - 1):
                for x in range(1, width - 1):
                    if not image[y][x]:
                        continue
                    nb = get_neighbors(image, x, y)
                    b_count = sum(nb)
                    if b_count < 2 or b_count > 6:
                        continue
                    if count_transitions(nb) != 1:
                        continue
                    if nb[0] * nb[2] * nb[4] != 0:
                        continue
                    if nb[2] * nb[4] * nb[6] != 0:
                        continue
                    to_remove.append((x, y))

            if to_remove:
                changed = True
                for x, y in to_remove:
                    image[y][x] = False

            to_remove = []
            for y in range(1, height - 1):
                for x in range(1, width - 1):
                    if not image[y][x]:
                        continue
                    nb = get_neighbors(image, x, y)
                    b_count = sum(nb)
                    if b_count < 2 or b_count > 6:
                        continue
                    if count_transitions(nb) != 1:
                        continue
                    if nb[0] * nb[2] * nb[6] != 0:
                        continue
                    if nb[0] * nb[4] * nb[6] != 0:
                        continue
                    to_remove.append((x, y))

            if to_remove:
                changed = True
                for x, y in to_remove:
                    image[y][x] = False

        return image

    def _extract_ordered_points(self, skeleton: list[list[bool]], width: int, height: int) -> list[list[float]]:
        points: list[list[float]] = []
        largest = keep_largest_component(skeleton, width, height)
        if largest is None:
            return points

        endpoints = find_endpoints(largest, width, height)
        if len(endpoints) >= 2:
            path = build_longest_endpoint_path(largest, width, height, endpoints)
        elif is_simple_loop(largest, width, height):
            path = build_loop_path_by_angle(largest, width, height)
        else:
            path = build_diameter_path(largest, width, height)

        for x, y in path:
            points.append([float(x), float(height - 1 - y)])
        return points


def read_grayscale_image(image_path: str) -> tuple[list[list[int]], int, int]:
    """Read PNG with stdlib; use Pillow if present for other formats."""
    try:
        from PIL import Image

        with Image.open(image_path) as image:
            gray_image = image.convert("L")
            width, height = gray_image.size
            pixels = list(gray_image.getdata())
        rows = [pixels[y * width : (y + 1) * width] for y in range(height)]
        return rows, width, height
    except ModuleNotFoundError:
        if not image_path.lower().endswith(".png"):
            raise RuntimeError("Only PNG is supported without Pillow. Install Pillow for JPG/JPEG.")
        return read_png_grayscale(image_path)


def read_png_grayscale(file_path: str) -> tuple[list[list[int]], int, int]:
    """Read an 8-bit, non-interlaced PNG into grayscale rows."""
    with open(file_path, "rb") as file:
        data = file.read()

    signature = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(signature):
        raise ValueError("Input is not a PNG file.")

    offset = len(signature)
    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    interlace_method = 0
    palette: list[tuple[int, int, int]] = []
    idat_parts: list[bytes] = []

    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk_data = data[offset + 8 : offset + 8 + length]
        offset += 12 + length

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace_method = struct.unpack(">IIBBBBB", chunk_data)
        elif chunk_type == b"PLTE":
            palette = [
                (chunk_data[i], chunk_data[i + 1], chunk_data[i + 2])
                for i in range(0, len(chunk_data), 3)
            ]
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if bit_depth != 8:
        raise ValueError("The stdlib PNG reader supports only 8-bit PNG files.")
    if interlace_method != 0:
        raise ValueError("The stdlib PNG reader supports only non-interlaced PNG files.")

    channels_by_type = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_by_type:
        raise ValueError(f"Unsupported PNG color type: {color_type}")

    channels = channels_by_type[color_type]
    bytes_per_pixel = channels
    row_bytes = width * channels
    raw = zlib.decompress(b"".join(idat_parts))
    rows: list[list[int]] = []
    previous = [0] * row_bytes
    pos = 0

    for _ in range(height):
        filter_type = raw[pos]
        pos += 1
        row = list(raw[pos : pos + row_bytes])
        pos += row_bytes
        row = unfilter_png_row(filter_type, row, previous, bytes_per_pixel)
        previous = row

        gray_row: list[int] = []
        if color_type == 0:
            gray_row = row
        elif color_type == 2:
            for x in range(width):
                r = row[x * 3]
                g = row[x * 3 + 1]
                b = row[x * 3 + 2]
                gray_row.append(to_luminance(r, g, b))
        elif color_type == 3:
            if not palette:
                raise ValueError("Palette PNG has no PLTE chunk.")
            for idx in row:
                r, g, b = palette[idx]
                gray_row.append(to_luminance(r, g, b))
        elif color_type == 4:
            for x in range(width):
                gray_row.append(row[x * 2])
        elif color_type == 6:
            for x in range(width):
                r = row[x * 4]
                g = row[x * 4 + 1]
                b = row[x * 4 + 2]
                gray_row.append(to_luminance(r, g, b))
        rows.append(gray_row)

    return rows, width, height


def unfilter_png_row(filter_type: int, row: list[int], previous: list[int], bpp: int) -> list[int]:
    result = row[:]
    for i, value in enumerate(row):
        left = result[i - bpp] if i >= bpp else 0
        up = previous[i] if previous else 0
        up_left = previous[i - bpp] if previous and i >= bpp else 0

        if filter_type == 0:
            result[i] = value
        elif filter_type == 1:
            result[i] = (value + left) & 0xFF
        elif filter_type == 2:
            result[i] = (value + up) & 0xFF
        elif filter_type == 3:
            result[i] = (value + ((left + up) // 2)) & 0xFF
        elif filter_type == 4:
            result[i] = (value + paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type: {filter_type}")
    return result


def paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def to_luminance(r: int, g: int, b: int) -> int:
    return int(0.299 * r + 0.587 * g + 0.114 * b)


def compute_otsu_threshold(gray: list[list[int]], width: int, height: int) -> int:
    hist = [0] * 256
    for y in range(height):
        for x in range(width):
            hist[gray[y][x]] += 1

    total = width * height
    total_sum = sum(t * hist[t] for t in range(256))
    sum_b = 0.0
    w_b = 0
    max_var = 0.0
    best_threshold = 128

    for threshold in range(256):
        w_b += hist[threshold]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break

        sum_b += threshold * hist[threshold]
        m_b = sum_b / w_b
        m_f = (total_sum - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) * (m_b - m_f)
        if between > max_var:
            max_var = between
            best_threshold = threshold

    return best_threshold


def get_neighbors(image: list[list[bool]], x: int, y: int) -> list[int]:
    return [
        1 if image[y - 1][x] else 0,
        1 if image[y - 1][x + 1] else 0,
        1 if image[y][x + 1] else 0,
        1 if image[y + 1][x + 1] else 0,
        1 if image[y + 1][x] else 0,
        1 if image[y + 1][x - 1] else 0,
        1 if image[y][x - 1] else 0,
        1 if image[y - 1][x - 1] else 0,
    ]


def count_transitions(neighbors: list[int]) -> int:
    count = 0
    for i in range(8):
        if neighbors[i] == 0 and neighbors[(i + 1) % 8] == 1:
            count += 1
    return count


def keep_largest_component(skeleton: list[list[bool]], width: int, height: int) -> list[list[bool]] | None:
    visited = [[False] * width for _ in range(height)]
    best_component: list[tuple[int, int]] = []

    for y in range(height):
        for x in range(width):
            if not skeleton[y][x] or visited[y][x]:
                continue
            component = flood_fill(skeleton, width, height, x, y, visited)
            if len(component) > len(best_component):
                best_component = component

    if not best_component:
        return None

    result = [[False] * width for _ in range(height)]
    for x, y in best_component:
        result[y][x] = True
    return result


def flood_fill(
    skeleton: list[list[bool]],
    width: int,
    height: int,
    start_x: int,
    start_y: int,
    visited: list[list[bool]],
) -> list[tuple[int, int]]:
    queue = deque([(start_x, start_y)])
    visited[start_y][start_x] = True
    output: list[tuple[int, int]] = []

    while queue:
        x, y = queue.popleft()
        output.append((x, y))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = x + dx
                ny = y + dy
                if nx < 0 or nx >= width or ny < 0 or ny >= height:
                    continue
                if not skeleton[ny][nx] or visited[ny][nx]:
                    continue
                visited[ny][nx] = True
                queue.append((nx, ny))

    return output


def find_endpoints(skeleton: list[list[bool]], width: int, height: int) -> list[tuple[int, int]]:
    endpoints: list[tuple[int, int]] = []
    for y in range(height):
        for x in range(width):
            if skeleton[y][x] and neighbor_count(skeleton, x, y, width, height) == 1:
                endpoints.append((x, y))
    return endpoints


def build_longest_endpoint_path(
    skeleton: list[list[bool]],
    width: int,
    height: int,
    endpoints: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    best_dist = -1
    best_end = (-1, -1)
    best_prev: dict[tuple[int, int], tuple[int, int]] = {}

    for start in endpoints:
        dist, prev = bfs_on_skeleton(skeleton, width, height, start)
        for end in endpoints:
            if end in dist and dist[end] > best_dist:
                best_dist = dist[end]
                best_end = end
                best_prev = prev

    if best_dist < 0:
        return []

    path = []
    current = best_end
    while True:
        path.insert(0, current)
        if current not in best_prev:
            break
        current = best_prev[current]
    return path


def build_diameter_path(
    skeleton: list[list[bool]],
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    """Approximate the longest path in a connected skeleton component.

    This fallback is better than angle-sorting for road networks with many
    intersections and no clear degree-1 endpoints.
    """
    start = find_first_skeleton_point(skeleton, width, height)
    if start is None:
        return []

    dist, _ = bfs_on_skeleton(skeleton, width, height, start)
    if not dist:
        return []

    farthest = max(dist, key=dist.get)
    dist2, prev = bfs_on_skeleton(skeleton, width, height, farthest)
    if not dist2:
        return []

    other = max(dist2, key=dist2.get)
    path = []
    current = other
    while True:
        path.insert(0, current)
        if current == farthest:
            break
        if current not in prev:
            return []
        current = prev[current]
    return path


def find_first_skeleton_point(
    skeleton: list[list[bool]],
    width: int,
    height: int,
) -> tuple[int, int] | None:
    for y in range(height):
        for x in range(width):
            if skeleton[y][x]:
                return (x, y)
    return None


def bfs_on_skeleton(
    skeleton: list[list[bool]],
    width: int,
    height: int,
    start: tuple[int, int],
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], tuple[int, int]]]:
    queue = deque([start])
    dist = {start: 0}
    prev: dict[tuple[int, int], tuple[int, int]] = {}

    while queue:
        x, y = queue.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = x + dx
                ny = y + dy
                node = (nx, ny)
                if nx < 0 or nx >= width or ny < 0 or ny >= height:
                    continue
                if not skeleton[ny][nx] or node in dist:
                    continue
                dist[node] = dist[(x, y)] + 1
                prev[node] = (x, y)
                queue.append(node)

    return dist, prev


def is_simple_loop(skeleton: list[list[bool]], width: int, height: int) -> bool:
    point_count = 0
    off_degree_count = 0
    for y in range(height):
        for x in range(width):
            if not skeleton[y][x]:
                continue
            point_count += 1
            degree = neighbor_count(skeleton, x, y, width, height)
            if degree != 2:
                off_degree_count += 1

    if point_count == 0:
        return False
    return off_degree_count / point_count < 0.02


def build_loop_path_by_angle(skeleton: list[list[bool]], width: int, height: int) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    sum_x = 0.0
    sum_y = 0.0

    for y in range(height):
        for x in range(width):
            if skeleton[y][x]:
                points.append((x, y))
                sum_x += x
                sum_y += y

    if not points:
        return []

    cx = sum_x / len(points)
    cy = sum_y / len(points)
    points.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return points


def neighbor_count(skeleton: list[list[bool]], x: int, y: int, width: int, height: int) -> int:
    count = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx = x + dx
            ny = y + dy
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            if skeleton[ny][nx]:
                count += 1
    return count


def generate_sin_road_demo(
    num_points: int,
    width: float,
    height: float,
    noise_sigma: float,
) -> list[float]:
    points: list[float] = []
    for i in range(num_points):
        t = i / (num_points - 1)
        x = t * width
        y = height / 2 + (height * 0.3) * math.sin(2 * math.pi * t)
        y += noise_sigma * 0.5
        points.extend([x, y])
    return points


def generate_s_curve_demo(num_points: int, width: float, height: float) -> list[float]:
    points: list[float] = []
    for i in range(num_points):
        t = i / (num_points - 1)
        x = t * width
        y = height / 2
        y += (height * 0.25) * math.sin(math.pi * t)
        y += (height * 0.15) * math.sin(3 * math.pi * t)
        points.extend([x, y])
    return points
