import math

from .curve import BSplineCurve
from . import basis


def reconstruct(
    data_points: list[float],
    num_ctrl_pts: int,
    degree: int,
    z_value: float,
) -> BSplineCurve:
    """Reconstruct a non-uniform B-Spline curve by least-squares approximation."""
    if len(data_points) < 8:
        raise ValueError("Need at least four 2D data points.")
    if len(data_points) % 2 != 0:
        raise ValueError("data_points must be [x0,y0, x1,y1, ...].")
    if num_ctrl_pts < degree + 2:
        raise ValueError(f"Need at least {degree + 2} control points.")

    m = len(data_points) // 2
    qx = [data_points[k * 2] for k in range(m)]
    qy = [data_points[k * 2 + 1] for k in range(m)]

    n = num_ctrl_pts - 1
    p = degree
    uk = chord_length_parameterize(qx, qy, m)
    knot = basis.build_knot_by_averaging(uk, num_ctrl_pts, p)
    if len(knot) != num_ctrl_pts + p + 1:
        knot = basis.build_clamped_uniform_knot(num_ctrl_pts, p)

    p0x = qx[0]
    p0y = qy[0]
    pnx = qx[-1]
    pny = qy[-1]

    inner_pts = m - 2
    inner_ctrl = n - 1
    if inner_ctrl < 1:
        raise ValueError(f"Need at least {degree + 2} control points.")

    n_mat = [[0.0] * inner_ctrl for _ in range(inner_pts)]
    rx = [0.0] * inner_pts
    ry = [0.0] * inner_pts

    for k in range(inner_pts):
        u = uk[k + 1]
        nk = basis.compute_all(u, p, knot, num_ctrl_pts)

        rx[k] = qx[k + 1] - nk[0] * p0x - nk[n] * pnx
        ry[k] = qy[k + 1] - nk[0] * p0y - nk[n] * pny

        for i in range(inner_ctrl):
            n_mat[k][i] = nk[i + 1]

    normal = [[0.0] * inner_ctrl for _ in range(inner_ctrl)]
    rhs_x = [0.0] * inner_ctrl
    rhs_y = [0.0] * inner_ctrl

    for row_idx in range(inner_pts):
        row = n_mat[row_idx]
        for i in range(inner_ctrl):
            rhs_x[i] += row[i] * rx[row_idx]
            rhs_y[i] += row[i] * ry[row_idx]
            for j in range(inner_ctrl):
                normal[i][j] += row[i] * row[j]

    for i in range(inner_ctrl):
        normal[i][i] += 1e-8

    px = solve_linear_system(normal, rhs_x)
    py = solve_linear_system(normal, rhs_y)

    curve = BSplineCurve(num_ctrl_pts, p)
    curve.uknot = knot
    curve.uknot_type = 1
    curve.set_point(0, p0x, p0y, z_value, 1.0)
    for i in range(inner_ctrl):
        curve.set_point(i + 1, px[i], py[i], z_value, 1.0)
    curve.set_point(n, pnx, pny, z_value, 1.0)

    return curve


def solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve Ax=b using Gaussian elimination with partial pivoting."""
    n = len(rhs)
    a = [row[:] for row in matrix]
    b = rhs[:]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-14:
            raise ValueError("Singular least-squares system.")
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            b[col], b[pivot] = b[pivot], b[col]

        pivot_value = a[col][col]
        for row in range(col + 1, n):
            factor = a[row][col] / pivot_value
            if factor == 0.0:
                continue
            a[row][col] = 0.0
            for j in range(col + 1, n):
                a[row][j] -= factor * a[col][j]
            b[row] -= factor * b[col]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = b[i]
        for j in range(i + 1, n):
            total -= a[i][j] * x[j]
        x[i] = total / a[i][i]

    return x


def chord_length_parameterize(qx: list[float], qy: list[float], m: int) -> list[float]:
    """Parameterize data points by cumulative chord length."""
    uk = [0.0] * m
    dist = [0.0] * m
    total = 0.0

    for k in range(1, m):
        dx = qx[k] - qx[k - 1]
        dy = qy[k] - qy[k - 1]
        dist[k] = math.sqrt(dx * dx + dy * dy)
        total += dist[k]

    if total < 1e-12:
        for k in range(m):
            uk[k] = k / (m - 1)
    else:
        for k in range(1, m):
            uk[k] = uk[k - 1] + dist[k] / total
    uk[-1] = 1.0
    return uk


def moving_average_smooth(data_points: list[float], window_size: int) -> list[float]:
    """Smooth [x,y] points with a moving average window."""
    m = len(data_points) // 2
    smoothed = [0.0] * len(data_points)
    half = window_size // 2

    for k in range(m):
        sum_x = 0.0
        sum_y = 0.0
        count = 0
        for j in range(k - half, k + half + 1):
            idx = max(0, min(m - 1, j))
            sum_x += data_points[idx * 2]
            sum_y += data_points[idx * 2 + 1]
            count += 1
        smoothed[k * 2] = sum_x / count
        smoothed[k * 2 + 1] = sum_y / count

    return smoothed


def gaussian_smooth(data_points: list[float], sigma: float) -> list[float]:
    """Smooth [x,y] points with a 1D Gaussian kernel along point order."""
    if sigma <= 0:
        return data_points[:]

    m = len(data_points) // 2
    radius = math.ceil(3 * sigma)
    smoothed = [0.0] * len(data_points)

    kernel_size = 2 * radius + 1
    kernel = [0.0] * kernel_size
    kernel_sum = 0.0
    for j in range(kernel_size):
        d = j - radius
        kernel[j] = math.exp(-0.5 * d * d / (sigma * sigma))
        kernel_sum += kernel[j]
    kernel = [v / kernel_sum for v in kernel]

    for k in range(m):
        sum_x = 0.0
        sum_y = 0.0
        for j in range(kernel_size):
            idx = max(0, min(m - 1, k - radius + j))
            sum_x += kernel[j] * data_points[idx * 2]
            sum_y += kernel[j] * data_points[idx * 2 + 1]
        smoothed[k * 2] = sum_x
        smoothed[k * 2 + 1] = sum_y

    return smoothed

