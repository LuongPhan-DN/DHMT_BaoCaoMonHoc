from .curve import BSplineCurve


def compute_all(u: float, p: int, knot: list[float], n: int) -> list[float]:
    """Compute all B-Spline basis values N[i,p](u), i=0..n-1."""
    values = [0.0] * n
    u_eval = u
    u_min = knot[0]
    u_max = knot[-1]

    if u_eval >= u_max:
        u_eval = u_max - 1e-10
    if u_eval < u_min:
        u_eval = u_min

    for i in range(n):
        values[i] = 1.0 if knot[i] <= u_eval < knot[i + 1] else 0.0

    for degree in range(1, p + 1):
        next_values = [0.0] * n
        for i in range(n):
            left = 0.0
            right = 0.0

            denom1 = knot[i + degree] - knot[i]
            denom2 = knot[i + degree + 1] - knot[i + 1]

            if denom1 > 1e-12:
                left = (u_eval - knot[i]) / denom1 * values[i]
            if denom2 > 1e-12 and i + 1 < n:
                right = (knot[i + degree + 1] - u_eval) / denom2 * values[i + 1]

            next_values[i] = left + right
        values = next_values

    return values


def compute(i: int, p: int, u: float, knot: list[float]) -> float:
    """Compute one basis value N[i,p](u)."""
    if p == 0:
        return 1.0 if knot[i] <= u < knot[i + 1] else 0.0

    left = 0.0
    right = 0.0
    d1 = knot[i + p] - knot[i]
    d2 = knot[i + p + 1] - knot[i + 1]

    if d1 > 1e-12:
        left = (u - knot[i]) / d1 * compute(i, p - 1, u, knot)
    if d2 > 1e-12:
        right = (knot[i + p + 1] - u) / d2 * compute(i + 1, p - 1, u, knot)

    return left + right


def evaluate(u: float, curve: BSplineCurve) -> list[float]:
    """Evaluate a rational B-Spline point C(u)."""
    n = curve.unum
    p = curve.udegree
    basis_values = compute_all(u, p, curve.uknot, n)

    wx = 0.0
    wy = 0.0
    wz = 0.0
    w_sum = 0.0
    for i in range(n):
        w = curve.get_w(i)
        ni = basis_values[i] * w
        wx += ni * curve.get_x(i)
        wy += ni * curve.get_y(i)
        wz += ni * curve.get_z(i)
        w_sum += ni

    if abs(w_sum) < 1e-12:
        return [0.0, 0.0, 0.0]
    return [wx / w_sum, wy / w_sum, wz / w_sum]


def build_clamped_uniform_knot(n: int, p: int) -> list[float]:
    """Build a clamped uniform knot vector for n control points and degree p."""
    size = n + p + 1
    knot = [0.0] * size
    inner = n - p - 1

    for i in range(p + 1):
        knot[i] = 0.0

    for j in range(1, inner + 1):
        knot[p + j] = j / (inner + 1)

    for i in range(size - p - 1, size):
        knot[i] = 1.0

    return knot


def build_knot_by_averaging(uk: list[float], n: int, p: int) -> list[float]:
    """Build a non-uniform clamped knot vector using data-point averaging."""
    size = n + p + 1
    knot = [0.0] * size
    r = len(uk)

    for i in range(p + 1):
        knot[i] = 0.0
    for i in range(size - p - 1, size):
        knot[i] = 1.0

    num_internal = n - p - 1
    if num_internal > 0:
        d = r / (num_internal + 1)
        for j in range(1, num_internal + 1):
            jd = j * d
            idx = int(jd)
            alpha = jd - idx

            idx1 = max(0, min(r - 1, idx - 1))
            idx2 = max(0, min(r - 1, idx))
            knot[j + p] = (1.0 - alpha) * uk[idx1] + alpha * uk[idx2]

    return knot

