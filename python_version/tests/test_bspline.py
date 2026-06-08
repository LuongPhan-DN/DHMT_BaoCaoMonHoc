import os
import sys
import tempfile
import unittest


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bspline.core import basis
from bspline.core import reconstruction
from bspline.core.curve import BSplineCurve
from bspline.image.processor import generate_s_curve_demo
from bspline.io import bspline_file


class BSplineTest(unittest.TestCase):
    def test_knot_averaging_distribution(self):
        uk = [i / 99 for i in range(100)]
        n = 10
        p = 3

        knot = basis.build_knot_by_averaging(uk, n, p)

        self.assertEqual(n + p + 1, len(knot))
        for i in range(p + 1):
            self.assertAlmostEqual(0.0, knot[i], places=9)
        for i in range(len(knot) - p - 1, len(knot)):
            self.assertAlmostEqual(1.0, knot[i], places=9)
        for i in range(p + 1, len(knot) - p - 1):
            self.assertGreater(knot[i], knot[i - 1])
            self.assertGreater(knot[i], 0.0)
            self.assertLess(knot[i], 1.0)
        self.assertGreater(knot[len(knot) - p - 2], 0.8)

    def test_basis_partition_of_unity(self):
        n = 8
        p = 3
        knot = basis.build_clamped_uniform_knot(n, p)

        step = 0
        while step <= 10:
            u = step / 10
            values = basis.compute_all(u, p, knot, n)
            self.assertEqual(n, len(values))
            self.assertAlmostEqual(1.0, sum(values), places=9)
            for value in values:
                self.assertGreaterEqual(value, 0.0)
            step += 1

    def test_reconstruction_accuracy(self):
        data_points = generate_s_curve_demo(100, 400.0, 200.0)
        curve = reconstruction.reconstruct(data_points, 12, 3, 0.0)

        self.assertIsNotNone(curve)
        self.assertEqual(12, curve.unum)
        self.assertEqual(3, curve.udegree)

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
        avg_error = total_error / m

        print(f"Test S-curve reconstruction average error: {avg_error} pixels")
        self.assertLess(avg_error, 2.0)

    def test_file_io_flags_preserved(self):
        curve = BSplineCurve(5, 3)
        curve.uknot = [0, 0, 0, 0, 0.5, 1, 1, 1, 1]
        curve.set_point(0, 10, 20, 0, 1)
        curve.set_point(1, 30, 40, 0, 1)
        curve.set_point(2, 50, 60, 0, 1)
        curve.set_point(3, 70, 80, 0, 1)
        curve.set_point(4, 90, 100, 0, 1)
        curve.point_flags = [0, 1, 2, 0, 4]

        handle = tempfile.NamedTemporaryFile(prefix="bspline_test_", suffix=".dat", delete=False)
        temp_path = handle.name
        handle.close()
        try:
            bspline_file.write_curves(temp_path, [curve])
            read_list = bspline_file.read_curves(temp_path)
            self.assertEqual(1, len(read_list))

            read_curve = read_list[0]
            self.assertEqual(curve.unum, read_curve.unum)
            self.assertEqual(curve.udegree, read_curve.udegree)
            for i in range(curve.unum):
                self.assertAlmostEqual(curve.get_x(i), read_curve.get_x(i), places=9)
                self.assertAlmostEqual(curve.get_y(i), read_curve.get_y(i), places=9)
                self.assertEqual(curve.point_flags[i], read_curve.point_flags[i])
        finally:
            os.remove(temp_path)


if __name__ == "__main__":
    unittest.main()

