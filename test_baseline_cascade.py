"""Unit tests cho bo doc cascade va pipeline baseline (Viec 2 - Khoa)."""

import os
import tempfile
import unittest

from baseline_cascade import (
    DEFAULT_AUTHOR_MAP,
    DEFAULT_METRICS_PKL,
    load_cascade_features,
    load_node_metrics_by_id,
    parse_cascade_line,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_1000 = os.path.join(BASE_DIR, "docs", "cascade_sample_1000.txt")


class TestBaselineCascade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = load_node_metrics_by_id(DEFAULT_AUTHOR_MAP, DEFAULT_METRICS_PKL)

    def test_parse_lf_and_crlf(self):
        line_lf = "p1\t10\t2\t10 20\t10:20:3\t1\t1.0\n"
        line_crlf = "p1\t10\t2\t10 20\t10:20:3\t1\t1.0\r\n"
        self.assertEqual(parse_cascade_line(line_lf, 1, "mem"), parse_cascade_line(line_crlf, 1, "mem"))
        n, e, nodes, y = parse_cascade_line(line_crlf, 1, "mem")
        self.assertEqual(n, 2)
        self.assertEqual(e, 1)
        self.assertEqual(nodes, [10, 20])
        self.assertAlmostEqual(y, 1.0)

    def test_parse_null_edges(self):
        line = "p2\t5\t1\t5\tnull\t0\t0\n"
        n, e, nodes, y = parse_cascade_line(line, 1, "mem")
        self.assertEqual((n, e, nodes, y), (1, 0, [5], 0.0))

    def test_invalid_field_count_raises(self):
        with self.assertRaises(ValueError):
            parse_cascade_line("a\tb\tc\n", 1, "mem")

    def test_sample_1000_loads_cleanly(self):
        if not os.path.exists(SAMPLE_1000):
            self.skipTest("Khong tim thay docs/cascade_sample_1000.txt")
        X, y = load_cascade_features(SAMPLE_1000, self.metrics, validate_strict=True)
        self.assertEqual(X.shape, (1000, 8))
        self.assertEqual(y.shape, (1000,))

    def test_crlf_file_load_features(self):
        content = "p1\t0\t2\t0 1\t0:1:1\t3\t2.0\r\n"
        with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as tf:
            tf.write(content.encode("utf-8"))
            tmp_path = tf.name
        try:
            X, y = load_cascade_features(tmp_path, self.metrics, validate_strict=True)
            self.assertEqual(X.shape, (1, 8))
            self.assertAlmostEqual(X[0, 0], 2.0)   # num_nodes
            self.assertAlmostEqual(X[0, 1], 1.0)   # num_edges
            self.assertAlmostEqual(X[0, 2], 0.5)   # density = 1 / (2*1)
            self.assertAlmostEqual(y[0], 2.0)
        finally:
            os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main()
