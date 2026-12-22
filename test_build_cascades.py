"""Kiểm thử build_cascades.py trên một dump AMiner thu nhỏ (chạy: python -m unittest test_build_cascades)."""
import tempfile
import unittest
from pathlib import Path

import build_cascades as bc

DUMP = """#*Root
#@a1, a2
#t2003
#index R

#*Same year citer
#@d1
#t2003
#index P0
#%R

#*Citer next year
#@b1
#t2004
#index P1
#%R
#%R

#*Citer two years later
#@c1
#t2005
#index P2
#%R

#*Author not in G
#@zz
#t2004
#index P3
#%R

#*Root with first author outside G
#@zz, a1
#t2004
#index R2
"""
IDS = {"a1": 0, "a2": 1, "b1": 2, "c1": 3, "d1": 4}
ADJ = {0: {2: 5, 1: 2, 0: 9}, 1: {}, 2: {}, 3: {0: 1}, 4: {}}


class BuildCascadesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "dblp.txt"
        self.path.write_text(DUMP, encoding="utf-8")
        self.windows, self.dropped = bc.collect_windows(self.path, IDS, 2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_roots_and_dropped(self):
        self.assertIn("R", self.windows)
        self.assertNotIn("R2", self.windows)
        self.assertEqual(self.dropped["first_author_not_in_global_graph"], 2)  # P3 và R2
        self.assertEqual(self.windows["R"].first_author, 0)

    def test_nodes_edges_label_same_year_included(self):
        c = {x.paper_id: x for x in bc.construct_cascades(self.windows, ADJ, 1, 1, True)}["R"]
        self.assertEqual(c.nodes, frozenset({0, 1, 2, 4}))
        self.assertEqual(c.edges, {(0, 2): 5, (0, 1): 2})  # induced from G, no self loop 0->0
        self.assertEqual(c.delta_s, 1)  # c1 cites two years later
        self.assertAlmostEqual(c.label, 1.0)
        self.assertEqual(c.start_node, 0)

    def test_same_year_excluded(self):
        c = {x.paper_id: x for x in bc.construct_cascades(self.windows, ADJ, 1, 1, False)}["R"]
        self.assertEqual(c.nodes, frozenset({0, 1, 2}))

    def test_export_and_label_consistency(self):
        cascades = [c for c in bc.construct_cascades(self.windows, ADJ, 1, 1, True) if c.paper_id == "R"]
        out = Path(self.tmp.name) / "c.txt"
        bc.export_split(out, cascades)
        fields = out.read_text(encoding="utf-8").rstrip("\n").split("\t")
        self.assertEqual(len(fields), 7)
        self.assertEqual(fields[0:3], ["R", "0", "4"])
        self.assertEqual(fields[3], "0 1 2 4")
        self.assertEqual(fields[4], "0:1:2 0:2:5")
        self.assertEqual(fields[5:], ["1", "1"])

    def test_zero_growth_downsample_keeps_half(self):
        cs = [bc.Cascade(str(i), 2005, 0, frozenset({0}), {}, 0, 0.0, False) for i in range(10)]
        cs += [bc.Cascade("x", 2005, 0, frozenset({0}), {}, 3, 2.0, False)]
        kept, zero_before = bc.downsample_zero_growth(cs, 1)
        self.assertEqual(zero_before, 10)
        self.assertEqual(sum(c.delta_s == 0 for c in kept), 5)
        self.assertEqual(sum(c.delta_s != 0 for c in kept), 1)


if __name__ == "__main__":
    unittest.main()
