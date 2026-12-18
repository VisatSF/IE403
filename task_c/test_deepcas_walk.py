"""Kiểm thử deepcas_walk trên đồ thị nhỏ tự tạo. Chạy: pytest -q"""

import math

import networkx as nx
import numpy as np
import pytest

from deepcas_walk import MODES, RandomWalkSampler, pad_walks, sample_walks

ALPHA = 0.01


@pytest.fixture
def global_graph():
    """Đồ thị toàn cục G: 7 nút, nút 1 có bậc ra lớn trong G."""
    G = nx.DiGraph()
    G.add_edges_from([(1, 2), (1, 3), (1, 5), (1, 6), (2, 3), (3, 4), (4, 1), (2, 5), (5, 6), (6, 1), (7, 1)])
    return G


@pytest.fixture
def cascade():
    """Đồ thị cascade g_c: 1->2, 1->3, 2->3, 3->4; nút 4 là ngõ cụt."""
    g = nx.DiGraph()
    g.add_edges_from([(1, 2), (1, 3), (2, 3), (3, 4)])
    return g


# ----------------------------------------------------------- xác suất đúng công thức
@pytest.mark.parametrize("mode", MODES)
def test_probabilities_sum_to_one(cascade, global_graph, mode):
    s = RandomWalkSampler(global_graph, mode=mode)
    assert math.isclose(sum(s.start_probs(cascade).values()), 1.0)
    for v in cascade:
        p = s.transition_probs(cascade, v)
        if p:
            assert math.isclose(sum(p.values()), 1.0)


def test_deg_c_matches_formula(cascade):
    s = RandomWalkSampler(mode="deg_c", alpha=ALPHA)
    # Bậc ra trong cascade: 1->2, 2->1, 3->1, 4->0
    deg = {1: 2, 2: 1, 3: 1, 4: 0}
    z = sum(d + ALPHA for d in deg.values())
    for v, p in s.start_probs(cascade).items():
        assert math.isclose(p, (deg[v] + ALPHA) / z)
    # Từ nút 1: hàng xóm 2 (bậc 1) và 3 (bậc 1) -> bằng nhau
    p1 = s.transition_probs(cascade, 1)
    assert math.isclose(p1[2], 0.5) and math.isclose(p1[3], 0.5)


def test_deg_G_uses_global_degree(cascade, global_graph):
    s = RandomWalkSampler(global_graph, mode="deg_G", alpha=ALPHA)
    # Từ nút 1: bậc ra trong G của 2 là 2, của 3 là 1
    p = s.transition_probs(cascade, 1)
    assert math.isclose(p[2], (2 + ALPHA) / (2 + 1 + 2 * ALPHA))
    assert p[2] > p[3]


def test_edge_mode_uses_weights():
    g = nx.DiGraph()
    g.add_edge("a", "b", weight=9.0)
    g.add_edge("a", "c", weight=1.0)
    s = RandomWalkSampler(mode="edge", alpha=ALPHA)
    p = s.transition_probs(g, "a")
    assert math.isclose(p["b"], (9 + ALPHA) / (10 + 2 * ALPHA))
    # Nút xuất phát theo bậc ra có trọng số: a = 10, b = c = 0
    assert s.start_probs(g)["a"] > 0.99


def test_edge_mode_falls_back_to_global_weight(global_graph):
    G = global_graph.copy()
    G[1][2]["weight"] = 5.0
    g = nx.DiGraph([(1, 2), (1, 3)])  # cascade không có thuộc tính trọng số
    p = RandomWalkSampler(G, mode="edge", alpha=ALPHA).transition_probs(g, 1)
    assert math.isclose(p[2], (5 + ALPHA) / (5 + 1 + 2 * ALPHA))


def test_alpha_gives_zero_score_nodes_positive_prob(cascade):
    p = RandomWalkSampler(mode="deg_c", alpha=ALPHA).start_probs(cascade)
    assert p[4] > 0  # nút 4 có bậc ra 0


def test_node_missing_from_global_graph(global_graph):
    g = nx.DiGraph([(1, 99)])  # nút 99 không có trong G
    p = RandomWalkSampler(global_graph, mode="deg_G").start_probs(g)
    assert p[99] > 0


# ------------------------------------------------------------------ chuỗi sinh ra
@pytest.mark.parametrize("mode", MODES)
def test_walk_shape_and_validity(cascade, global_graph, mode):
    walks = sample_walks(cascade, global_graph, mode=mode, K=200, T=10, seed=1)
    assert len(walks) == 200
    for w in walks:
        assert 1 <= len(w) <= 10
        assert all(v in cascade for v in w)
        for a, b in zip(w, w[1:]):
            assert cascade.has_edge(a, b), f"bước {a}->{b} không phải cạnh của cascade"


def test_walk_stops_at_dead_end(cascade):
    for w in sample_walks(cascade, K=200, T=10, seed=2):
        assert 4 not in w[:-1]  # nút 4 chỉ có thể đứng cuối
        if len(w) < 10:
            assert w[-1] == 4


def test_cycle_reaches_full_length():
    g = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    walks = sample_walks(g, K=50, T=10, seed=3)
    assert all(len(w) == 10 for w in walks)


def test_seed_is_reproducible(cascade):
    assert sample_walks(cascade, seed=7) == sample_walks(cascade, seed=7)
    assert sample_walks(cascade, seed=7) != sample_walks(cascade, seed=8)


def test_empirical_start_frequency_matches_theory(cascade):
    s = RandomWalkSampler(mode="deg_c", K=20000, T=1, seed=0)
    walks = s.sample(cascade)
    counts = {v: 0 for v in cascade}
    for w in walks:
        counts[w[0]] += 1
    for v, p in s.start_probs(cascade).items():
        assert abs(counts[v] / len(walks) - p) < 0.015


def test_undirected_graph_supported():
    g = nx.path_graph(5)
    walks = sample_walks(g, K=20, T=10, seed=0)
    assert all(len(w) == 10 for w in walks)


def test_single_node_and_empty_cascade():
    one = nx.DiGraph()
    one.add_node("x")
    assert sample_walks(one, K=3, T=10) == [["x"], ["x"], ["x"]]
    assert sample_walks(nx.DiGraph(), K=3) == []


def test_pad_walks():
    assert pad_walks([[1, 2], [3]], T=3, pad=0) == [[1, 2, 0], [3, 0, 0]]


# ------------------------------------------------------------------ kiểm tra tham số
def test_invalid_arguments():
    with pytest.raises(ValueError):
        RandomWalkSampler(mode="pagerank")
    with pytest.raises(ValueError):
        RandomWalkSampler(mode="deg_G")  # thiếu G
    with pytest.raises(ValueError):
        RandomWalkSampler(alpha=0)
    with pytest.raises(ValueError):
        RandomWalkSampler(K=0)


def test_defaults_match_paper():
    s = RandomWalkSampler()
    assert (s.K, s.T, s.alpha) == (200, 10, 0.01)


def test_accepts_numpy_generator(cascade):
    rng = np.random.default_rng(5)
    assert len(sample_walks(cascade, K=4, seed=rng)) == 4
