"""
deepcas_walk.py – Bộ lấy mẫu random walk cho DeepCas (Task C, tuần 1).

Cài đặt Bước 1 của DeepCas (Li, Ma, Guo, Mei, WWW 2017, mục 3.3–3.4): biểu diễn một
đồ thị cascade g_c bằng K chuỗi nút, mỗi chuỗi tối đa T nút.

Xác suất chọn nút xuất phát v trong V_c:
    P(v)   = (sc(v) + α) / Σ_{u ∈ V_c} (sc(u) + α)
Xác suất đi từ v sang hàng xóm đi ra u ∈ N_c(v):
    P(u|v) = (sc(u) + α) / Σ_{s ∈ N_c(v)} (sc(s) + α)

Ba chế độ điểm sc(·):
    "edge"  : sc(u) = w_vu, trọng số cạnh (v, u). Với nút xuất phát dùng tổng
              trọng số cạnh đi ra của v (bậc ra có trọng số).
    "deg_c" : sc(u) = bậc ra của u trong đồ thị cascade g_c.
    "deg_G" : sc(u) = bậc ra của u trong đồ thị toàn cục G.

Một chuỗi dừng khi đủ T nút hoặc khi nút hiện tại không còn hàng xóm đi ra
(walker nhảy về trạng thái xuất phát, tức bắt đầu chuỗi mới). Vì vậy chuỗi có
thể ngắn hơn T; dùng `pad_walks` nếu mô hình cần ma trận K × T cố định.

Ví dụ:
    >>> import networkx as nx
    >>> g = nx.DiGraph([("a", "b"), ("b", "c")])
    >>> walks = sample_walks(g, mode="deg_c", K=3, T=10, seed=0)
    >>> len(walks)
    3

Đồ thị vô hướng (nx.Graph) cũng được: khi đó "bậc ra" là bậc thường và
hàng xóm đi ra là mọi hàng xóm.
"""

from __future__ import annotations

import bisect
import sys
from dataclasses import dataclass
from typing import Hashable, Iterable, Optional

import networkx as nx
import numpy as np

__all__ = ["MODES", "RandomWalkSampler", "sample_walks", "pad_walks", "configure_utf8_stdio"]


def configure_utf8_stdio() -> None:
    """Đặt UTF-8 cho stdout/stderr để tránh UnicodeEncodeError trên Windows (cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

MODES = ("edge", "deg_c", "deg_G")

# Giá trị mặc định theo bài báo / bảng phân công.
DEFAULT_K = 200
DEFAULT_T = 10
DEFAULT_ALPHA = 0.01


def _out_degree(graph: nx.Graph, node: Hashable) -> int:
    """Bậc ra với DiGraph, bậc thường với Graph; 0 nếu nút không có trong đồ thị."""
    if node not in graph:
        return 0
    if graph.is_directed():
        return graph.out_degree(node)
    return graph.degree(node)


def _out_neighbors(graph: nx.Graph, node: Hashable) -> list:
    if graph.is_directed():
        return list(graph.successors(node))
    return list(graph.neighbors(node))


@dataclass
class _Dist:
    """Phân phối rời rạc đã chuẩn hoá, lấy mẫu bằng tìm kiếm nhị phân trên CDF."""

    items: list
    probs: np.ndarray
    cdf: np.ndarray
    cdf_list: list[float]

    @classmethod
    def from_scores(cls, items: list, scores: Iterable[float], alpha: float) -> "_Dist":
        s = np.asarray(list(scores), dtype=float) + alpha
        probs = s / s.sum()
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0  # tránh lỗi làm tròn
        return cls(items, probs, cdf, cdf.tolist())

    def draw(self, rng: np.random.Generator):
        idx = bisect.bisect_right(self.cdf_list, rng.random())
        return self.items[min(idx, len(self.items) - 1)]


class RandomWalkSampler:
    """Lấy mẫu K chuỗi random walk từ một đồ thị cascade theo DeepCas.

    Tham số
    -------
    global_graph : đồ thị toàn cục G. Bắt buộc với mode="deg_G"; với mode="edge"
        được dùng để tra trọng số khi cạnh trong cascade không có trọng số.
    mode : một trong "edge", "deg_c", "deg_G".
    K : số chuỗi cần lấy (mặc định 200).
    T : số nút tối đa mỗi chuỗi (mặc định 10).
    alpha : hệ số làm trơn α (mặc định 0.01), phải > 0.
    weight : tên thuộc tính trọng số cạnh (mặc định "weight"; thiếu thì coi là 1).
    seed : số nguyên hoặc np.random.Generator để kết quả lặp lại được.

    Một sampler dùng được cho nhiều cascade: bậc trong G được tra trực tiếp từ G,
    còn mọi bảng xác suất của cascade được tính lại mỗi lần gọi `sample`.
    """

    def __init__(
        self,
        global_graph: Optional[nx.Graph] = None,
        mode: str = "deg_c",
        K: int = DEFAULT_K,
        T: int = DEFAULT_T,
        alpha: float = DEFAULT_ALPHA,
        weight: str = "weight",
        seed=None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode phải là một trong {MODES}, nhận được {mode!r}")
        if mode == "deg_G" and global_graph is None:
            raise ValueError('mode="deg_G" cần global_graph (đồ thị toàn cục G)')
        if K < 1 or T < 1:
            raise ValueError("K và T phải >= 1")
        if alpha <= 0:
            raise ValueError("alpha phải > 0 để mọi nút đều có xác suất dương")
        self.G = global_graph
        self.mode = mode
        self.K = int(K)
        self.T = int(T)
        self.alpha = float(alpha)
        self.weight = weight
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        if global_graph is not None:
            if global_graph.is_directed():
                self._global_deg = dict(global_graph.out_degree())
            else:
                self._global_deg = dict(global_graph.degree())
        else:
            self._global_deg = {}

    # ------------------------------------------------------------------ điểm sc(·)
    def _edge_weight(self, cascade: nx.Graph, v, u) -> float:
        data = cascade.get_edge_data(v, u) or {}
        if self.weight in data:
            return float(data[self.weight])
        if self.G is not None and self.G.has_edge(v, u):
            return float(self.G.get_edge_data(v, u).get(self.weight, 1.0))
        return 1.0

    def _node_score(self, cascade: nx.Graph, u) -> float:
        """Điểm dùng cho nút xuất phát (và cho bước đi ở chế độ deg_c / deg_G)."""
        if self.mode == "deg_c":
            return float(_out_degree(cascade, u))
        if self.mode == "deg_G":
            return float(self._global_deg.get(u, 0))
        # "edge": bậc ra có trọng số trong cascade
        return float(sum(self._edge_weight(cascade, u, s) for s in _out_neighbors(cascade, u)))

    def _step_score(self, cascade: nx.Graph, v, u) -> float:
        if self.mode == "edge":
            return self._edge_weight(cascade, v, u)
        return self._node_score(cascade, u)

    # ------------------------------------------------------------ bảng xác suất
    def start_probs(self, cascade: nx.Graph) -> dict:
        """Trả về {nút: P(nút xuất phát)} – tiện để kiểm thử và phân tích."""
        d = self._start_dist(cascade)
        return dict(zip(d.items, d.probs.tolist())) if d else {}

    def transition_probs(self, cascade: nx.Graph, v) -> dict:
        """Trả về {u: P(u | v)} trên các hàng xóm đi ra của v; rỗng nếu v là ngõ cụt."""
        d = self._step_dist(cascade, v)
        return dict(zip(d.items, d.probs.tolist())) if d else {}

    def _start_dist(self, cascade: nx.Graph) -> Optional[_Dist]:
        nodes = list(cascade.nodes())
        if not nodes:
            return None
        return _Dist.from_scores(nodes, (self._node_score(cascade, u) for u in nodes), self.alpha)

    def _step_dist(self, cascade: nx.Graph, v) -> Optional[_Dist]:
        nbrs = _out_neighbors(cascade, v)
        if not nbrs:
            return None
        return _Dist.from_scores(nbrs, (self._step_score(cascade, v, u) for u in nbrs), self.alpha)

    # ------------------------------------------------------------------ lấy mẫu
    def sample(self, cascade: nx.Graph) -> list[list]:
        """Lấy K chuỗi từ cascade. Mỗi chuỗi là list mã nút, dài từ 1 đến T.

        Cascade rỗng trả về list rỗng.
        """
        start = self._start_dist(cascade)
        if start is None:
            return []
        step_cache: dict = {}  # bảng P(·|v) chỉ tính một lần cho mỗi v
        walks = []
        for _ in range(self.K):
            v = start.draw(self.rng)
            walk = [v]
            while len(walk) < self.T:
                if v not in step_cache:
                    step_cache[v] = self._step_dist(cascade, v)
                dist = step_cache[v]
                if dist is None:  # ngõ cụt -> nhảy về trạng thái xuất phát, kết thúc chuỗi
                    break
                v = dist.draw(self.rng)
                walk.append(v)
            walks.append(walk)
        return walks


def sample_walks(
    cascade: nx.Graph,
    global_graph: Optional[nx.Graph] = None,
    mode: str = "deg_c",
    K: int = DEFAULT_K,
    T: int = DEFAULT_T,
    alpha: float = DEFAULT_ALPHA,
    weight: str = "weight",
    seed=None,
) -> list[list]:
    """Hàm tiện dụng: tạo RandomWalkSampler rồi lấy K chuỗi từ một cascade."""
    return RandomWalkSampler(global_graph, mode, K, T, alpha, weight, seed).sample(cascade)


def pad_walks(walks: list[list], T: int, pad=None) -> list[list]:
    """Đệm mỗi chuỗi bằng `pad` cho đủ T phần tử (để xếp thành ma trận K × T)."""
    return [list(w) + [pad] * (T - len(w)) for w in walks]


if __name__ == "__main__":
    configure_utf8_stdio()
    # Demo nhanh trên đồ thị tự tạo: python deepcas_walk.py
    G = nx.DiGraph()
    G.add_edges_from([(1, 2), (1, 3), (2, 3), (3, 4), (4, 1), (2, 5), (5, 6), (6, 1), (7, 1)])
    cascade = G.subgraph([1, 2, 3, 4]).copy()
    for mode in MODES:
        walks = sample_walks(cascade, G, mode=mode, K=5, T=10, seed=42)
        print(f"[{mode}]")
        for w in walks:
            print("  ", w)
