"""
deepcas_model.py – Mô hình DeepCas bằng PyTorch (Task C, tuần 2).

Cài đặt mục 3.5 của DeepCas (Li, Ma, Guo, Mei, WWW 2017), nối ngay sau bộ lấy
mẫu random walk `deepcas_walk.py`:

    walks (N, K, T)  --Embedding-->  (N, K, T, H)
                     --Bi-GRU----->  h_i^k  (N, K, T, 2·Hg)
                     --Attention-->  h(g_c) (N, 2·Hg)      công thức (4)
                     --MLP-------->  f(g_c) (N,)           ≈ log2(Δs + 1)

Attention hai tầng theo công thức (4) của bài:

    h(g_c) = Σ_{k=1..K} Σ_{i=1..T} ((1 − a_c)^{⌊k/B⌋} · a_c) · λ_i · h_i^k
    a_c    = p_geo ^ ⌊log2(sz(g_c) + 1)⌋

* Tầng giữa các chuỗi: phân phối HÌNH HỌC trên các nhóm mini-batch, mỗi nhóm
  B = 5 chuỗi liên tiếp. Chỉ có MỘT tham số p_geo học được (qua sigmoid), cascade
  càng lớn thì a_c càng nhỏ nên trọng số trải ra nhiều nhóm chuỗi hơn.
* Tầng trong một chuỗi: phân phối ĐA THỨC λ_1..λ_T trên T vị trí nút
  (softmax của T tham số), dùng chung cho mọi cascade.

Quy ước chỉ số: chuỗi được đánh số từ 0 trong code, nhóm của chuỗi k là k // B,
nên nhóm đầu có đủ B chuỗi (giống code TensorFlow của tác giả). Bài viết ⌊k/B⌋
với k từ 1, khiến nhóm đầu chỉ có B − 1 chuỗi; khác biệt này không đáng kể.

Đệm (padding): mã 0 là PAD. Mã nút thật phải >= 1; dùng `walks_to_tensor` để
đổi list chuỗi (mã nút số nguyên từ 0, theo author_id_map.tsv) sang tensor đã
cộng 1. Bi-GRU dùng pack_padded_sequence nên GRU ngược bắt đầu từ nút thật cuối
cùng, và vị trí đệm có h = 0 (không đóng góp vào tổng ở công thức (4)).

Chạy thử overfit 20 mẫu giả:  python deepcas_model.py
Tóm tắt bài: docs/Tom_tat_DeepCas.md · đối chiếu gen_walks: docs/gen_walks_note.md
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

try:
    from task_c.deepcas_walk import configure_utf8_stdio
except ImportError:
    from deepcas_walk import configure_utf8_stdio

__all__ = ["DeepCas", "walks_to_tensor", "size_bucket", "PAD"]

PAD = 0

# Siêu tham số theo bài (mục 4.4) và code tác giả (tensorflow/run.py).
DEFAULT_K = 200      # số chuỗi mỗi cascade
DEFAULT_T = 10       # độ dài tối đa mỗi chuỗi
DEFAULT_B = 5        # số chuỗi mỗi mini-batch trong attention hình học
DEFAULT_EMB = 50     # kích thước embedding cho AMiner
DEFAULT_GRU = 32     # số chiều ẩn mỗi chiều của Bi-GRU
DEFAULT_MLP = (32, 16)


def size_bucket(sizes: torch.Tensor) -> torch.Tensor:
    """⌊log2(sz + 1)⌋ – số mũ của p_geo trong a_c. `sizes` là số nút |V_c^t|."""
    sizes = torch.as_tensor(sizes, dtype=torch.float64)
    return torch.floor(torch.log2(sizes.clamp(min=0) + 1.0))


def walks_to_tensor(
    batch_walks: Sequence[Sequence[Sequence[int]]],
    K: int = DEFAULT_K,
    T: int = DEFAULT_T,
) -> torch.LongTensor:
    """Đổi list cascade -> list chuỗi -> list mã nút thành tensor (N, K, T).

    Mã nút đầu vào là số nguyên >= 0 (mã của file ánh xạ). Đầu ra cộng 1 để
    dành 0 cho PAD. Chuỗi dài hơn T bị cắt, cascade có hơn K chuỗi bị cắt,
    thiếu thì đệm PAD.
    """
    out = torch.full((len(batch_walks), K, T), PAD, dtype=torch.long)
    for n, walks in enumerate(batch_walks):
        for k, walk in enumerate(walks[:K]):
            ids = [int(v) for v in walk[:T]]
            if any(v < 0 for v in ids):
                raise ValueError("mã nút phải >= 0 (đệm -1 thì bỏ đi trước khi gọi)")
            if ids:
                out[n, k, : len(ids)] = torch.tensor(ids) + 1
    return out


class DeepCas(nn.Module):
    """DeepCas: embedding -> Bi-GRU -> attention hai tầng -> MLP.

    Tham số
    -------
    n_nodes : số nút của G (mã nút 0..n_nodes-1). Bảng embedding có n_nodes + 1
        dòng, dòng 0 là PAD.
    emb_dim : H, kích thước embedding nút (bài dùng 50 cho AMiner).
    gru_hidden : số chiều ẩn của mỗi GRU; vector nút là 2·gru_hidden.
    K, T : số chuỗi và độ dài chuỗi tối đa (200, 10).
    B : số chuỗi mỗi nhóm mini-batch của attention hình học (5).
    mlp_dims : các tầng ẩn của MLP; tầng ra tuyến tính 1 chiều.
    pretrained : tensor (n_nodes, emb_dim) để khởi tạo embedding (vd. node2vec),
        tuỳ chọn.
    size_feature : nối log2(sz + 1) / 4 vào h(g_c) trước MLP (mở rộng so với bài, mặc định tắt).
    dropout : dropout trên embedding (code tác giả mặc định không dùng).
    """

    def __init__(
        self,
        n_nodes: int,
        emb_dim: int = DEFAULT_EMB,
        gru_hidden: int = DEFAULT_GRU,
        K: int = DEFAULT_K,
        T: int = DEFAULT_T,
        B: int = DEFAULT_B,
        mlp_dims: Sequence[int] = DEFAULT_MLP,
        pretrained: Optional[torch.Tensor] = None,
        dropout: float = 0.0,
        size_feature: bool = False,
    ):
        super().__init__()
        if n_nodes < 1 or K < 1 or T < 1 or B < 1:
            raise ValueError("n_nodes, K, T, B phải >= 1")
        self.n_nodes, self.K, self.T, self.B = n_nodes, K, T, B
        self.hidden_dim = 2 * gru_hidden

        # Bước 2: x = A·q, tra bảng thay cho nhân one-hot.
        self.embedding = nn.Embedding(n_nodes + 1, emb_dim, padding_idx=PAD)
        if pretrained is not None:
            if tuple(pretrained.shape) != (n_nodes, emb_dim):
                raise ValueError(f"pretrained phải có shape {(n_nodes, emb_dim)}")
            with torch.no_grad():
                self.embedding.weight[1:].copy_(pretrained)
        self.dropout = nn.Dropout(dropout)

        # Bi-GRU: GRU xuôi và GRU ngược, ghép trạng thái ẩn -> 2·gru_hidden.
        self.gru = nn.GRU(emb_dim, gru_hidden, batch_first=True, bidirectional=True)

        # Bước 3: attention. λ = softmax(step_logits) trên T vị trí (khởi tạo đều),
        # p_geo = sigmoid(geo_logit) (khởi tạo 0.5).
        self.step_logits = nn.Parameter(torch.zeros(T))
        self.geo_logit = nn.Parameter(torch.zeros(()))

        # Bước 4: MLP, tầng cuối tuyến tính.
        # Mở rộng so với bài (tuỳ chọn, mặc định tắt): nối log2(sz + 1) vào đầu vào MLP.
        self.size_feature = size_feature
        layers, d = [], self.hidden_dim + (1 if size_feature else 0)
        for h in mlp_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    # ------------------------------------------------------------- attention
    @property
    def p_geo(self) -> torch.Tensor:
        return torch.sigmoid(self.geo_logit)

    @property
    def step_attention(self) -> torch.Tensor:
        """λ_1..λ_T, tổng bằng 1, dùng chung cho mọi cascade."""
        return torch.softmax(self.step_logits, dim=0)

    def sequence_attention(self, sizes: torch.Tensor) -> torch.Tensor:
        """Trọng số (N, K) của từng chuỗi: (1 − a_c)^{k // B} · a_c."""
        expo = size_bucket(sizes).to(self.geo_logit.device, self.geo_logit.dtype)  # (N,)
        # a_c = p_geo^e tính trong không gian log cho ổn định; kẹp để log1p(-a) hữu hạn.
        log_p = nn.functional.logsigmoid(self.geo_logit)
        a_c = torch.exp(expo * log_p).clamp(max=1.0 - 1e-6)                    # (N,)
        group = torch.arange(self.K, device=a_c.device, dtype=a_c.dtype) // self.B  # (K,)
        return torch.exp(group[None, :] * torch.log1p(-a_c)[:, None]) * a_c[:, None]

    # --------------------------------------------------------------- forward
    def _encode_flat(self, flat: torch.Tensor, T: int) -> torch.Tensor:
        lengths = (flat != PAD).sum(dim=1)
        if int(lengths.max().item()) == 0:
            return torch.zeros(
                (flat.shape[0], T, self.hidden_dim),
                dtype=self.embedding.weight.dtype,
                device=flat.device,
            )
        x = self.dropout(self.embedding(flat))                      # (M, T, H)
        # pack_padded_sequence cần độ dài >= 1; chuỗi rỗng được che lại sau.
        packed = pack_padded_sequence(
            x, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        mask = (flat != PAD).unsqueeze(-1).to(out.dtype)
        return out * mask

    def encode_sequences(self, walks: torch.Tensor) -> torch.Tensor:
        """h_i^k: (N, K, T) mã nút -> (N, K, T, 2·gru_hidden); vị trí PAD = 0."""
        N, K, T = walks.shape
        flat = walks.reshape(N * K, T)
        if flat.shape[0] == 0:
            return torch.zeros(
                (N, K, T, self.hidden_dim),
                dtype=self.embedding.weight.dtype,
                device=walks.device,
            )
        # Khi không có dropout ngẫu nhiên, chỉ chạy Bi-GRU trên các chuỗi duy nhất
        # để tăng tốc trên CPU mà giữ nguyên kết quả và gradient.
        if not (self.training and self.dropout.p > 0.0):
            unique_walks, inverse = torch.unique(flat, dim=0, return_inverse=True)
            encoded_unique = self._encode_flat(unique_walks, T)
            return encoded_unique[inverse].reshape(N, K, T, self.hidden_dim)
        return self._encode_flat(flat, T).reshape(N, K, T, self.hidden_dim)

    def graph_representation(self, walks: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
        """h(g_c) theo công thức (4): (N, 2·gru_hidden)."""
        self._check_input(walks, sizes)
        h = self.encode_sequences(walks)                             # (N, K, T, D)
        w = self.sequence_attention(sizes)[:, :, None] * self.step_attention[None, None, :]
        return (w.unsqueeze(-1) * h).sum(dim=(1, 2))

    def forward(self, walks: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
        """Dự đoán f(g_c) ≈ log2(Δs + 1), shape (N,).

        walks : LongTensor (N, K, T) từ `walks_to_tensor`.
        sizes : số nút của mỗi cascade tại t, shape (N,).
        """
        h = self.graph_representation(walks, sizes)
        if self.size_feature:
            extra = (size_bucket(sizes) / 4.0).to(h.device, h.dtype).unsqueeze(-1)
            h = torch.cat([h, extra], dim=-1)
        return self.mlp(h).squeeze(-1)

    def _check_input(self, walks: torch.Tensor, sizes: torch.Tensor) -> None:
        if walks.dim() != 3 or walks.shape[1:] != (self.K, self.T):
            raise ValueError(f"walks phải có shape (N, {self.K}, {self.T}), nhận {tuple(walks.shape)}")
        if torch.as_tensor(sizes).shape != walks.shape[:1]:
            raise ValueError("sizes phải có shape (N,)")
        if walks.min() < 0 or walks.max() > self.n_nodes:
            raise ValueError("mã trong walks phải nằm trong [0, n_nodes] (0 là PAD)")


# --------------------------------------------------------------------- demo
def make_fake_batch(n: int = 20, n_nodes: int = 100, K: int = DEFAULT_K, T: int = DEFAULT_T, seed: int = 0):
    """Sinh n cascade giả: chuỗi ngẫu nhiên độ dài 1..T, kích thước và nhãn ngẫu nhiên."""
    g = torch.Generator().manual_seed(seed)
    walks = torch.randint(1, n_nodes + 1, (n, K, T), generator=g)
    lengths = torch.randint(1, T + 1, (n, K), generator=g)
    walks[torch.arange(T)[None, None, :] >= lengths[..., None]] = PAD
    sizes = torch.randint(1, 60, (n,), generator=g)
    y = torch.log2(torch.randint(0, 50, (n,), generator=g).float() + 1)
    return walks, sizes, y


def overfit(n: int = 20, steps: int = 300, K: int = DEFAULT_K, lr: float = 1e-2, seed: int = 0, verbose: bool = True):
    """Huấn luyện trên n mẫu giả tới khi thuộc lòng; trả về (MSE đầu, MSE cuối)."""
    torch.manual_seed(seed)
    n_nodes = 100
    walks, sizes, y = make_fake_batch(n, n_nodes, K=K, seed=seed)
    model = DeepCas(n_nodes, K=K)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    first = None
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(walks, sizes), y)
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
        if verbose and (step == 1 or step % 50 == 0):
            print(f"step {step:4d}  MSE {loss.item():.5f}  p_geo {model.p_geo.item():.3f}")
    with torch.no_grad():
        final = nn.functional.mse_loss(model(walks, sizes), y).item()
    return first, final


if __name__ == "__main__":
    configure_utf8_stdio()
    m = DeepCas(n_nodes=100)
    w, s, _ = make_fake_batch(4, 100)
    print("walks", tuple(w.shape), "-> h(g_c)", tuple(m.graph_representation(w, s).shape),
          "-> f(g_c)", tuple(m(w, s).shape))
    print(f"số tham số: {sum(p.numel() for p in m.parameters()):,}")
    first, final = overfit()
    print(f"Overfit 20 mẫu giả (K=200, T=10): MSE {first:.4f} -> {final:.6f}")
