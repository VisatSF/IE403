"""Kiểm thử deepcas_model.py: hình dạng, công thức (4), đệm, gradient, overfit.

Chạy:  pytest -q test_deepcas_model.py
"""

import math

import networkx as nx
import pytest
import torch

from deepcas_model import PAD, DeepCas, make_fake_batch, overfit, size_bucket, walks_to_tensor
from deepcas_walk import configure_utf8_stdio, sample_walks

N_NODES = 30


@pytest.fixture
def small():
    torch.manual_seed(0)
    return DeepCas(N_NODES, emb_dim=8, gru_hidden=4, K=12, T=5, B=5, mlp_dims=(8,))


# ------------------------------------------------------------------ hình dạng
def test_output_shapes(small):
    walks, sizes, _ = make_fake_batch(3, N_NODES, K=12, T=5)
    h = small.encode_sequences(walks)
    assert h.shape == (3, 12, 5, 8)                      # h_i^k: 2·gru_hidden
    assert small.graph_representation(walks, sizes).shape == (3, 8)
    assert small(walks, sizes).shape == (3,)


def test_default_hyperparameters_match_paper():
    m = DeepCas(10)
    assert (m.K, m.T, m.B) == (200, 10, 5)
    assert m.embedding.embedding_dim == 50 and m.hidden_dim == 64
    walks, sizes, _ = make_fake_batch(2, 10)
    assert m(walks, sizes).shape == (2,)


def test_rejects_wrong_shape(small):
    with pytest.raises(ValueError):
        small(torch.ones(2, 12, 6, dtype=torch.long), torch.tensor([1, 2]))
    with pytest.raises(ValueError):
        small(torch.full((1, 12, 5), N_NODES + 1), torch.tensor([3]))


# ---------------------------------------------------------- công thức (4)
def test_size_bucket():
    assert size_bucket(torch.tensor([0, 1, 2, 3, 7, 8])).tolist() == [0, 1, 1, 2, 3, 3]


def test_step_attention_is_multinomial(small):
    lam = small.step_attention
    assert lam.shape == (5,) and math.isclose(lam.sum().item(), 1.0, rel_tol=1e-6)
    assert (lam > 0).all()


def test_sequence_attention_is_geometric_over_minibatches(small):
    with torch.no_grad():
        small.geo_logit.fill_(math.log(0.8 / 0.2))       # p_geo = 0.8
    sizes = torch.tensor([1, 6])                          # e = 1 và e = 2
    w = small.sequence_attention(sizes)
    assert w.shape == (2, 12)
    for row, e in zip(w, [1, 2]):
        a = 0.8 ** e
        expected = [(1 - a) ** (k // 5) * a for k in range(12)]
        assert torch.allclose(row, torch.tensor(expected, dtype=row.dtype), atol=1e-6)
        # cùng một nhóm B = 5 chuỗi thì cùng trọng số
        assert torch.allclose(row[:5], row[0].expand(5))
    # cascade lớn hơn -> a_c nhỏ hơn -> trọng số trải ra nhiều nhóm hơn
    assert w[1, 0] < w[0, 0] and w[1, 10] > w[0, 10]


def test_graph_representation_matches_formula(small):
    walks, sizes, _ = make_fake_batch(2, N_NODES, K=12, T=5, seed=3)
    h = small.encode_sequences(walks)
    w_seq, lam = small.sequence_attention(sizes), small.step_attention
    expected = torch.zeros(2, 8)
    for n in range(2):
        for k in range(12):
            for i in range(5):
                expected[n] += w_seq[n, k] * lam[i] * h[n, k, i]
    assert torch.allclose(small.graph_representation(walks, sizes), expected, atol=1e-6)


# ------------------------------------------------------------------- đệm
def test_padding_positions_are_zero_and_ignored(small):
    walks = torch.full((1, 12, 5), PAD, dtype=torch.long)
    walks[0, 0, :2] = torch.tensor([3, 4])
    h = small.encode_sequences(walks)
    assert torch.count_nonzero(h[0, 0, 2:]) == 0 and torch.count_nonzero(h[0, 1:]) == 0
    # GRU ngược phải bắt đầu ở nút thật cuối cùng, không phải ở PAD:
    # kết quả của chuỗi [3, 4] không đổi khi T dài hơn.
    longer = DeepCas(N_NODES, emb_dim=8, gru_hidden=4, K=12, T=9, B=5, mlp_dims=(8,))
    longer.load_state_dict({k: (v if k != "step_logits" else torch.zeros(9))
                            for k, v in small.state_dict().items()})
    w9 = torch.full((1, 12, 9), PAD, dtype=torch.long)
    w9[0, 0, :2] = torch.tensor([3, 4])
    assert torch.allclose(longer.encode_sequences(w9)[0, 0, :2], h[0, 0, :2], atol=1e-6)


def test_walks_to_tensor_shifts_ids_and_pads():
    t = walks_to_tensor([[[0, 5], [7]], [[2, 2, 2]]], K=3, T=2)
    assert t.tolist() == [[[1, 6], [8, 0], [0, 0]], [[3, 3], [0, 0], [0, 0]]]
    with pytest.raises(ValueError):
        walks_to_tensor([[[0, -1]]], K=1, T=2)


def test_pipeline_from_random_walk_sampler():
    cascade = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)])
    walks = [sample_walks(cascade, K=12, T=5, seed=s) for s in range(2)]
    x = walks_to_tensor(walks, K=12, T=5)
    m = DeepCas(4, emb_dim=8, gru_hidden=4, K=12, T=5)
    sizes = torch.tensor([cascade.number_of_nodes()] * 2)
    assert m(x, sizes).shape == (2,)


# -------------------------------------------------------------- huấn luyện
def test_all_parameters_receive_gradient(small):
    walks, sizes, y = make_fake_batch(4, N_NODES, K=12, T=5)
    torch.nn.functional.mse_loss(small(walks, sizes), y).backward()
    for name, p in small.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
    assert torch.count_nonzero(small.embedding.weight.grad[PAD]) == 0  # PAD không học


def test_pretrained_embedding():
    pre = torch.randn(N_NODES, 8)
    m = DeepCas(N_NODES, emb_dim=8, gru_hidden=4, K=12, T=5, pretrained=pre)
    assert torch.equal(m.embedding.weight[1:], pre)
    assert torch.count_nonzero(m.embedding.weight[0]) == 0


def test_overfit_20_fake_samples():
    # K nhỏ để test chạy nhanh; bản K = 200 chạy bằng `python deepcas_model.py`.
    first, final = overfit(n=20, steps=300, K=20, verbose=False)
    assert final < 0.01 and final < first / 100


def test_unique_encode_matches_direct_encode_and_grads():
    torch.manual_seed(7)
    m_uniq = DeepCas(N_NODES, emb_dim=8, gru_hidden=4, K=12, T=5, B=5, mlp_dims=(8,))
    m_direct = DeepCas(N_NODES, emb_dim=8, gru_hidden=4, K=12, T=5, B=5, mlp_dims=(8,))
    m_direct.load_state_dict(m_uniq.state_dict())

    # Batch chứa nhiều chuỗi trùng lặp và cả dòng toàn PAD
    walks = torch.zeros((3, 12, 5), dtype=torch.long)
    walks[0, :, 0] = 2
    walks[1, :6, :2] = torch.tensor([3, 4])
    walks[1, 6:, :2] = torch.tensor([3, 4])
    walks[2, 0, :3] = torch.tensor([5, 6, 7])
    sizes = torch.tensor([1, 2, 4])
    y = torch.tensor([0.0, 1.0, 2.0])

    pred_uniq = m_uniq(walks, sizes)
    flat = walks.reshape(-1, 5)
    h_direct = m_direct._encode_flat(flat, 5).reshape(3, 12, 5, 8)
    w = m_direct.sequence_attention(sizes)[:, :, None] * m_direct.step_attention[None, None, :]
    pred_direct = m_direct.mlp((w.unsqueeze(-1) * h_direct).sum(dim=(1, 2))).squeeze(-1)

    assert torch.allclose(pred_uniq, pred_direct, atol=1e-6)
    torch.nn.functional.mse_loss(pred_uniq, y).backward()
    torch.nn.functional.mse_loss(pred_direct, y).backward()
    for (n1, p1), (_, p2) in zip(m_uniq.named_parameters(), m_direct.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6), n1


def test_configure_utf8_stdio_handles_cp1252(monkeypatch):
    import io

    raw = io.BytesIO()
    wrapper = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr("sys.stdout", wrapper)
    configure_utf8_stdio()
    print("Tiếng Việt: đồ thị, chuỗi, mất mát Δs")
    wrapper.flush()
    assert "Tiếng Việt: đồ thị, chuỗi, mất mát Δs" in raw.getvalue().decode("utf-8")


def test_size_feature_changes_input_and_trains():
    """Tuỳ chọn size_feature nối log2(sz+1) vào MLP; mặc định tắt không đổi số tham số đầu MLP."""
    base = DeepCas(N_NODES, emb_dim=8, gru_hidden=4, K=12, T=5, B=5, mlp_dims=(8,))
    ext = DeepCas(N_NODES, emb_dim=8, gru_hidden=4, K=12, T=5, B=5, mlp_dims=(8,), size_feature=True)
    assert ext.mlp[0].in_features == base.mlp[0].in_features + 1
    walks = torch.randint(1, N_NODES + 1, (3, 12, 5))
    out = ext(walks, torch.tensor([1, 10, 100]))
    assert out.shape == (3,)
    # hai cascade giống hệt nhau nhưng kích thước khác nhau phải cho dự đoán khác nhau
    w = walks[:1].repeat(2, 1, 1)
    p = ext(w, torch.tensor([2, 200]))
    assert not torch.allclose(p[0], p[1])
    out.sum().backward()
    assert ext.mlp[0].weight.grad is not None
