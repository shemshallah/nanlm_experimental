import pytest
import torch
import torch.nn.functional as F

from binarylm.sscf_lattice import (
    CausalDeltaMemory,
    CausalMultiScaleConv,
    LatticeConfig,
    LexicalDeltaLattice,
    lexical_stream_ids,
)


def tiny_config(**overrides):
    values = dict(
        hidden=24,
        layers=2,
        heads=3,
        head_dim=8,
        lex_dim=6,
        lex_table_size=64,
        max_word_len=8,
        kernel=3,
        dilations=(1, 2),
        chunk=4,
    )
    values.update(overrides)
    return LatticeConfig(**values)


def test_lexical_stream_hashes_and_delimiter_reset():
    text = b"ab c1-"
    x = torch.tensor([list(text)], dtype=torch.long)
    table = 1024
    mask = table - 1
    curr, prev, length, state = lexical_stream_ids(
        x, table_size=table, max_word_len=8
    )
    ha = (ord("a") + 1) & mask
    hab = (ha * 257 + ord("b") + 1) & mask
    hc = (ord("c") + 1) & mask
    hc1 = (hc * 257 + ord("1") + 1) & mask
    assert curr[0].tolist() == [ha, hab, 0, hc, hc1, 0]
    assert prev[0].tolist() == [0, 0, hab, hab, hab, hc1]
    assert length[0].tolist() == [1, 2, 0, 1, 2, 0]
    assert int(state[0]) == 0 and int(state[1]) == hc1 and int(state[2]) == 0


def test_lexical_stream_chunking_and_causality():
    x = torch.tensor([list(b"alpha beta gamma")], dtype=torch.long)
    c_full, p_full, l_full, _ = lexical_stream_ids(
        x, table_size=256, max_word_len=16
    )
    state = None
    cs, ps, ls = [], [], []
    for chunk in (x[:, :3], x[:, 3:9], x[:, 9:]):
        c, p, l, state = lexical_stream_ids(
            chunk, state=state, table_size=256, max_word_len=16
        )
        cs.append(c)
        ps.append(p)
        ls.append(l)
    assert torch.equal(c_full, torch.cat(cs, 1))
    assert torch.equal(p_full, torch.cat(ps, 1))
    assert torch.equal(l_full, torch.cat(ls, 1))

    changed = x.clone()
    changed[:, 10] = ord("Z")
    c2, p2, l2, _ = lexical_stream_ids(
        changed, table_size=256, max_word_len=16
    )
    assert torch.equal(c_full[:, :10], c2[:, :10])
    assert torch.equal(p_full[:, :10], p2[:, :10])
    assert torch.equal(l_full[:, :10], l2[:, :10])

    empty = torch.empty((2, 0), dtype=torch.long)
    ec, ep, el, est = lexical_stream_ids(empty, table_size=256)
    assert ec.shape == ep.shape == el.shape == (2, 0)
    assert all(torch.equal(v, torch.zeros(2, dtype=torch.long)) for v in est)


def test_conv_streaming_parity():
    torch.manual_seed(0)
    conv = CausalMultiScaleConv(8, 3, (1, 2)).eval()
    x = torch.randn(2, 11, 8)
    with torch.no_grad():
        full, hist = conv(x)
        state = None
        pieces = []
        for a, b in ((0, 3), (3, 8), (8, 11)):
            y, state = conv(x[:, a:b], state)
            pieces.append(y)
    assert torch.allclose(full, torch.cat(pieces, 1), atol=1e-6, rtol=1e-5)
    assert hist.shape == state.shape == (2, conv.max_ctx, 8)


def test_delta_memory_streaming_matches_canonical_recurrence():
    torch.manual_seed(1)
    layer = CausalDeltaMemory(24, 3, 8, chunk=4).eval()
    x = torch.randn(2, 11, 24)
    with torch.no_grad():
        full, full_state = layer(x)
        state = None
        pieces = []
        for a, b in ((0, 5), (5, 9), (9, 11)):
            y, state = layer(x[:, a:b], state)
            pieces.append(y)
    assert torch.allclose(full, torch.cat(pieces, 1), atol=3e-5, rtol=2e-4)
    assert torch.allclose(full_state, state, atol=1e-5, rtol=1e-4)
    assert full.shape == (2, 11, 24) and torch.isfinite(full).all()


def test_strict_causality_and_lexical_dependence():
    torch.manual_seed(2)
    cfg = tiny_config()
    model = LexicalDeltaLattice(cfg).eval()
    x = torch.randint(0, 256, (2, 19), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        logits, _ = model(x)
        changed = x.clone()
        changed[:, 11] = (changed[:, 11] + 17) % 256
        logits_changed, _ = model(changed)
    # Outputs before the changed observed byte cannot depend on it.  The
    # chunked delta rule is algebraically triangular; float matmul round-off
    # is allowed at machine tolerance, but no future byte influences them.
    assert torch.allclose(logits[:, :11], logits_changed[:, :11], atol=2e-6, rtol=2e-5)
    assert not torch.equal(logits[:, 11:], logits_changed[:, 11:])
    # Changing only the lexical identity of a future word cannot affect earlier
    # logits either; changing current bytes must affect at least one later logit.
    x_same = torch.full((1, 12), ord("a"), dtype=torch.long)
    x_same[0, 6:] = torch.tensor([ord(c) for c in "bcdefg"], dtype=torch.long)
    y = x_same.clone()
    y[0, 9:] = torch.tensor([ord(c) for c in "ZZZ"], dtype=torch.long)
    with torch.no_grad():
        z1, _ = model(x_same)
        z2, _ = model(y)
    assert torch.allclose(z1[:, :9], z2[:, :9], atol=2e-6, rtol=2e-5)
    assert not torch.equal(z1[:, 9:], z2[:, 9:])


def test_full_forward_matches_chunked_streaming_state():
    torch.manual_seed(4)
    cfg = tiny_config()
    model = LexicalDeltaLattice(cfg).eval()
    x = torch.randint(0, 256, (2, 18), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        full, full_state = model(x)
        state = None
        pieces = []
        for a, b in ((0, 5), (5, 11), (11, 18)):
            y, state = model(x[:, a:b], state)
            pieces.append(y)
    assert torch.allclose(full, torch.cat(pieces, 1), atol=8e-5, rtol=4e-4)
    assert len(full_state) == len(state) == 3
    assert torch.equal(full_state[0][0], state[0][0])
    assert torch.equal(full_state[0][1], state[0][1])


def test_gradients_flow_and_parameters_update():
    torch.manual_seed(6)
    model = LexicalDeltaLattice(tiny_config()).train()
    x = torch.randint(0, 256, (2, 13), generator=torch.Generator().manual_seed(7))
    y = torch.randint(0, 256, (2, 13), generator=torch.Generator().manual_seed(8))
    logits, _ = model(x)
    assert logits.shape == (2, 13, 256) and torch.isfinite(logits).all()
    loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
    loss.backward()
    grads = []
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        grads.append(param.grad.detach().clone())
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert model.param_count() > 0


def test_config_validation_and_deterministic_forward():
    with pytest.raises(ValueError):
        LexicalDeltaLattice(LatticeConfig(lex_table_size=63))
    with pytest.raises(ValueError):
        LexicalDeltaLattice(LatticeConfig(hidden=0))
    with pytest.raises(ValueError):
        lexical_stream_ids(torch.zeros((1, 2), dtype=torch.long), table_size=63)
    torch.manual_seed(9)
    model = LexicalDeltaLattice(tiny_config()).eval()
    x = torch.randint(0, 256, (1, 7), generator=torch.Generator().manual_seed(10))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x)
    assert torch.equal(a, b)


def test_zero_and_single_byte_forward_shapes():
    model = LexicalDeltaLattice(tiny_config()).eval()
    with torch.no_grad():
        logits, state = model(torch.empty((2, 0), dtype=torch.long))
        assert logits.shape == (2, 0, 256)
        assert len(state) == 3
        logits1, state1 = model(torch.tensor([[65], [66]], dtype=torch.long))
        assert logits1.shape == (2, 1, 256) and torch.isfinite(logits1).all()
        logits2, _ = model(torch.tensor([[67], [68]], dtype=torch.long), (
            state1[0], state1[1], state1[2]
        ))
        assert logits2.shape == (2, 1, 256) and torch.isfinite(logits2).all()
