import numpy as np
import torch

from binarylm.sscf_v7 import (
    StreamingSubwordTokenizer,
    TokenizerFusionHead,
    default_v7_head_config,
)


def test_streaming_tokenizer_is_causal_and_bit_exact_on_prefix():
    vocab = [bytes([b]) for b in range(256)] + [b"th", b"the", b"he", b"hello", b"there"]
    tok = StreamingSubwordTokenizer(vocab, partial_buckets=64, max_pending_len=8)
    seg = np.frombuffer(b"hello there world", dtype=np.uint8)[None, :].copy()
    f = tok.encode_features(seg)
    # mutating any future byte must not alter earlier features
    for pos in [5, 11, len(seg[0]) - 1]:
        seg2 = seg.copy()
        seg2[0, pos] ^= 0x5A
        f2 = tok.encode_features(seg2)
        if pos > 0:
            for k in f:
                assert np.array_equal(f[k][:, :pos], f2[k][:, :pos]), (k, pos)
    # framing alignment: position i predicts seg[:, i+1]
    assert f["prev_byte"].shape == (1, seg.shape[1] - 1)
    assert f["prev_byte"][0, 0] == seg[0, 0]
    assert int(f["partial_len"][0, 4]) == 0  # after "hello" finalized
    assert int(f["last_tok1"][0, 4]) > 0


def test_v7_head_causal_within_byte_prefix_mask():
    torch.manual_seed(3)
    cfg = default_v7_head_config(3)
    cfg.update(d_model=32, n_layers=1, n_heads=4, ffn=64, subword_vocab_size=64,
               partial_buckets=32, gate_hidden=32)
    head = TokenizerFusionHead(cfg).eval()
    B, L, E = 2, 5, 3
    experts = torch.randn(B, E, L, 8)
    feats = {k: torch.randint(0, 16, (B, L)) for k in
             ("prev_byte", "partial_id", "partial_len", "last_tok1", "last_tok2")}
    with torch.no_grad():
        base = head(experts, feats)
        # changing expert logits for future bits must not affect earlier bits
        for b in range(8):
            e2 = experts.clone()
            e2[..., b:] += 2.5
            out = head(e2, feats)
            assert torch.allclose(base[..., :b], out[..., :b], atol=1e-5), b
        # changing a future context position must not affect earlier positions
        feats2 = {k: v.clone() for k, v in feats.items()}
        feats2["prev_byte"][:, -1] = (feats2["prev_byte"][:, -1] + 3) % 16
        out2 = head(experts, feats2)
        assert torch.allclose(base[:, :-1], out2[:, :-1], atol=1e-5)


def test_v7_param_budget():
    for n_exp in (3, 4):
        head = TokenizerFusionHead(default_v7_head_config(n_exp))
        total = head.param_count() + 168_862_668 + 351_286_528
        assert total <= 570_927_620
        assert head.param_count() > 50_000_000
