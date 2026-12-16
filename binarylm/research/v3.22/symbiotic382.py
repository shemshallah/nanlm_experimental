"""v3.82: relational expert interaction controller.

Keeps the v3.78 incumbent as an exact zero-correction fallback. Unlike v3.81's
independent per-source encoder, this controller contextualizes each expert
against the complete source set, then learns bounded first-order and pairwise
interaction corrections. It consumes the same causal v3.81 calibration rows.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _odds(law):
    return (law[..., 1] - law[..., 0]).float().clamp(-20.0, 20.0)


class RelationalFusion(nn.Module):
    def __init__(self, candidate_sources, width=192, embedding=24,
                 fast_decay=0.80, slow_decay=0.98, pair_rank=32):
        super().__init__()
        if candidate_sources < 2 or width < 64 or width % 4:
            raise ValueError("invalid relational fusion dimensions")
        if not 0 < fast_decay < slow_decay < 1:
            raise ValueError("invalid reliability decay")
        self.sources = int(candidate_sources) + 1
        self.fast_decay, self.slow_decay = float(fast_decay), float(slow_decay)
        self.embedding = nn.Embedding(self.sources, embedding)
        self.input = nn.Sequential(
            nn.Linear(10 + embedding, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        # Three learned context transformations: fuse each expert with the
        # pooled ensemble, then refine the shared representation twice.
        self.context = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.score = nn.Linear(width, 1)
        self.coefficient = nn.Linear(width, 1)
        # Explicit 32 -> 16 bottleneck before the scalar pair interaction.
        self.pair = nn.Sequential(
            nn.Linear(width * 2 + 3, 32), nn.SiLU(),
            nn.Linear(32, 16), nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.pair_scale = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.score.weight); nn.init.zeros_(self.score.bias)
        nn.init.zeros_(self.coefficient.weight); nn.init.zeros_(self.coefficient.bias)
        nn.init.normal_(self.pair[-1].weight, mean=0.0, std=0.01); nn.init.zeros_(self.pair[-1].bias)

    def initial_state(self, batch, device):
        return {
            "global": torch.zeros(batch, self.sources, 2, device=device),
            "context": torch.zeros(batch, 256, self.sources, 2, device=device),
            "counts": torch.zeros(batch, 256, device=device),
            "code": torch.zeros(batch, dtype=torch.long, device=device),
        }

    def forward(self, anchor, candidates, support, targets=None, state=None,
                trusted=True, return_diagnostics=False):
        b, t = anchor.shape[:2]
        if anchor.shape != (b, t, 2) or candidates.shape != (b, t, self.sources - 1, 2):
            raise ValueError("relational source law shape mismatch")
        if support.shape != candidates.shape[:-1]:
            raise ValueError("relational support shape mismatch")
        if targets is not None and targets.shape != (b, t):
            raise ValueError("relational target shape mismatch")
        if state is None:
            state = self.initial_state(b, anchor.device)
        gs = state["global"].to(anchor.device).clone()
        cs = state["context"].to(anchor.device).clone()
        counts = state["counts"].to(anchor.device).clone()
        code = state["code"].to(anchor.device).clone()
        batch = torch.arange(b, device=anchor.device)
        ao = _odds(anchor)
        co = _odds(candidates)
        odds = torch.cat((ao.unsqueeze(-1), co), -1)
        sup = torch.cat((torch.zeros_like(support[..., :1]), support.float()), -1)
        ids = torch.arange(self.sources, device=anchor.device)
        emb = self.embedding(ids)[None].expand(b, -1, -1)
        outputs, attentions, coefficients, pair_terms = [], [], [], []
        for i in range(t):
            local = cs[batch, code]
            count = counts[batch, code]
            delta = odds[:, i] - ao[:, i, None]
            gtrust = torch.sigmoid((.65 * gs[..., 0] + .35 * gs[..., 1]) / .25)
            ltrust = torch.sigmoid((.65 * local[..., 0] + .35 * local[..., 1]) / .25)
            conf = count[:, None] / (count[:, None] + 4.0)
            trust = gtrust * (.5 + .5 * conf * ltrust)
            support_conf = sup[:, i] / (sup[:, i] + 2.0)
            trust = trust * (.25 + .75 * support_conf)
            trust[:, 0] = 1.0
            features = torch.stack((
                odds[:, i] / 8, ao[:, i, None].expand(-1, self.sources) / 8,
                delta / 8, delta.abs() / 8, torch.log1p(sup[:, i]) / 8,
                gs[..., 0], gs[..., 1], local[..., 0], local[..., 1],
                torch.log1p(count[:, None].expand(-1, self.sources)) / 8,
            ), -1)
            h = self.input(torch.cat((features, emb), -1))
            cross, _ = self.cross(h, h, h, need_weights=False)
            h = self.cross_norm(h + cross)
            pooled = (h * torch.softmax(-delta.abs(), -1)[..., None]).sum(1, keepdim=True)
            h = self.context(torch.cat((h, pooled.expand_as(h)), -1))
            scores = self.score(h).squeeze(-1) + torch.log(trust.clamp_min(1e-6))
            attn = torch.softmax(scores, -1)
            coeff = .35 * torch.tanh(self.coefficient(h).squeeze(-1)) * trust
            first = (attn * coeff * delta).sum(-1)
            # Pair interactions are symmetric in evidence but retain ordered
            # source embeddings through h_i/h_j; no target enters this path.
            ij = torch.triu_indices(self.sources, self.sources, offset=1, device=anchor.device)
            j, k = ij[0], ij[1]
            rel = torch.stack((delta[:, j] * delta[:, k] / 64,
                               (delta[:, j] - delta[:, k]).abs() / 8,
                               (delta[:, j] * delta[:, k] > 0).float()), -1)
            pair_input = torch.cat((h[:, j], h[:, k], rel), -1)
            pair_raw = self.pair(pair_input).squeeze(-1)
            pair_weight = attn[:, j] * attn[:, k] * trust[:, j] * trust[:, k]
            pair = (pair_raw * pair_weight).sum(-1)
            correction = (first + .25 * torch.tanh(self.pair_scale) * pair).clamp(-3.0, 3.0)
            logit = ao[:, i] + correction
            outputs.append(torch.stack((torch.zeros_like(logit), logit), -1).log_softmax(-1))
            attentions.append(attn); coefficients.append(coeff); pair_terms.append(pair)
            if trusted and targets is not None:
                y = targets[:, i].long()
                sign = (2.0 * y.float() - 1.0)[:, None]
                base_lp = F.logsigmoid(sign[:, 0] * ao[:, i])
                source_lp = F.logsigmoid(sign * odds[:, i])
                improvement = (source_lp - base_lp[:, None]).clamp(-4, 4)
                fast = self.fast_decay * gs[..., 0] + (1-self.fast_decay) * improvement
                slow = self.slow_decay * gs[..., 1] + (1-self.slow_decay) * improvement
                gs = torch.stack((fast, slow), -1)
                lf = self.fast_decay * local[..., 0] + (1-self.fast_decay) * improvement
                ls = self.slow_decay * local[..., 1] + (1-self.slow_decay) * improvement
                cs[batch, code] = torch.stack((lf, ls), -1)
                counts[batch, code] += 1
                code = ((code << 1) | y) & 255
        out = torch.stack(outputs, 1)
        attn = torch.stack(attentions, 1)
        coeff = torch.stack(coefficients, 1)
        pairs = torch.stack(pair_terms, 1)
        next_state = {"global": gs, "context": cs, "counts": counts, "code": code}
        if return_diagnostics:
            return out, next_state, attn, coeff, pairs
        return out, next_state



@torch.no_grad()
def pairwise_oracle_diagnostics(rows, mixtures=(0.25, 0.5, 0.75)):
    """Non-deployable upper bound for pairwise source mixtures.

    Targets select the best pair and mixture independently at each position.
    This measures whether expert combinations contain headroom beyond the
    best single source; it is strictly a diagnostic, never an inference path.
    """
    anchor, candidates, support, targets = rows
    laws = torch.cat((anchor.unsqueeze(-2), candidates), dim=-2).float()
    odds = _odds(laws)
    y = targets.long()
    sign = 2.0 * y.float() - 1.0
    anchor_lp = F.logsigmoid(sign * odds[..., 0])
    best = anchor_lp.clone()
    best_pair = torch.full_like(y, -1)
    best_mix = torch.zeros_like(y, dtype=torch.float32)
    pair_count = 0
    for j in range(odds.shape[-1]):
        for k in range(j + 1, odds.shape[-1]):
            for alpha in mixtures:
                mixed = alpha * odds[..., j] + (1.0-alpha) * odds[..., k]
                lp = F.logsigmoid(sign * mixed)
                take = lp > best
                best = torch.where(take, lp, best)
                best_pair = torch.where(take, torch.full_like(best_pair, j * odds.shape[-1] + k), best_pair)
                best_mix = torch.where(take, torch.full_like(best_mix, float(alpha)), best_mix)
                pair_count += 1
    gain = (best - anchor_lp) * (8.0 / 0.6931471805599453)
    return {
        "pair_candidates_evaluated": pair_count,
        "oracle_pair_gain_bpb": float(gain.mean()),
        "fraction_pair_beats_anchor": float((best > anchor_lp).float().mean()),
        "fraction_no_pair_beats_anchor": float((best <= anchor_lp).float().mean()),
        "mean_selected_mixture": float(best_mix[best_pair >= 0].mean()) if bool((best_pair >= 0).any()) else 0.0,
    }


def fit_relational(rows, steps=1600, lr=0.00035, seed=38201,
                   unroll=128, warmup=256, device="cpu", teacher_weight=.01):
    if steps <= 0 or unroll <= 0 or warmup < 0:
        raise ValueError("invalid relational optimization schedule")
    device = torch.device(device)
    anchor, candidates, support, targets = (v.to(device) for v in rows)
    if anchor.shape[0] != 1 or anchor.shape[1] <= unroll:
        raise ValueError("need one contiguous calibration sequence longer than unroll")
    if candidates.shape[:2] != targets.shape or support.shape != candidates.shape[:-1]:
        raise ValueError("relational calibration shape mismatch")
    torch.manual_seed(seed)
    model = RelationalFusion(candidates.shape[-2]).to(device).train()
    initial = torch.cat([p.detach().reshape(-1).clone() for p in model.parameters()])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.005)
    rng = torch.Generator().manual_seed(seed + 1)
    train_n = int(anchor.shape[1] * .8)
    if train_n <= unroll + warmup or anchor.shape[1] - train_n < 128:
        raise ValueError("calibration needs train and chronological holdout spans")
    first = last = None
    for step in range(steps):
        start = int(torch.randint(0, train_n-unroll, (1,), generator=rng))
        warm_start = max(0, start-warmup)
        state = None
        if start > warm_start:
            with torch.no_grad():
                _, state = model(anchor[:, warm_start:start], candidates[:, warm_start:start],
                                 support[:, warm_start:start], targets[:, warm_start:start])
        pred, _, attn, coeff, pairs = model(
            anchor[:, start:start+unroll], candidates[:, start:start+unroll],
            support[:, start:start+unroll], targets[:, start:start+unroll],
            state, return_diagnostics=True)
        y = targets[:, start:start+unroll].long()
        nll = F.nll_loss(pred.reshape(-1, 2), y.reshape(-1))
        all_laws = torch.cat((anchor[:, start:start+unroll, None, :],
                              candidates[:, start:start+unroll]), -2)
        oracle_lp = all_laws.gather(-1, y[:, :, None, None].expand(-1,-1,all_laws.shape[-2],1)).squeeze(-1)
        teacher = torch.softmax((oracle_lp-oracle_lp[..., :1])/.65, -1).detach()
        kl = (teacher * (teacher.clamp_min(1e-8).log()-attn.clamp_min(1e-8).log())).sum(-1).mean()
        # Penalize gratuitous intervention; pair path must earn its magnitude.
        correction = (_odds(pred)-_odds(anchor[:, start:start+unroll]))
        sparsity = correction.abs().mean()
        loss = nll + teacher_weight*kl + .0005*sparsity
        if first is None: first = float(nll.detach())
        last = float(nll.detach())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    model.eval().requires_grad_(False)
    fitted = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    hold = slice(train_n, anchor.shape[1])
    # Chronological holdout inherits only the prequential reliability state
    # accumulated on the preceding training prefix; never reset at the split.
    with torch.no_grad():
        _, hold_state = model(
            anchor[:, :train_n], candidates[:, :train_n], support[:, :train_n],
            targets[:, :train_n], state=None, trusted=True
        )
        pred, _, attn, coeff, pairs = model(
            anchor[:, hold], candidates[:, hold], support[:, hold], targets[:, hold],
            state=hold_state, trusted=True, return_diagnostics=True)
        y = targets[:, hold].long()
        a_nll = F.nll_loss(anchor[:, hold].reshape(-1,2), y.reshape(-1))
        f_nll = F.nll_loss(pred.reshape(-1,2), y.reshape(-1))
        entropy = -(attn.clamp_min(1e-8)*attn.clamp_min(1e-8).log()).sum(-1)
        correction = _odds(pred)-_odds(anchor[:, hold])
    model.fit_summary = {
        "steps": steps, "first_train_nll": first, "last_train_nll": last,
        "parameter_delta_l2": float(torch.linalg.vector_norm(fitted-initial)),
        "holdout_bits": int(anchor.shape[1]-train_n),
        "anchor_holdout_nll": float(a_nll), "fitted_holdout_nll": float(f_nll),
        "holdout_gain_bpb": float((a_nll-f_nll)*8/.6931471805599453),
        "mean_abs_correction": float(correction.abs().mean()),
        "max_abs_correction": float(correction.abs().max()),
        "mean_attention_entropy": float(entropy.mean()),
        "mean_pair_interaction": float(pairs.abs().mean()),
        "mean_abs_coefficient": float(coeff.abs().mean()),
    }
    return model.cpu()


def operator_check():
    torch.manual_seed(38201)
    b,t,n=2,73,8
    anchor=torch.randn(b,t,2).log_softmax(-1)
    candidates=torch.randn(b,t,n,2).log_softmax(-1)
    support=torch.rand(b,t,n)*6
    target=torch.randint(0,2,(b,t))
    model=RelationalFusion(n)
    out,state,attn,coeff,pairs=model(anchor,candidates,support,target,return_diagnostics=True)
    assert torch.allclose(out,anchor,atol=2e-6,rtol=0)
    assert torch.allclose(attn.sum(-1),torch.ones(b,t),atol=2e-6)
    assert torch.count_nonzero(coeff)==0 and torch.count_nonzero(model.pair_scale)==0
    left,sl=model(anchor[:,:29],candidates[:,:29],support[:,:29],target[:,:29])
    right,sr=model(anchor[:,29:],candidates[:,29:],support[:,29:],target[:,29:],sl)
    assert torch.equal(out,torch.cat((left,right),1))
    assert all(torch.equal(state[k],sr[k]) for k in state)
    altered=target.clone();altered[:,40:]^=1
    other,_=model(anchor,candidates,support,altered)
    assert torch.equal(out[:,:40],other[:,:40])
    train=RelationalFusion(n).train()
    pred,*_=train(anchor,candidates,support,target,return_diagnostics=True)
    F.nll_loss(pred.reshape(-1,2),target.reshape(-1)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in train.parameters())
    print("SYMBIOTIC382_RELATIONAL_PREFLIGHT_PASS",flush=True)


if __name__ == "__main__":
    operator_check()


from symbiotic381 import MultiViewPredictor


class RelationalPredictor(MultiViewPredictor):
    """Same full-stack source interface, with a distinct v3.82 output law."""
    def __init__(self, base, anchor_mode="symbiotic378", fusion=None):
        super().__init__(base, anchor_mode=anchor_mode, fusion=fusion)
        self.names = tuple(n for n in self.names if n != "symbiotic381") + ("symbiotic382",)
        self.mode = "symbiotic382"

    @torch.no_grad()
    def forward(self, x, state=None):
        self.mode = "symbiotic381"
        _, next_state = super().forward(x, state)
        self.mode = "symbiotic382"
        self.last_laws["symbiotic382"] = self.last_laws.pop("symbiotic381")
        return self.last_laws["symbiotic382"], next_state
