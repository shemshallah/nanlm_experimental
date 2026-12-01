"""GPU implementation of the NaNGenesis binary language model.

Architecture (identical state size to v0.27):

    bit x_t -> GRU(1, 48) -> z_t
    bank 0:  m_t = scan(tanh(W0 z_t),  .001  + .249  * sigmoid(G0 z_t), m_{t-1})
    bank 1:  u_t = scan(tanh(W1 m_t),  .0001 + .2499 * sigmoid(G1 m_t), u_{t-1})
    bank 2:  v_t = scan(tanh(W2 u_t),  .0001 + .2499 * sigmoid(G2 u_t), v_{t-1})
    bank 3:  p_t = scan(tanh(W3 v_t),  .0001 + .2499 * sigmoid(G3 v_t), p_{t-1})
    bank 4:  r_t = scan(tanh(W4 p_t),  .0001 + .2499 * sigmoid(G4 p_t), r_{t-1})
    logits  = readout([z, m, u, v, p, r])

The forward pass is parallel along time for all five banks, and the GRU is
computed by PyTorch's native (non-cuDNN) GRU.  cuDNN's GRU is intentionally
disabled because the current Blackwell/cuDNN combination fails on this
container; the native path is deterministic and fast enough for 10B bits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn

from .scan import linear_scan
from .address import SharedAddressConfig, SharedAddressHead
from .delta import DeltaConfig, DeltaMemoryHead


RATE_LO = (0.001, 0.0001, 0.0001, 0.0001, 0.0001)
RATE_SPAN = (0.249, 0.2499, 0.2499, 0.2499, 0.2499)
RATE_CENTERS_0 = (0.125, 0.03125, 0.0078125, 0.001953125)
RATE_CENTERS = (0.03125, 0.0078125, 0.001953125, 0.00048828125)


def _gate_bias(lo: float, span: float, dim: int, index: int = 0) -> Tensor:
    centers = RATE_CENTERS_0 if index == 0 else RATE_CENTERS
    rates = torch.tensor(centers).repeat((dim + 3) // 4)[:dim]
    ratio = ((rates - lo) / span).clamp(1e-6, 1.0 - 1e-6)
    return torch.logit(ratio)


class Bank(nn.Module):
    def __init__(
        self,
        dim: int = 16,
        index: int = 0,
        in_dim: int | None = None,
        use_read_gates: bool = False,
    ):
        super().__init__()
        self.index = index
        self.dim = dim
        self.use_read_gates = use_read_gates
        in_dim = dim if in_dim is None else in_dim
        self.write = nn.Linear(in_dim, dim)
        self.gate = nn.Linear(in_dim, dim)
        if use_read_gates:
            self.read_gate = nn.Linear(dim, dim)
            with torch.no_grad():
                self.read_gate.weight.zero_()
                self.read_gate.bias.fill_(2.0)
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.copy_(_gate_bias(RATE_LO[index], RATE_SPAN[index], dim, index))
        self.lo = RATE_LO[index]
        self.span = RATE_SPAN[index]

    def rates(self, inp: Tensor) -> tuple[Tensor, Tensor]:
        w = torch.tanh(self.write(inp))
        a = self.lo + self.span * torch.sigmoid(self.gate(inp))
        return w, a

    def read(self, out: Tensor) -> Tensor:
        if not self.use_read_gates:
            return out
        return out * torch.sigmoid(self.read_gate(out))


@dataclass
class State:
    """Recurrent state carried across windows.

    h:     (1, batch, hidden)
    banks: (n_banks, batch, bank_dim)
    delta: (batch, delta_dim) or None
    """

    h: Tensor
    banks: Tensor
    delta: Tensor | None = None
    dfam: Tensor | None = None

    def detach(self) -> "State":
        return State(
            self.h.detach(),
            self.banks.detach(),
            self.delta.detach() if self.delta is not None else None,
            self.dfam.detach() if self.dfam is not None else None,
        )

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "State":
        if dtype is None:
            return State(
                self.h.to(device),
                self.banks.to(device),
                self.delta.to(device) if self.delta is not None else None,
                self.dfam.to(device) if self.dfam is not None else None,
            )
        return State(
            self.h.to(device=device, dtype=dtype),
            self.banks.to(device=device, dtype=dtype),
            self.delta.to(device=device, dtype=dtype)
            if self.delta is not None
            else None,
            self.dfam.to(device=device) if self.dfam is not None else None,
        )

    def clone(self) -> "State":
        return State(
            self.h.clone(),
            self.banks.clone(),
            self.delta.clone() if self.delta is not None else None,
            self.dfam.clone() if self.dfam is not None else None,
        )

    @property
    def batch(self) -> int:
        return self.h.shape[1]


class BinaryLM(nn.Module):
    def __init__(
        self,
        hidden: int = 48,
        bank_dim: int = 16,
        n_banks: int = 5,
        seed: int = 1234,
        scan_block: int = 32,
        use_read_gates: bool = False,
        use_copy_attention: bool = False,
        copy_contextual: bool = False,
        copy_ctx_pre: bool = True,
        copy_pos_vector: bool = False,
        copy_window: int = 64,
        copy_dim: int = 16,
        use_shared_address: bool = False,
        shared_config: dict | None = None,
        use_address_router: bool = False,
        router_features: int = 4,
        copy_offset_corruption: float = 0.0,
        copy_offset_max: int = 4,
        use_delta_memory: bool = False,
        delta_config: dict | None = None,
    ):
        super().__init__()
        self.hidden = hidden
        self.bank_dim = bank_dim
        self.n_banks = n_banks
        self.scan_block = scan_block
        self.use_read_gates = use_read_gates
        self.use_copy_attention = use_copy_attention
        self.copy_contextual = copy_contextual
        self.copy_ctx_pre = copy_ctx_pre
        self.copy_pos_vector = copy_pos_vector
        self.copy_window = copy_window
        self.copy_dim = copy_dim
        self.use_shared_address = use_shared_address
        self.shared_config = dict(shared_config) if shared_config else {}
        self.address_router = None
        self.router_features = router_features
        self.copy_offset_corruption = copy_offset_corruption
        self.copy_offset_max = copy_offset_max
        self.use_delta_memory = use_delta_memory
        self.delta_config = dict(delta_config) if delta_config else {}

        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.gru = nn.GRU(1, hidden, batch_first=True)
            self.banks = nn.ModuleList(
                [
                    Bank(
                        bank_dim,
                        i,
                        in_dim=hidden if i == 0 else bank_dim,
                        use_read_gates=use_read_gates,
                    )
                    for i in range(n_banks)
                ]
            )
            self.readout = nn.Linear(hidden + n_banks * bank_dim, 1)
            # A small readout keeps the initial logits near zero.  The
            # original v0.27 readout was inherited from a trained model;
            # fresh runs benefit from a calmer start.
            nn.init.normal_(self.readout.weight, std=0.02)
            nn.init.zeros_(self.readout.bias)
            if use_copy_attention:
                self.copy_query = nn.Linear(hidden, copy_dim)
                self.copy_gate = nn.Linear(hidden, 1)
                self.copy_scale = nn.Parameter(torch.tensor(1.0))
                nn.init.zeros_(self.copy_gate.weight)
                nn.init.constant_(self.copy_gate.bias, 2.0)
                if copy_contextual:
                    self.copy_ctx_key = nn.Linear(hidden, copy_dim)
                    self.copy_pos_bias = nn.Parameter(torch.zeros(copy_window))
                    self.register_buffer(
                        "copy_ctx_pre_flag",
                        torch.tensor(1.0 if copy_ctx_pre else 0.0),
                    )
                    if copy_pos_vector:
                        self.copy_pos_vec = nn.Parameter(
                            torch.randn(copy_window, copy_dim) * 0.1
                        )
                else:
                    self.copy_key = nn.Parameter(torch.randn(copy_dim) * 0.1)
                    self.copy_pos = nn.Parameter(torch.randn(copy_window, copy_dim) * 0.1)
            if use_shared_address:
                shared_cfg = SharedAddressConfig(**self.shared_config).normalized()
                self.shared_head = SharedAddressHead(
                    shared_cfg,
                    hidden=hidden,
                    bank_dim=bank_dim,
                    n_banks=n_banks,
                    window=copy_window,
                )
                self.shared_config = shared_cfg.as_dict()
            else:
                self.shared_head = None
            if use_address_router and use_copy_attention and use_shared_address:
                self.address_router = nn.Linear(hidden + router_features, 1)
                nn.init.zeros_(self.address_router.weight)
                nn.init.constant_(self.address_router.bias, 4.0)
            if use_delta_memory:
                delta_cfg = DeltaConfig(**self.delta_config).normalized()
                self.delta_head = DeltaMemoryHead(delta_cfg, hidden)
                self.delta_config = delta_cfg.as_dict()
            else:
                self.delta_head = None

    @classmethod
    def from_state_dict(cls, state_dict: dict, **kwargs) -> "BinaryLM":
        """Build a model, auto-detecting the optional read-gate arm."""
        hidden = kwargs.pop("hidden", None)
        bank_dim = kwargs.pop("bank_dim", None)
        n_banks = kwargs.pop("n_banks", None)
        if hidden is None and "gru.weight_hh_l0" in state_dict:
            hidden = int(state_dict["gru.weight_hh_l0"].shape[1])
        if bank_dim is None and "banks.0.write.weight" in state_dict:
            bank_dim = int(state_dict["banks.0.write.weight"].shape[0])
        if n_banks is None:
            ids = [
                int(k.split(".")[1])
                for k in state_dict
                if k.startswith("banks.") and k.split(".")[1].isdigit()
            ]
            n_banks = max(ids) + 1 if ids else 5
        use_read = any("read_gate" in k for k in state_dict)
        use_copy = any("copy_query" in k for k in state_dict)
        contextual = any("copy_ctx_key" in k for k in state_dict)
        flag = state_dict.get("copy_ctx_pre_flag")
        ctx_pre = bool(flag.item()) if flag is not None else False
        pos_vector = any("copy_pos_vec" in k for k in state_dict)
        use_shared = any(k.startswith("shared_head.") for k in state_dict)
        use_router = any(k.startswith("address_router.") for k in state_dict)
        use_delta = any(k.startswith("delta_head.") for k in state_dict)
        delta_config = kwargs.pop("delta_config", None)
        if use_delta and not delta_config:
            raise ValueError(
                "delta-memory checkpoint needs its delta_config; load it from "
                "the checkpoint dict"
            )
        router_features = 4
        if use_router:
            hidden_dim = state_dict.get("gru.weight_ih_l0")
            hidden_dim = int(hidden_dim.shape[0] // 3) if hidden_dim is not None else 48
            router_features = int(
                state_dict["address_router.weight"].shape[1] - hidden_dim
            )
        shared_config = kwargs.pop("shared_config", None)
        if use_shared and not shared_config:
            raise ValueError(
                "shared-address checkpoint needs its shared_config; load it from "
                "the checkpoint dict"
            )
        model = cls(
            hidden=hidden or 48,
            bank_dim=bank_dim or 16,
            n_banks=n_banks or 5,
            use_read_gates=use_read,
            use_copy_attention=use_copy,
            copy_contextual=contextual,
            copy_ctx_pre=ctx_pre,
            copy_pos_vector=pos_vector,
            use_shared_address=use_shared,
            shared_config=shared_config,
            use_address_router=use_router,
            router_features=router_features,
            use_delta_memory=use_delta,
            delta_config=delta_config,
            **kwargs,
        )
        if contextual and "copy_ctx_pre_flag" not in state_dict:
            # Legacy post-state checkpoints predate the flag buffer.
            state_dict = dict(state_dict)
            state_dict["copy_ctx_pre_flag"] = torch.tensor(0.0)
        if use_shared and "shared_head.window_gate" not in state_dict:
            # Shared checkpoints trained before scaffold withdrawal lack it.
            state_dict = dict(state_dict)
            state_dict["shared_head.window_gate"] = torch.tensor(1.0)
        model.load_state_dict(state_dict)
        return model

    def _maybe_corrupt_position(self, pos: Tensor) -> Tensor:
        if (
            self.training
            and self.copy_offset_corruption > 0
            and torch.rand(1, device=pos.device).item() < self.copy_offset_corruption
        ):
            shift = int(
                torch.randint(
                    -self.copy_offset_max,
                    self.copy_offset_max + 1,
                    (1,),
                    device=pos.device,
                ).item()
            )
            pos = torch.roll(pos, shifts=shift, dims=0)
        return pos

    def _counterfactual_prior(self, z: Tensor, h0: Tensor) -> Tensor:
        """GRU update with zero sensory input, using the actual previous state.

        This is the counterfactual trajectory the field would have followed
        without the observed bit.  It is parallel over time because each prior
        state depends only on the actual previous state.
        """
        h_prev = torch.cat([h0.permute(1, 0, 2), z[:, :-1]], dim=1)
        gh = h_prev @ self.gru.weight_hh_l0.t() + self.gru.bias_hh_l0
        gi = self.gru.bias_ih_l0
        ir, iz, inn = gi.chunk(3)
        hr, hz, hn = gh.chunk(3, dim=-1)
        r = torch.sigmoid(ir + hr)
        zg = torch.sigmoid(iz + hz)
        n = torch.tanh(inn + r * hn)
        return (1.0 - zg) * n + zg * h_prev

    # ------------------------------------------------------------------
    # state helpers
    # ------------------------------------------------------------------
    def init_state(
        self,
        batch: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> State:
        delta = None
        dfam = None
        if self.delta_head is not None:
            delta = torch.zeros(
                batch, self.delta_head.dim, device=device, dtype=dtype
            )
            if self.delta_head.familiarity:
                dfam = torch.zeros(
                    batch,
                    self.delta_head.n_codes,
                    device=device,
                    dtype=torch.uint8,
                )
        return State(
            torch.zeros(1, batch, self.hidden, device=device, dtype=dtype),
            torch.zeros(self.n_banks, batch, self.bank_dim, device=device, dtype=dtype),
            delta,
            dfam,
        )

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        x: Tensor,
        state: State | None = None,
        return_banks: bool = False,
        return_gate_means: bool = False,
        return_attention: bool = False,
        return_shared_attention: bool = False,
        return_components: bool = False,
    ):
        """x: (batch, time) values in {-1, +1}.

        Returns (logits, state) by default.  If ``return_banks`` is true,
        returns (logits, state, bank_outputs) where bank_outputs is
        (n_banks, batch, time, bank_dim).  The per-step bank outputs are
        useful for the density/causal diagnostics and are not used by the
        trainer.
        """
        if x.ndim != 2:
            raise ValueError("x must be (batch, time)")
        batch, time = x.shape
        if state is None:
            state = self.init_state(batch, x.device, x.dtype)
        if state.batch != batch:
            raise ValueError("state batch does not match input")

        z, h = self.gru(x.unsqueeze(-1), state.h)
        # z: (batch, time, hidden)

        copy_logit = None
        attn = None
        copy_attn = None
        if self.use_copy_attention:
            # Values are the observed raw bits in the causal window.
            x_pad = torch.nn.functional.pad(x, (self.copy_window - 1, 0))
            values = x_pad.unfold(1, self.copy_window, 1)  # (B,T,W)
            q = self.copy_query(z)  # (B,T,K)
            if self.copy_contextual:
                if self.copy_ctx_pre:
                    # Keys are the GRU state *before* each observed value:
                    # value x_n is paired with key z_{n-1}.
                    z_pad = torch.nn.functional.pad(
                        z, (0, 0, self.copy_window, 0)
                    )
                    ctx = z_pad.unfold(1, self.copy_window, 1).permute(0, 1, 3, 2)
                    ctx = ctx[:, :time]
                else:
                    # Legacy arm: key z_n includes the observed bit x_n.
                    z_pad = torch.nn.functional.pad(
                        z, (0, 0, self.copy_window - 1, 0)
                    )
                    ctx = z_pad.unfold(1, self.copy_window, 1).permute(0, 1, 3, 2)
                # unfold appends the window dimension: (B,T,H,W) -> (B,T,W,H)
                keys = self.copy_ctx_key(ctx)  # (B,T,W,K)
                if self.copy_pos_vector:
                    pos = self._maybe_corrupt_position(self.copy_pos_vec)
                    scores = torch.einsum("btk,btwk->btw", q, keys + pos)
                else:
                    scores = torch.einsum("btk,btwk->btw", q, keys)
                scores = scores / (self.copy_dim ** 0.5)
                if not self.copy_pos_vector:
                    scores = scores + self._maybe_corrupt_position(
                        self.copy_pos_bias
                    )
            else:
                qk = (q * self.copy_key).sum(-1)  # (B,T)
                pos = self._maybe_corrupt_position(self.copy_pos)
                qp = torch.einsum("btk,nk->btn", q, pos)
                scores = qk[:, :, None] * values + qp
            attn = torch.softmax(scores, dim=-1)
            copied = (attn * values).sum(-1)  # (B,T)
            gate = torch.sigmoid(self.copy_gate(z)).squeeze(-1)
            copy_logit = self.copy_scale * gate * copied
            copy_attn = attn

        bank_inputs: list[Tensor] = [z]
        bank_states: list[Tensor] = []
        bank_outputs: list[Tensor] = []
        gate_means: list[Tensor] = []
        inp = z
        for i, bank in enumerate(self.banks):
            w, a = bank.rates(inp)
            gate_means.append(a.mean())
            out, s = linear_scan(
                w,
                a,
                state.banks[i],
                block=self.scan_block,
            )
            bank_states.append(s)
            bank_outputs.append(out)
            bank_inputs.append(bank.read(out))
            inp = out

        base_logits = self.readout(torch.cat(bank_inputs, dim=-1)).squeeze(-1)
        logits = base_logits
        shared_attn = None
        shared_logit = None
        if self.shared_head is not None:
            innovation = None
            if "innovation" in self.shared_head.views:
                innovation = z - self._counterfactual_prior(z, state.h)
            shared_logit, shared_attn = self.shared_head(
                x, z, torch.stack(bank_outputs, dim=0), innovation=innovation
            )
        if (
            self.address_router is not None
            and copy_logit is not None
            and shared_logit is not None
        ):
            ent = -(shared_attn.clamp_min(1e-9).log() * shared_attn).sum(
                -1, keepdim=True
            )
            mx = shared_attn.max(-1, keepdim=True).values
            feats = [z, mx, ent]
            if self.router_features >= 4:
                feats.extend([copy_logit.unsqueeze(-1), shared_logit.unsqueeze(-1)])
            copy_scale = torch.sigmoid(
                self.address_router(torch.cat(feats, dim=-1))
            ).squeeze(-1)
            logits = logits + copy_scale * copy_logit + shared_logit
        else:
            if copy_logit is not None:
                logits = logits + copy_logit
            if shared_logit is not None:
                logits = logits + shared_logit
        delta_logit = None
        new_dfam = None
        if self.delta_head is not None:
            delta_logit, new_delta, delta_read, delta_gate, new_dfam = self.delta_head(
                x, z, state.delta, state.dfam
            )
            logits = logits + delta_logit
        else:
            new_delta = None
        new_state = State(h, torch.stack(bank_states, dim=0), new_delta, new_dfam)
        if return_components:
            return logits, new_state, {
                "base": base_logits,
                "copy": copy_logit,
                "shared": shared_logit,
                "copy_attn": copy_attn,
                "shared_attn": shared_attn,
                "delta": delta_logit,
            }
        if return_shared_attention:
            if self.shared_head is None:
                raise ValueError("return_shared_attention requires a shared head")
            if return_banks or return_gate_means or return_attention:
                raise ValueError("return_shared_attention cannot be combined")
            return logits, new_state, shared_attn
        if return_attention:
            if return_banks or return_gate_means:
                raise ValueError("return_attention cannot be combined with bank outputs")
            if attn is None:
                raise ValueError("return_attention requires copy attention")
            return logits, new_state, attn
        if return_banks and return_gate_means:
            return logits, new_state, torch.stack(bank_outputs, dim=0), gate_means
        if return_banks:
            return logits, new_state, torch.stack(bank_outputs, dim=0)
        if return_gate_means:
            return logits, new_state, gate_means
        return logits, new_state

    def state_logits(self, state: State) -> Tensor:
        """Next-bit logits from the state alone, without consuming a bit."""
        vec = torch.cat(
            [state.h[0]]
            + [self.banks[i].read(state.banks[i]) for i in range(self.n_banks)],
            dim=-1,
        )
        return self.readout(vec).squeeze(-1)

    # ------------------------------------------------------------------
    # legacy v0.27 compatibility
    # ------------------------------------------------------------------
    @torch.no_grad()
    def load_legacy_state_dict(self, sd: dict[str, Tensor], strict: bool = False) -> None:
        """Load a NaNGenesis v0.27 ``model`` state dict.

        The original readout is a sum of four linears; we concatenate them
        into one linear.  Banks map as follows:

            memory bank      -> banks[0]
            writes[0]        -> banks[1]
            writes[1]        -> banks[2]
            new_writes[0]    -> banks[3]
            new_writes[1]    -> banks[4]
        """
        own = self.state_dict()
        mapping: dict[str, str] = {
            "rnn.weight_ih_l0": "gru.weight_ih_l0",
            "rnn.weight_hh_l0": "gru.weight_hh_l0",
            "rnn.bias_ih_l0": "gru.bias_ih_l0",
            "rnn.bias_hh_l0": "gru.bias_hh_l0",
        }
        bank_prefixes = [
            ("", 0),
            ("writes.0.", 1),
            ("writes.1.", 2),
            ("new_writes.0.", 3),
            ("new_writes.1.", 4),
        ]
        gate_prefixes = [
            ("gate.", 0),
            ("gates.0.", 1),
            ("gates.1.", 2),
            ("new_gates.0.", 3),
            ("new_gates.1.", 4),
        ]
        for prefix, i in bank_prefixes:
            mapping[f"{prefix}weight"] = f"banks.{i}.write.weight"
            mapping[f"{prefix}bias"] = f"banks.{i}.write.bias"
        for prefix, i in gate_prefixes:
            mapping[f"{prefix}weight"] = f"banks.{i}.gate.weight"
            mapping[f"{prefix}bias"] = f"banks.{i}.gate.bias"

        for src, dst in mapping.items():
            if src in sd and dst in own:
                own[dst].copy_(sd[src])

        readout_parts = []
        for key, shape in (
            ("readout.weight", (1, self.hidden)),
            ("memory_read.weight", (1, self.bank_dim)),
            ("abstract_read.weight", (1, 2 * self.bank_dim)),
            ("new_read.weight", (1, 2 * self.bank_dim)),
        ):
            if key in sd:
                part = sd[key]
                if part.shape != shape:
                    raise ValueError(f"{key} has shape {tuple(part.shape)}, expected {shape}")
                readout_parts.append(part)
        if readout_parts and sum(p.shape[1] for p in readout_parts) == own["readout.weight"].shape[1]:
            own["readout.weight"].copy_(torch.cat(readout_parts, dim=1))
            if "readout.bias" in sd:
                own["readout.bias"].copy_(sd["readout.bias"])

        if strict:
            missing = [k for k in own if k not in sd and not k.startswith("banks.")]
            if missing:
                raise ValueError(f"missing legacy keys: {missing}")

    @classmethod
    def from_legacy_checkpoint(
        cls,
        path: str,
        key: str = "model",
        **kwargs,
    ) -> "BinaryLM":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        sd = ck[key] if isinstance(ck, dict) and key in ck else ck
        model = cls(**kwargs)
        model.load_legacy_state_dict(sd)
        return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
