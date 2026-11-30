# NaNGenesis v2 development plan — selective memory and layered banks

v1.5 established four separate properties: dimensionality develops, banks
integrate, persistence is achievable, and selective preservation is unsolved.
v2 should attack the last one directly, while the primary five-bank lineage
continues toward 100B bits.

## 1. Experimental arms

| Arm | Mechanism | Purpose |
| --- | --- | --- |
| Control | existing five-bank dynamics | primary lineage |
| A | independent read and write gates | tested in v1.5; insufficient alone |
| B | content-dependent selective retention | learn when to open/close a write |
| C | metastable recurrent configurations | stable against noise, transitional for motifs |
| D | complementary fast and persistent dynamics | separate fast computation from slow storage |

No global gate penalty. No explicit alphabet. No greedy decoding. The
objective remains next-bit prediction.

## 2. Selective write / preserve / read

The v1.5 read gates stayed 0.84–0.88 open, and the global gate penalty froze
the state. The next mechanism must make the gate **content-dependent**:

```
write:     w_t = σ(f_θ(h_t, m_{t-1}))
preserve:  m_t = m_{t-1} + w_t ⊙ (v_t − m_{t-1})
read:      r_t = σ(g_φ(h_t, m_t)) ⊙ m_t
```

The important change is not another sigmoid. It is a training signal that
distinguishes:

- noise: gate closed, state unchanged;
- a motif: gate open, state written;
- a query: read gate open, state exposed;
- unrelated input: read gate closed.

A retrieval curriculum with a copy/read path is the smallest testbed. Start at
8-bit motifs and one-bit gaps, then 8, 64, 512, 4,096, and 32,768 bits. Require
the **first-bit** advantage, not only the full-motif average.

## 3. Metastability

A metastable bank should be stable under irrelevant perturbations and
transition under relevant input. A minimal experimental form adds a small
nonlinear self-term:

```
m_t = m_{t-1} + w_t ⊙ (v_t − m_{t-1}) + λ tanh(β m_{t-1})
```

This creates multiple stable regions. The state can hold a configuration
without being frozen everywhere. The risk is that the nonlinear recurrence
destroys the exact parallel scan; it is a separate arm, not the primary
lineage.

## 4. Layered bank proposal

A larger hierarchy is worth testing only after selective gating. A concrete
proposal that keeps the parameter budget modest:

| Group | Banks | Width | Timescale target | Role |
| --- | ---: | ---: | --- | --- |
| Fast | 16 | 8 | 1–16 bits | local computation |
| Mid | 8 | 16 | 16–256 bits | phrase/word binding |
| Long | 4 | 32 | 256–8,192 bits | candidate storage |

State dimensions: 16×8 + 8×16 + 4×32 = 384 (versus 80 today). If each group
receives the same 48-dimensional GRU output, the write/gate parameters are:

```
fast: 16 × (48×8 + 8)  = 6,272
mid:   8 × (48×16 + 16) = 6,272
long:  4 × (48×32 + 32) = 6,272
readout: 384
total: ~19,200 parameters
```

That is still a tiny model. But the v1.5 lattice warns that adding banks
without selective gating may only add redundant modes. The layered arm should
be compared against the 11,217-parameter baseline at matched exposure and with
the same first-bit retrieval protocol.

## 5. Primary lineage

The five-bank primary lineage is at **39.99B bits / 63,732 updates** and
**0.7941** final bits/bit. Continue it toward 100B bits at 38k–76k updates per
10B bits:

| Exposure | Time at 11.6 Mbit/s | New updates at 38k/10B |
| --- | ---: | ---: |
| 50B | 72 min | +38k |
| 60B | 86 min | +76k |
| 100B | 2.4 h | +229k |

The 2,048-lane × 64-bit configuration (76,293 updates/10B) is the next
update-density point; it would take ~27 minutes per 10B.

## 6. What would count as success

- First-bit retrieval of an unseen 8-bit motif across 8 bits of noise.
- Then across 64, 512, 4,096, and 32,768 bits.
- Then transformed rather than identical motifs.
- Then compositional linguistic passages.
- All at matched exposure, with an oracle and a shuffled control.

Until the first gate is passed, the deep-bank contribution should be described
as local predictive integration, not memory.
