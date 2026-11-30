# Native persistent delta memory

The copy window stores raw bits for 64 positions. The persistent delta memory
is a fixed-size associative state that survives after a value leaves that
window.

For a normalized address \(k_t\) and a scalar observation \(x_t\),

\[
r_t = m_t^\top q_t,\qquad
m_{t+1} = m_t + \eta\,(x_t-r_t)\,k_t.
\]

The key \(k_t\) is the address of the context *before* \(x_t\); the query
\(q_t\) is the current context. The read is bounded with \(\tanh\) for
stability, while the update uses the linear residual. The operator is carried
in the recurrent state across training windows; it is not a parameter.

## Native design

- Address: a 12-bit causal window, projected to \(D\) dimensions with an
  orthogonal projection and L2-normalized.
- Shared query/key geometry: the same projection produces \(q_t\) and
  \(k_t=q_{t-1}\).
- Update: \(\eta=0.1\), learned through the next-bit loss.
- Read: \(r_t=\tanh(m_t^\top q_t)\).
- Residual: \(\alpha\,\gamma(z_t)\,r_t\), with \(\alpha=0.01\) and a sigmoid
  gate initialized near one.
- State: `(batch, D)` carried in `State.delta`; checkpointed with the model.
- Training: 1B bits, uniform gaps 0–8, 38k checkpoint, \(D=128\).

The first step has loss 1.08247 and gradient norm 0.53, preserving the
inherited parity before the delta pathway learns.

## Results

Pending. The probe reaches gaps 2, 4, 8, 16, 32, 64, and 96; gaps beyond 64
are outside the raw copy window and can only be served by the delta state.
