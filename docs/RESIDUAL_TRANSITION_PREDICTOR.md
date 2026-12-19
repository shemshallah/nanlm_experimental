# Residual Transition Predictor

This research extension conditions current residual correction on a compact
signature of the previous byte's realized surprisal. For each previous-byte
bit, realized surprisal is -log2(p) when the observed bit is one and
-log2(1-p) when it is zero. Three thresholds quantize each surprisal into
four ordinal bins; eight bins form a 16-bit transition state.

The transition key combines the current causal bit key (context, bit index,
and already-observed prefix) with the previous byte's 16-bit signature. The
previous byte is fully observed before the current byte is predicted, so this
is legal causal conditioning. The first byte in every stream has no previous
signature and is left uncorrected. Context widths above four bytes are
rejected so packed keys fit uint64.

The memory stores signed residual, absolute residual, and support. Evaluation
includes sign-destroyed and context-mismatched controls. This is an isolated
research mechanism: it changes no SSCF weights, optimizer state, or canonical
artifacts. A positive result must beat incumbent and both controls across
held-out segments and remain stable across multiple source/evaluation
pairings; a single calibration win is insufficient.
