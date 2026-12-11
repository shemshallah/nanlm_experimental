# v3.51 — Evidence-separated full-size trajectory audit

v3.49 composition committed and active at publication. v3.48 long
trajectory verified on both full-size trained models (clean WikiText
3.058738/3.092252 BPB vs 3.979138/4.036411 neural). Retain developmentally.
v3.47 contextual Newton 3.242671/3.284682 also retained. v3.40 both
completed with 4.19M training bits/model. Separate user GPU lineage.
v3.50 locally verified operator now included in repository.
No new gradient training or modification of trained weights.

Three matched trajectory arms: v3.48 long; v3.50 all bits trusted;
v3.50 protected. All use the same v3.45 adaptive law and trunk.
All-observed protected vs unprotected exact parity is expected;
v3.48 vs v3.50 may differ because the latter forbids source pointer
advance across evidence frontier and tracks contiguous evidence runs.
Nine laws evaluated together, same long panels as v3.48, 524288
scored bits/model. Separate synthetic mixed-provenance branch with
real WikiText warm/follow-up, identical random hypothetical bits
replayed in both policies. This isolates evidence write policy;
not independently sampled text. Count internal-source retrieval and
check unchanged verified source arrays/credit. Follow-up BPB paired.
Four prompts x four modes, temperature1, 32 bytes, no constraints.
Explicit generated flag for trajectory acquisition, branch-safe
sampling with prefix equivalence checks. Report UTF8/printable
fraction/repeated four-byte n-grams. Only trajectory memory is
protected; underlying recurrent, persistent and arbitration states
still advance and acquire generated observations. No claim of
whole-model epistemic differentiation or language-quality gains.
CPU-only reference; state copies add cost; no GPU benchmark.
All panels reused for selection; no independent test use.
Preserve original v3.39 artifacts and both v3.43 deltas.
Pending full-model results at publication.
