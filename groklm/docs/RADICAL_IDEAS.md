# Radical architecture ideas — expanded

Constraint recap: dense 29M beats pure MoE 96.7M/29M and shared MoE 101M/30M
at matched steps; MoE routing costs throughput; capacity only matters if it
does not disturb the dense gradient path. One RTX PRO 6000, 10B-word corpus.

Each idea below is the *radical* version, not the cautious one, plus the
cheapest first test.

## A. Routing-free capacity

### 1. Contextual hash mixtures
Radical: expert = hash(token_id, position bucket, previous-token hash), several
independent hashes vote; no learned router and no aux loss. Capacity is a hash
table of specialists; collisions are the only failure mode.
First test: token-id hash vs position hash vs learned router, 5k steps each.

### 2. Hardware block-sparse FFN
Radical: store the FFN as block-diagonal matrices; each token activates one
fixed block by position mod B. Exact FLOPs, zero routing, GPU-friendly.
First test: B=4/8 vs dense at 5k steps.

### 3. Random-feature experts
Radical: assign tokens to experts by the sign of a fixed random projection;
experts are trained but never routed. Capacity without a router.
First test: random projection vs learned top-1.

### 4. Collision-coded capacity
Radical: many tiny experts addressed by multiple hash functions; a token reads
2–3 experts and averages. This is a Bloom-filter-style MoE.
First test: 2 hashes × 64 tiny low-rank experts.

## B. Dense + residual capacity

### 5. DenseMoLE → recursive multi-rank residuals
Radical: stacked residual banks at ranks 32, 128, 512, each with its own
zero-init router; the dense base is always on. The model grows capacity in
rank-layers, never replacing the base.
First test: the running DenseMoLE; then add a rank-32 bank.

### 6. Expert birth by neuron splitting
Radical: start with one dense FFN; when a neuron's gradient saturates, split it
into two experts and route. Online architecture growth, no fixed expert count.
First test: a fixed split schedule at 25%/50% of training.

### 7. Shared trunk + expert-specific normalization/attention
Radical: experts do not own FFNs; they own LayerNorm scales, attention biases
and temperature. The dense FFN is shared. Capacity via conditioning, not extra
matmuls.
First test: 8 experts owning LN/attention params, top-1.

### 8. Soft low-rank MoE
Radical: all low-rank experts contribute with soft weights (no top-k); dense
compute but fully differentiable and load-balanced by construction.
First test: 8 rank-32 experts, soft weights, vs top-1.

### 9. MoLoRA everywhere
Radical: a bank of low-rank deltas on attention *and* FFN, selected per layer
per token; the dense base is untouched. Active compute is base + deltas.
First test: attention-only bank vs FFN-only bank.

## C. Capacity outside the token path

### 10. Multi-level product-key memory
Radical: 1M–16M slot memory, product keys (1k × 1k), sparse top-k read, memory
residual into the dense stream. Capacity without expert routing; one memory
layer can add more knowledge than doubling the model.
First test: one 1M-slot PKM layer after layer 3, top-8 read.

### 11. Product-key output head
Radical: replace the 32k × d head with a factorized 1M-code product-key head;
adaptive/hierarchical softmax on top. Less head compute, more output capacity.
First test: factorized head vs dense head at equal active compute.

### 12. Mixture of full-vocab softmaxes
Radical: 4–8 independent full-vocab heads with a shared normalization; the
mixture is dense and breaks the softmax bottleneck.
First test: 4 heads, equal total head params.

### 13. Fast-weight Hebbian memory
Radical: each context writes a fast weight matrix (outer-product updates) that
modulates the FFN; no stored training memory, pure conditional state.
First test: one fast-weight layer, rank 16, reset per document.

### 14. Differentiable retrieval memory
Radical: a learned datastore with read *and* write heads; the model decides
what to store and when to copy. This is retrieval as a layer, not context
injection.
First test: copy head on a 1M-token datastore, trained end-to-end.

## D. Conditional compute

### 15. Global compute budget
Radical: a controller allocates a per-token depth/width budget under a global
FLOP constraint; easy tokens exit early, hard tokens get experts/depth.
First test: 2-exit model with a budget loss.

### 16. Sinkhorn expert assignment
Radical: assign tokens to experts by optimal transport (Sinkhorn), globally
balanced, no aux loss; top-1 with a temperature anneal.
First test: Sinkhorn vs top-1 at 5k steps.

### 17. Expert-choice auction
Radical: experts bid for tokens using their current loss; tokens go to the
lowest-bid expert. Global assignment, no token-side router.
First test: expert-choice top-1 vs token-choice.

### 18. Universal recurrent depth
Radical: one shared block applied recurrently with adaptive halting; depth is
conditional compute, parameters are shared, capacity per param rises.
First test: 6 effective steps with a halting head vs 6 distinct layers.

### 19. Mixture of depths
Radical: each token chooses a layer skip pattern; the network is a DAG of
shared layers, not a fixed stack.
First test: 2 skip policies, budgeted.

## E. Dense training wins

### 20. Multi-horizon prediction
Radical: predict t+1…t+8 with shared trunk and separate heads, plus a latent
future head; each token supplies 8× supervision.
First test: 4 heads on dense 29M at matched tokens.

### 21. Future-contrastive auxiliary
Radical: contrast the true future against hard negatives from the same context;
dense, no routing, improves representation.
First test: InfoNCE head on top of dense.

### 22. Random-subnet training, dense inference
Radical: train a different random 50% of parameters each step, infer with the
full dense model; capacity from the parameter bank, no routing.
First test: 50% random mask per step vs dense.

### 23. Weight-space MoE
Radical: train several dense specialists (code/math/books), then merge or route
in weight space at inference; no pretraining router.
First test: 2 specialists, task arithmetic merge vs ensemble.

### 24. Prompt-selected adapters
Radical: one dense base + a library of domain adapters; a tiny classifier
selects the adapter at inference. Capacity without pretraining routing.
First test: code/math/books adapters, 1k steps each.

### 25. Self-distillation with EMA teacher
Radical: a dense student distills from a slowly updated EMA teacher plus
multi-token targets; dense advantage, better data efficiency.
First test: EMA-teacher loss on dense 29M.

### 26. Competence curriculum
Radical: a small competence model chooses the next data domain/batch to
maximize learning progress; dense, data-side capacity.
First test: bandit over 3 domains vs uniform.

## F. Radical

### 27. Hypernetwork weights
Radical: a small hypernet generates low-rank weight deltas conditioned on the
prompt/document; the base is dense, the generated weights are the capacity.
First test: prompt-conditioned rank-8 deltas on the FFN.

### 28. Recurrent memory tokens
Radical: persistent state tokens carried across documents and updated by the
model; long-term memory without growing context.
First test: 8 memory tokens, reset vs carry.

### 29. Character-level fallback expert
Radical: a char-level expert handles OOV/rare words; the word-level dense model
asks it for a spelling/embedding. This is an OOV capacity channel.
First test: char encoder for `<unk>` positions, frozen word model.

### 30. Evolutionary expert specialization
Radical: mutate/merge experts based on usage and loss; the expert set evolves
online. Architecture search as a training loop.
First test: merge least-used pairs every 1k steps.

## Priority for this GPU

1. DenseMoLE (running) — zero-init low-rank residuals.
2. Multi-horizon prediction (Tier 1, cheap, dense).
3. Contextual hash mixture (no router, cheap).
4. PKM-lite (one 1M-slot memory layer) — the biggest capacity swing.
5. Expert birth/splitting — the most radical but highest upside.

Rule: every idea must first prove it **tracks the dense baseline at matched
steps**, then that it **pulls ahead later**. If it only wins at 3× the tokens,
it is not a dense advantage.
