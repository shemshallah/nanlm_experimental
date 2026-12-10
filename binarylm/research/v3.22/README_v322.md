# NaNGenesis v3.22 — Associative dimensional differentiation

Promotion: v3.09 resonance remains the experimental default, v3.08 remains the fallback. Neither address-growth mechanism earns predictive promotion. All previous mechanisms retained.

## Mechanisms
All six resonance-local banks can expand their per-head address projections, previous key, modal real/imaginary state and rectangular corrective memory. Value projection and carrier stay unchanged. Dormant growth pads address projections and temporal state with zero and seeds new memory rows from existing memory (signed repeated rows) or RMS-matched Gaussian noise. Initial read/write and address inner products are unchanged; nonzero seed enables first-step key gradients. Both-zero control is permanently dormant in exact arithmetic. Fixed-width control copies original parameter rows and initializes additional rows randomly before training. Key-random control changes the initial forecast at growth. Deep variant grows only final two banks.

Isometric growth doubles keys and modal states with factor 1/sqrt(2); memory rows become [M/sqrt(2)+N; M/sqrt(2)-N]. The antisymmetric components lie in the orthogonal complement of the duplicated key space. Duplicate control sets N=0, paired-memory uses a shifted copy of M, paired-noise uses RMS-matched noise. Corrective updates preserve the old projected memory in real arithmetic. Seeded memory is from the carried training stream; it is not kept when evaluating a new stream from empty state. Gradients differentiate the new parameters. Existing AdamW moments are mapped to retained coordinates; isometric expansion duplicates first moments with factor 1/sqrt(2), second moments with 1/2. Step counts are retained. This does not preserve subsequent AdamW dynamics or clipping norms. Current implementation is restricted to resonance_local banks; expansion is externally scheduled. No autonomous allocation or pruning.

## Experiments
Fresh initializations, 2 lanes, 64 bits/chunk; 4 held-out excerpts per condition. Metadata width64 seed32201 80 steps; legal width96 seed32202 100 steps; metadata width128 seed32203 100 steps; full older fusion width96 seed32204 60 steps (128-bit excerpts); other panels 256-bit excerpts. Growth at update20, full fusion at update15. Joint flat-object mechanism uses width128 seed32203. Gain .25. Fixed-wide initialization copies retained rows but new random rows are sampled from a new linear layer; comparisons are not identical function at initialization. Text results are short screening runs, no claim of language proficiency. One timed-out fixed-wide command was rerun successfully; no incomplete runs counted.

| Run | Parameters | Clean | Noise | Complement | Neural clean | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| full_duplicate | 478953 | 0.524650 | 0.524650 | 0.525006 | 0.805219 | 9.12 |
| full_none | 451305 | 0.525100 | 0.525100 | 0.525313 | 0.806935 | 8.97 |
| full_paired_memory | 478953 | 0.525018 | 0.525018 | 0.525415 | 0.806240 | 9.27 |
| joint_none | 785865 | 0.651916 | 0.680923 | 0.667990 | 0.646954 | 9.60 |
| joint_paired_memory | 835017 | 0.650287 | 0.679099 | 0.665995 | 0.645235 | 9.53 |
| legal_duplicate | 478953 | 0.474510 | 0.509405 | 0.476337 | 0.621800 | 7.23 |
| legal_fixed | 478953 | 0.484584 | 0.515891 | 0.485753 | 0.614583 | 6.78 |
| legal_none | 451305 | 0.473287 | 0.508604 | 0.474816 | 0.621233 | 7.07 |
| legal_paired_memory | 478953 | 0.474330 | 0.509189 | 0.475991 | 0.622142 | 6.99 |
| legal_seeded | 478953 | 0.474750 | 0.509409 | 0.476479 | 0.623455 | 7.54 |
| meta_deep | 213001 | 0.773942 | 0.783150 | 0.772903 | 0.784160 | 5.08 |
| meta_duplicate | 221193 | 0.771855 | 0.782618 | 0.770805 | 0.782394 | 4.59 |
| meta_fixed | 221193 | 0.757094 | 0.773144 | 0.757451 | 0.768457 | 7.10 |
| meta_key_random | 221193 | 0.772740 | 0.781814 | 0.771957 | 0.783283 | 7.04 |
| meta_noise | 221193 | 0.773632 | 0.783468 | 0.772079 | 0.783968 | 8.28 |
| meta_none | 208905 | 0.772078 | 0.782523 | 0.771264 | 0.782498 | 8.01 |
| meta_paired_memory | 221193 | 0.772884 | 0.783314 | 0.771999 | 0.783235 | 5.08 |
| meta_paired_noise | 221193 | 0.772631 | 0.783045 | 0.771752 | 0.783027 | 4.92 |
| meta_seeded | 221193 | 0.774111 | 0.783555 | 0.772778 | 0.784255 | 8.07 |
| meta_zero | 221193 | 0.772078 | 0.782523 | 0.771264 | 0.782498 | 7.56 |
| w128_duplicate | 835017 | 0.652992 | 0.684695 | 0.655881 | 0.648545 | 7.68 |
| w128_fixed | 835017 | 0.677102 | 0.706924 | 0.680989 | 0.671660 | 6.75 |
| w128_none | 785865 | 0.654010 | 0.685694 | 0.657288 | 0.649537 | 7.88 |
| w128_paired_memory | 835017 | 0.651728 | 0.683236 | 0.654690 | 0.647288 | 7.84 |
| w128_seeded | 835017 | 0.653655 | 0.684688 | 0.656439 | 0.648854 | 7.78 |

## Combined actual 50M→128M expansion
One model 50,209,389 → 128,008,605 parameters. Carrier 1052; each address 528 → 1056; FF width 2104 → 8000. One optimizer update before and one after joint paired-memory address growth and paired FF growth. Training 16 bits total, no held-out evaluation. Max log probability change at expansion 1.1920929e-07; peak RSS 2750.88 MiB. Finite gradients and parameters. Existing optimizer state mapped, not reset. No sustained wide learning measured.

## Verification
25 completed text experiments; 279,040 training-bit exposures; 2,180 optimizer updates. One additional wide expansion run (16 bits, 2 updates). 27 targeted tests passed (11 new, 16 inherited). Tested seeded/noise/zero padding, duplicate/paired isometry, carried state continuity, differentiation gradients, optimizer transfer, repeated growth, causality and chunking. Full historical suite not rerun. CPU-only, no CUDA or conversational generation. Reused evaluation panels. The new address geometry expands address dimension only, not value/carrier dimensions. The strongest width128 candidate is not confirmed across seeds or domains.

## Reproduction
Install PyTorch, NumPy, Numba, pytest. Run `python metadata_corpus.py --out corpus`, `python confirmation_corpus.py`, `mkdir -p results292; python license_corpus292.py`; compare corpus hashes with recorded JSONs. `python reproduce322.py` runs completed configurations and targeted tests. `python scale322.py --out wide.json` runs combined growth. No weights or corpus binaries distributed.

Parent SHA256: 913fee963870efa0533145340488b2ff09e946dcedcab5315f7e5ab2924386d5
