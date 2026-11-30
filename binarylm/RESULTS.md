# BinaryLM GPU — 10B-bit saturation run

## Key findings

- **10B bits in 8.7 minutes.** 9,992,404,992 bits, 5,718 optimizer updates,
  11,217 parameters, 19.05 Mbit/s on one RTX PRO 6000 Blackwell.
- **ASCII space and byte structure emerged.** The phase-2 checkpoint reaches
  **17.7% clean-context byte top-1 / 42.7% top-5** and **0.993 space AUC**;
  phase 3 raises that to **25.0% / 55.2%**.
- **The loss flattens where the environment stops adding new structure.**
  Phase-end validation is 0.895 → 0.809 → 0.830 → 0.824 → 0.747 → 0.757
  bits/bit. Phases 2–4 plateau around **0.81–0.83** despite sharply different
  corpora; the later drop is partly the longer contiguous payload in the
  sentence/paragraph phases, not a second learning phase.
- **An internal byte/letter alphabet is linearly present.** From the final
  128-dimensional state, the byte just consumed is **85.4%** decodable with a
  closed-form ridge probe over all 256 byte values and **93.4%** over the 26
  letters plus ASCII space. A 64-cluster k-means fit has **NMI 0.505** and
  **purity 0.503** with the current byte; effective rank is 12.4 of 128.
- **Sequential phase training forgets earlier phases.** The final checkpoint
  still scores 0.758 on phase 5 and 0.757 on phase 6, but phase 1 rises to
  **0.999** and phase 4 to **0.884**. There is no replay buffer in this run.
- The last column is the honest saturation result: the model specialises to
  the current environment. A replay/mixture run is the obvious next test if
  the goal is retention rather than per-phase saturation.


Generated from `artifacts/run/report.json`.

## Run summary

| Field | Value |
| --- | --- |
| Total bits | 9,992,404,992 |
| Optimizer updates | 5,718 |
| Wall time | 524.5 s |
| Throughput | 19.05 Mbit/s |
| Parameters | 11,217 |
| Default lanes / window | 6144 / 512 |
| Learning rate | 0.0015 → 0.0001 |

## Phase endpoints

| Phase | Bits | Phase val bits/bit | Acc | Clean byte top-1 | Clean top-5 | Space AUC | Mixed byte top-1 | Mixed top-5 | Mixed space AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| phase1_letters | 499,384,320 | 0.8947 | 0.6135 | 0.0729 | 0.1042 | 0.9905 | 0.0729 | 0.1146 | 1.0000 |
| phase2_bytes | 999,555,072 | 0.8087 | 0.6470 | 0.1771 | 0.4271 | 0.9927 | 0.0729 | 0.2917 | 0.9805 |
| phase3_subwords | 1,498,939,392 | 0.8297 | 0.6346 | 0.2500 | 0.5521 | 0.9924 | 0.0625 | 0.2708 | 0.9938 |
| phase4_interleaved | 1,999,110,144 | 0.8242 | 0.6460 | 0.2083 | 0.5417 | 0.9450 | 0.0521 | 0.2500 | 0.8482 |
| phase5_sentences | 2,497,708,032 | 0.7472 | 0.6798 | 0.2917 | 0.5833 | 0.8005 | 0.0625 | 0.2917 | 0.7267 |
| phase6_paragraphs | 2,497,708,032 | 0.7567 | 0.6541 | 0.3021 | 0.5312 | 0.7064 | 0.0417 | 0.2708 | 0.6699 |

## Internal alphabet probe

The probe asks whether the recurrent state contains a discrete byte/letter
code without imposing one. It fits closed-form ridge readouts on 80% of 12,000
byte-aligned states and evaluates on the remaining 20%.

| Target | 256-byte test accuracy | 26 letters + space test accuracy |
| --- | ---: | ---: |
| byte just consumed (current) | **0.8542** | **0.9342** |
| next byte | 0.2575 | 0.3279 |

A 64-cluster k-means fit on the same states has **NMI 0.5047** and
**purity 0.5031** with the current byte; the state covariance has an effective
rank of **12.42** out of 128. This is the internal symbolic alphabet signal:
the model has learned a low-dimensional, linearly separable code for the byte
it just read, while next-byte prediction remains much harder.

## Loss trajectory

| Bits | Phase | Window | Loss bits/bit | LR | Grad norm | Mbit/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 786,432 | phase1_letters | 0 | 1.0013 | 0.000010 | 0.09357 | 0.14 |
| 51,118,080 | phase1_letters | 64 | 0.9897 | 0.001500 | 0.02775 | 20.34 |
| 101,449,728 | phase1_letters | 128 | 0.9770 | 0.001500 | 0.00391 | 20.81 |
| 151,781,376 | phase1_letters | 192 | 0.9758 | 0.001499 | 0.02284 | 20.83 |
| 202,113,024 | phase1_letters | 256 | 0.9734 | 0.001499 | 0.00742 | 20.36 |
| 252,444,672 | phase1_letters | 320 | 0.9673 | 0.001498 | 0.00764 | 20.55 |
| 302,776,320 | phase1_letters | 384 | 0.9521 | 0.001497 | 0.01298 | 21.02 |
| 353,107,968 | phase1_letters | 448 | 0.9300 | 0.001496 | 0.04197 | 20.42 |
| 403,439,616 | phase1_letters | 512 | 0.9142 | 0.001494 | 0.04841 | 20.40 |
| 453,771,264 | phase1_letters | 576 | 0.9032 | 0.001493 | 0.06794 | 20.89 |
| 499,384,320 | phase1_letters | 634 | 0.8956 | 0.001491 | 0.02354 | 20.77 |
| 549,715,968 | phase2_bytes | 63 | 0.9663 | 0.001490 | 0.01682 | 12.13 |
| 600,047,616 | phase2_bytes | 127 | 0.9550 | 0.001488 | 0.06184 | 20.68 |
| 650,379,264 | phase2_bytes | 191 | 0.9441 | 0.001485 | 0.01738 | 20.58 |
| 700,710,912 | phase2_bytes | 255 | 0.9183 | 0.001483 | 0.03599 | 20.86 |
| 751,042,560 | phase2_bytes | 319 | 0.8861 | 0.001481 | 0.05950 | 20.80 |
| 801,374,208 | phase2_bytes | 383 | 0.8638 | 0.001478 | 0.04773 | 20.60 |
| 851,705,856 | phase2_bytes | 447 | 0.8502 | 0.001475 | 0.06828 | 21.07 |
| 902,037,504 | phase2_bytes | 511 | 0.8394 | 0.001472 | 0.04609 | 20.44 |
| 952,369,152 | phase2_bytes | 575 | 0.8358 | 0.001469 | 0.02571 | 21.15 |
| 1,002,700,800 | phase2_bytes | 639 | 0.8306 | 0.001466 | 0.06015 | 21.03 |
| 1,053,032,448 | phase2_bytes | 703 | 0.8268 | 0.001462 | 0.04210 | 17.21 |
| 1,103,364,096 | phase2_bytes | 767 | 0.8219 | 0.001458 | 0.05848 | 20.84 |
| 1,153,695,744 | phase2_bytes | 831 | 0.8214 | 0.001455 | 0.02790 | 21.01 |
| 1,204,027,392 | phase2_bytes | 895 | 0.8186 | 0.001451 | 0.02813 | 21.61 |
| 1,254,359,040 | phase2_bytes | 959 | 0.8159 | 0.001446 | 0.05209 | 21.05 |
| 1,304,690,688 | phase2_bytes | 1023 | 0.8143 | 0.001442 | 0.09031 | 21.00 |
| 1,355,022,336 | phase2_bytes | 1087 | 0.8137 | 0.001438 | 0.04993 | 21.17 |
| 1,405,353,984 | phase2_bytes | 1151 | 0.8111 | 0.001433 | 0.04703 | 21.08 |
| 1,455,685,632 | phase2_bytes | 1215 | 0.8112 | 0.001428 | 0.07642 | 21.32 |
| 1,498,939,392 | phase2_bytes | 1270 | 0.8103 | 0.001424 | 0.04263 | 21.44 |
| 1,549,271,040 | phase3_subwords | 31 | 0.8556 | 0.001419 | 0.01889 | 11.20 |
| 1,599,602,688 | phase3_subwords | 63 | 0.8520 | 0.001413 | 0.01182 | 19.41 |
| 1,649,934,336 | phase3_subwords | 95 | 0.8473 | 0.001408 | 0.01571 | 19.70 |
| 1,700,265,984 | phase3_subwords | 127 | 0.8439 | 0.001402 | 0.02326 | 19.64 |
| 1,750,597,632 | phase3_subwords | 159 | 0.8425 | 0.001397 | 0.02552 | 19.42 |
| 1,800,929,280 | phase3_subwords | 191 | 0.8430 | 0.001391 | 0.09441 | 20.03 |
| 1,851,260,928 | phase3_subwords | 223 | 0.8400 | 0.001385 | 0.02718 | 19.88 |
| 1,901,592,576 | phase3_subwords | 255 | 0.8385 | 0.001379 | 0.10803 | 19.53 |
| 1,951,924,224 | phase3_subwords | 287 | 0.8397 | 0.001372 | 0.13809 | 19.86 |
| 2,002,255,872 | phase3_subwords | 319 | 0.8371 | 0.001366 | 0.08035 | 19.81 |
| 2,052,587,520 | phase3_subwords | 351 | 0.8364 | 0.001359 | 0.09810 | 16.69 |
| 2,102,919,168 | phase3_subwords | 383 | 0.8346 | 0.001353 | 0.10386 | 20.09 |
| 2,153,250,816 | phase3_subwords | 415 | 0.8353 | 0.001346 | 0.08063 | 20.08 |
| 2,203,582,464 | phase3_subwords | 447 | 0.8361 | 0.001339 | 0.06233 | 20.17 |
| 2,253,914,112 | phase3_subwords | 479 | 0.8357 | 0.001332 | 0.09001 | 20.13 |
| 2,304,245,760 | phase3_subwords | 511 | 0.8344 | 0.001324 | 0.02093 | 20.08 |
| 2,354,577,408 | phase3_subwords | 543 | 0.8344 | 0.001317 | 0.08148 | 20.23 |
| 2,404,909,056 | phase3_subwords | 575 | 0.8339 | 0.001310 | 0.02382 | 20.02 |
| 2,455,240,704 | phase3_subwords | 607 | 0.8327 | 0.001302 | 0.03005 | 19.94 |
| 2,505,572,352 | phase3_subwords | 639 | 0.8326 | 0.001294 | 0.02775 | 20.00 |
| 2,555,904,000 | phase3_subwords | 671 | 0.8317 | 0.001286 | 0.08260 | 16.87 |
| 2,606,235,648 | phase3_subwords | 703 | 0.8317 | 0.001278 | 0.04533 | 20.16 |
| 2,656,567,296 | phase3_subwords | 735 | 0.8321 | 0.001270 | 0.09150 | 20.44 |
| 2,706,898,944 | phase3_subwords | 767 | 0.8317 | 0.001262 | 0.09042 | 20.26 |
| 2,757,230,592 | phase3_subwords | 799 | 0.8324 | 0.001253 | 0.08277 | 20.09 |
| 2,807,562,240 | phase3_subwords | 831 | 0.8305 | 0.001245 | 0.04099 | 19.73 |
| 2,857,893,888 | phase3_subwords | 863 | 0.8313 | 0.001236 | 0.06566 | 20.07 |
| 2,908,225,536 | phase3_subwords | 895 | 0.8305 | 0.001228 | 0.05181 | 20.14 |
| 2,958,557,184 | phase3_subwords | 927 | 0.8290 | 0.001219 | 0.07490 | 20.13 |
| 2,997,878,784 | phase3_subwords | 952 | 0.8290 | 0.001212 | 0.05548 | 19.99 |
| 3,048,210,432 | phase4_interleaved | 31 | 0.8378 | 0.001203 | 0.02488 | 11.04 |
| 3,098,542,080 | phase4_interleaved | 63 | 0.8368 | 0.001194 | 0.04529 | 20.13 |
| 3,148,873,728 | phase4_interleaved | 95 | 0.8360 | 0.001185 | 0.03142 | 20.16 |
| 3,199,205,376 | phase4_interleaved | 127 | 0.8354 | 0.001175 | 0.03528 | 19.68 |
| 3,249,537,024 | phase4_interleaved | 159 | 0.8341 | 0.001166 | 0.06235 | 19.91 |
| 3,299,868,672 | phase4_interleaved | 191 | 0.8344 | 0.001156 | 0.02308 | 19.64 |
| 3,350,200,320 | phase4_interleaved | 223 | 0.8335 | 0.001147 | 0.07099 | 19.67 |
| 3,400,531,968 | phase4_interleaved | 255 | 0.8342 | 0.001137 | 0.02216 | 20.12 |
| 3,450,863,616 | phase4_interleaved | 287 | 0.8317 | 0.001127 | 0.03452 | 20.15 |
| 3,501,195,264 | phase4_interleaved | 319 | 0.8322 | 0.001118 | 0.05207 | 20.06 |
| 3,551,526,912 | phase4_interleaved | 351 | 0.8327 | 0.001108 | 0.04474 | 16.68 |
| 3,601,858,560 | phase4_interleaved | 383 | 0.8330 | 0.001098 | 0.04295 | 20.01 |
| 3,652,190,208 | phase4_interleaved | 415 | 0.8311 | 0.001088 | 0.01447 | 20.07 |
| 3,702,521,856 | phase4_interleaved | 447 | 0.8304 | 0.001077 | 0.06409 | 20.11 |
| 3,752,853,504 | phase4_interleaved | 479 | 0.8295 | 0.001067 | 0.07740 | 20.39 |
| 3,803,185,152 | phase4_interleaved | 511 | 0.8297 | 0.001057 | 0.05966 | 20.09 |
| 3,853,516,800 | phase4_interleaved | 543 | 0.8300 | 0.001047 | 0.02221 | 20.29 |
| 3,903,848,448 | phase4_interleaved | 575 | 0.8293 | 0.001036 | 0.04611 | 20.28 |
| 3,954,180,096 | phase4_interleaved | 607 | 0.8291 | 0.001026 | 0.02810 | 20.46 |
| 4,004,511,744 | phase4_interleaved | 639 | 0.8289 | 0.001015 | 0.03735 | 20.48 |
| 4,054,843,392 | phase4_interleaved | 671 | 0.8286 | 0.001005 | 0.06608 | 16.94 |
| 4,105,175,040 | phase4_interleaved | 703 | 0.8285 | 0.000994 | 0.03526 | 20.34 |
| 4,155,506,688 | phase4_interleaved | 735 | 0.8285 | 0.000984 | 0.03498 | 20.41 |
| 4,205,838,336 | phase4_interleaved | 767 | 0.8288 | 0.000973 | 0.04204 | 20.34 |
| 4,256,169,984 | phase4_interleaved | 799 | 0.8276 | 0.000962 | 0.01782 | 20.44 |
| 4,306,501,632 | phase4_interleaved | 831 | 0.8270 | 0.000951 | 0.01976 | 20.54 |
| 4,356,833,280 | phase4_interleaved | 863 | 0.8270 | 0.000940 | 0.03437 | 20.39 |
| 4,407,164,928 | phase4_interleaved | 895 | 0.8271 | 0.000930 | 0.03821 | 20.51 |
| 4,457,496,576 | phase4_interleaved | 927 | 0.8267 | 0.000919 | 0.03696 | 20.40 |
| 4,507,828,224 | phase4_interleaved | 959 | 0.8256 | 0.000908 | 0.02848 | 20.60 |
| 4,558,159,872 | phase4_interleaved | 991 | 0.8265 | 0.000897 | 0.03713 | 17.06 |
| 4,608,491,520 | phase4_interleaved | 1023 | 0.8259 | 0.000886 | 0.04742 | 20.46 |
| 4,658,823,168 | phase4_interleaved | 1055 | 0.8250 | 0.000875 | 0.01408 | 20.55 |
| 4,709,154,816 | phase4_interleaved | 1087 | 0.8243 | 0.000864 | 0.05503 | 20.55 |
| 4,759,486,464 | phase4_interleaved | 1119 | 0.8252 | 0.000853 | 0.02794 | 20.51 |
| 4,809,818,112 | phase4_interleaved | 1151 | 0.8253 | 0.000842 | 0.03706 | 20.58 |
| 4,860,149,760 | phase4_interleaved | 1183 | 0.8240 | 0.000831 | 0.04296 | 20.48 |
| 4,910,481,408 | phase4_interleaved | 1215 | 0.8239 | 0.000820 | 0.05295 | 20.48 |
| 4,960,813,056 | phase4_interleaved | 1247 | 0.8233 | 0.000809 | 0.03488 | 20.47 |
| 4,996,988,928 | phase4_interleaved | 1270 | 0.8246 | 0.000801 | 0.05387 | 20.00 |
| 5,047,320,576 | phase5_sentences | 15 | 0.7824 | 0.000790 | 0.04541 | 10.20 |
| 5,097,652,224 | phase5_sentences | 31 | 0.7719 | 0.000779 | 0.02197 | 19.59 |
| 5,147,983,872 | phase5_sentences | 47 | 0.7676 | 0.000767 | 0.02103 | 19.55 |
| 5,198,315,520 | phase5_sentences | 63 | 0.7645 | 0.000756 | 0.01376 | 19.64 |
| 5,248,647,168 | phase5_sentences | 79 | 0.7637 | 0.000745 | 0.02652 | 19.59 |
| 5,298,978,816 | phase5_sentences | 95 | 0.7613 | 0.000734 | 0.02623 | 19.50 |
| 5,349,310,464 | phase5_sentences | 111 | 0.7575 | 0.000723 | 0.01783 | 19.55 |
| 5,399,642,112 | phase5_sentences | 127 | 0.7560 | 0.000712 | 0.01988 | 19.75 |
| 5,449,973,760 | phase5_sentences | 143 | 0.7552 | 0.000701 | 0.01482 | 19.55 |
| 5,500,305,408 | phase5_sentences | 159 | 0.7531 | 0.000690 | 0.01419 | 19.66 |
| 5,550,637,056 | phase5_sentences | 175 | 0.7547 | 0.000680 | 0.03474 | 16.31 |
| 5,600,968,704 | phase5_sentences | 191 | 0.7524 | 0.000669 | 0.02945 | 19.74 |
| 5,651,300,352 | phase5_sentences | 207 | 0.7518 | 0.000658 | 0.02651 | 19.73 |
| 5,701,632,000 | phase5_sentences | 223 | 0.7527 | 0.000647 | 0.01970 | 19.74 |
| 5,751,963,648 | phase5_sentences | 239 | 0.7517 | 0.000636 | 0.02237 | 19.77 |
| 5,802,295,296 | phase5_sentences | 255 | 0.7512 | 0.000625 | 0.01543 | 19.51 |
| 5,852,626,944 | phase5_sentences | 271 | 0.7503 | 0.000615 | 0.03397 | 19.68 |
| 5,902,958,592 | phase5_sentences | 287 | 0.7477 | 0.000604 | 0.02025 | 19.28 |
| 5,953,290,240 | phase5_sentences | 303 | 0.7482 | 0.000593 | 0.01841 | 19.47 |
| 6,003,621,888 | phase5_sentences | 319 | 0.7497 | 0.000583 | 0.02512 | 19.39 |
| 6,053,953,536 | phase5_sentences | 335 | 0.7499 | 0.000572 | 0.03625 | 16.30 |
| 6,104,285,184 | phase5_sentences | 351 | 0.7473 | 0.000562 | 0.02884 | 19.56 |
| 6,154,616,832 | phase5_sentences | 367 | 0.7442 | 0.000552 | 0.01856 | 19.70 |
| 6,204,948,480 | phase5_sentences | 383 | 0.7445 | 0.000541 | 0.03291 | 19.72 |
| 6,255,280,128 | phase5_sentences | 399 | 0.7450 | 0.000531 | 0.01414 | 19.70 |
| 6,305,611,776 | phase5_sentences | 415 | 0.7474 | 0.000521 | 0.02381 | 19.73 |
| 6,355,943,424 | phase5_sentences | 431 | 0.7478 | 0.000511 | 0.01766 | 19.56 |
| 6,406,275,072 | phase5_sentences | 447 | 0.7470 | 0.000501 | 0.02091 | 19.72 |
| 6,456,606,720 | phase5_sentences | 463 | 0.7455 | 0.000491 | 0.03754 | 19.75 |
| 6,506,938,368 | phase5_sentences | 479 | 0.7467 | 0.000481 | 0.03319 | 19.74 |
| 6,557,270,016 | phase5_sentences | 495 | 0.7448 | 0.000471 | 0.02425 | 16.44 |
| 6,607,601,664 | phase5_sentences | 511 | 0.7464 | 0.000461 | 0.04418 | 19.77 |
| 6,657,933,312 | phase5_sentences | 527 | 0.7472 | 0.000452 | 0.02241 | 19.65 |
| 6,708,264,960 | phase5_sentences | 543 | 0.7437 | 0.000442 | 0.02333 | 19.62 |
| 6,758,596,608 | phase5_sentences | 559 | 0.7454 | 0.000433 | 0.02973 | 19.70 |
| 6,808,928,256 | phase5_sentences | 575 | 0.7463 | 0.000423 | 0.02182 | 19.52 |
| 6,859,259,904 | phase5_sentences | 591 | 0.7421 | 0.000414 | 0.02341 | 19.46 |
| 6,909,591,552 | phase5_sentences | 607 | 0.7433 | 0.000405 | 0.02571 | 19.66 |
| 6,959,923,200 | phase5_sentences | 623 | 0.7420 | 0.000396 | 0.02515 | 19.56 |
| 7,010,254,848 | phase5_sentences | 639 | 0.7408 | 0.000387 | 0.01741 | 19.57 |
| 7,060,586,496 | phase5_sentences | 655 | 0.7384 | 0.000378 | 0.02923 | 16.38 |
| 7,110,918,144 | phase5_sentences | 671 | 0.7434 | 0.000369 | 0.04140 | 19.40 |
| 7,161,249,792 | phase5_sentences | 687 | 0.7420 | 0.000360 | 0.03836 | 19.28 |
| 7,211,581,440 | phase5_sentences | 703 | 0.7437 | 0.000352 | 0.02437 | 19.30 |
| 7,261,913,088 | phase5_sentences | 719 | 0.7411 | 0.000343 | 0.01877 | 19.19 |
| 7,312,244,736 | phase5_sentences | 735 | 0.7417 | 0.000335 | 0.01686 | 19.47 |
| 7,362,576,384 | phase5_sentences | 751 | 0.7423 | 0.000327 | 0.01969 | 19.74 |
| 7,412,908,032 | phase5_sentences | 767 | 0.7443 | 0.000319 | 0.01621 | 19.62 |
| 7,463,239,680 | phase5_sentences | 783 | 0.7431 | 0.000311 | 0.02082 | 19.77 |
| 7,494,696,960 | phase5_sentences | 793 | 0.7422 | 0.000306 | 0.01561 | 19.78 |
| 7,545,028,608 | phase6_paragraphs | 15 | 0.7564 | 0.000298 | 0.04383 | 10.05 |
| 7,595,360,256 | phase6_paragraphs | 31 | 0.7579 | 0.000290 | 0.01721 | 19.19 |
| 7,645,691,904 | phase6_paragraphs | 47 | 0.7556 | 0.000283 | 0.01135 | 19.57 |
| 7,696,023,552 | phase6_paragraphs | 63 | 0.7560 | 0.000276 | 0.01853 | 19.50 |
| 7,746,355,200 | phase6_paragraphs | 79 | 0.7539 | 0.000268 | 0.01562 | 19.70 |
| 7,796,686,848 | phase6_paragraphs | 95 | 0.7485 | 0.000261 | 0.02892 | 19.63 |
| 7,847,018,496 | phase6_paragraphs | 111 | 0.7476 | 0.000254 | 0.02817 | 19.78 |
| 7,897,350,144 | phase6_paragraphs | 127 | 0.7455 | 0.000247 | 0.01277 | 19.54 |
| 7,947,681,792 | phase6_paragraphs | 143 | 0.7477 | 0.000241 | 0.02886 | 19.70 |
| 7,998,013,440 | phase6_paragraphs | 159 | 0.7510 | 0.000234 | 0.01676 | 19.78 |
| 8,048,345,088 | phase6_paragraphs | 175 | 0.7538 | 0.000228 | 0.01764 | 16.42 |
| 8,098,676,736 | phase6_paragraphs | 191 | 0.7524 | 0.000221 | 0.01163 | 19.77 |
| 8,149,008,384 | phase6_paragraphs | 207 | 0.7526 | 0.000215 | 0.02739 | 19.79 |
| 8,199,340,032 | phase6_paragraphs | 223 | 0.7518 | 0.000209 | 0.04298 | 19.56 |
| 8,249,671,680 | phase6_paragraphs | 239 | 0.7527 | 0.000203 | 0.02097 | 19.45 |
| 8,300,003,328 | phase6_paragraphs | 255 | 0.7546 | 0.000197 | 0.01298 | 19.36 |
| 8,350,334,976 | phase6_paragraphs | 271 | 0.7538 | 0.000192 | 0.01075 | 19.71 |
| 8,400,666,624 | phase6_paragraphs | 287 | 0.7525 | 0.000187 | 0.01315 | 19.71 |
| 8,450,998,272 | phase6_paragraphs | 303 | 0.7509 | 0.000181 | 0.01650 | 19.72 |
| 8,501,329,920 | phase6_paragraphs | 319 | 0.7500 | 0.000176 | 0.01617 | 19.76 |
| 8,551,661,568 | phase6_paragraphs | 335 | 0.7495 | 0.000171 | 0.02330 | 16.44 |
| 8,601,993,216 | phase6_paragraphs | 351 | 0.7472 | 0.000166 | 0.02813 | 19.77 |
| 8,652,324,864 | phase6_paragraphs | 367 | 0.7458 | 0.000162 | 0.02376 | 19.75 |
| 8,702,656,512 | phase6_paragraphs | 383 | 0.7461 | 0.000157 | 0.01221 | 19.70 |
| 8,752,988,160 | phase6_paragraphs | 399 | 0.7489 | 0.000153 | 0.02454 | 19.76 |
| 8,803,319,808 | phase6_paragraphs | 415 | 0.7446 | 0.000149 | 0.03646 | 19.74 |
| 8,853,651,456 | phase6_paragraphs | 431 | 0.7445 | 0.000145 | 0.01813 | 19.74 |
| 8,903,983,104 | phase6_paragraphs | 447 | 0.7428 | 0.000141 | 0.03008 | 19.73 |
| 8,954,314,752 | phase6_paragraphs | 463 | 0.7431 | 0.000137 | 0.02418 | 19.74 |
| 9,004,646,400 | phase6_paragraphs | 479 | 0.7430 | 0.000134 | 0.02668 | 19.62 |
| 9,054,978,048 | phase6_paragraphs | 495 | 0.7440 | 0.000131 | 0.02240 | 16.43 |
| 9,105,309,696 | phase6_paragraphs | 511 | 0.7465 | 0.000127 | 0.01528 | 19.70 |
| 9,155,641,344 | phase6_paragraphs | 527 | 0.7457 | 0.000124 | 0.01578 | 19.62 |
| 9,205,972,992 | phase6_paragraphs | 543 | 0.7475 | 0.000122 | 0.01191 | 18.90 |
| 9,256,304,640 | phase6_paragraphs | 559 | 0.7492 | 0.000119 | 0.01044 | 19.02 |
| 9,306,636,288 | phase6_paragraphs | 575 | 0.7477 | 0.000117 | 0.01614 | 19.61 |
| 9,356,967,936 | phase6_paragraphs | 591 | 0.7487 | 0.000114 | 0.01870 | 19.23 |
| 9,407,299,584 | phase6_paragraphs | 607 | 0.7505 | 0.000112 | 0.01929 | 19.51 |
| 9,457,631,232 | phase6_paragraphs | 623 | 0.7483 | 0.000110 | 0.01437 | 19.72 |
| 9,507,962,880 | phase6_paragraphs | 639 | 0.7478 | 0.000108 | 0.01876 | 19.69 |
| 9,558,294,528 | phase6_paragraphs | 655 | 0.7481 | 0.000107 | 0.02307 | 16.41 |
| 9,608,626,176 | phase6_paragraphs | 671 | 0.7452 | 0.000105 | 0.01600 | 19.78 |
| 9,658,957,824 | phase6_paragraphs | 687 | 0.7433 | 0.000104 | 0.02046 | 19.82 |
| 9,709,289,472 | phase6_paragraphs | 703 | 0.7425 | 0.000103 | 0.01511 | 19.60 |
| 9,759,621,120 | phase6_paragraphs | 719 | 0.7436 | 0.000102 | 0.01428 | 19.69 |
| 9,809,952,768 | phase6_paragraphs | 735 | 0.7440 | 0.000101 | 0.01898 | 19.66 |
| 9,860,284,416 | phase6_paragraphs | 751 | 0.7451 | 0.000101 | 0.01440 | 19.75 |
| 9,910,616,064 | phase6_paragraphs | 767 | 0.7457 | 0.000100 | 0.02632 | 19.62 |
| 9,960,947,712 | phase6_paragraphs | 783 | 0.7478 | 0.000100 | 0.01431 | 19.75 |
| 9,992,404,992 | phase6_paragraphs | 793 | 0.7446 | 0.000100 | 0.01253 | 19.78 |

## Saturation reading

Phase-end validation ranges from **0.7472** to **0.8947 bits/bit** across the six environments. The per-phase loss is measured on a fresh, held-out stream built with the same environment recipe, so a flat or rising phase-end loss is the saturation signal we are looking for.

A useful saturation check is the ratio of the last two phase-end losses. If it is near 1.0 while the corpus diversity and noise keep increasing, the model has stopped converting new data into lower loss under this recipe.

## Cross-phase evaluation

Each checkpoint is scored on every phase validation stream. This exposes specialisation and forgetting: the diagonal is the phase the checkpoint just trained; off-diagonal cells show retained or lost skill.

| Checkpoint | Bits | phase1_letters | phase2_bytes | phase3_subwords | phase4_interleaved | phase5_sentences | phase6_paragraphs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| phase1_letters.pt | 499,384,320 | 0.8947 | 0.9749 | 1.0023 | 1.0053 | 0.9909 | 0.9914 |
| phase2_bytes.pt | 1,498,939,392 | 0.8869 | 0.8087 | 0.8607 | 0.8751 | 0.8248 | 0.8484 |
| phase3_subwords.pt | 2,997,878,784 | 0.9806 | 0.8298 | 0.8297 | 0.8400 | 0.7891 | 0.8138 |
| phase4_interleaved.pt | 4,996,988,928 | 0.9954 | 0.8341 | 0.8273 | 0.8242 | 0.7962 | 0.8291 |
| phase5_sentences.pt | 7,494,696,960 | 0.9939 | 0.8411 | 0.8321 | 0.8431 | 0.7472 | 0.7688 |
| phase6_paragraphs.pt | 9,992,404,992 | 0.9991 | 0.8644 | 0.8559 | 0.8842 | 0.7581 | 0.7567 |

The final checkpoint ranges from **0.7567** to **0.9991 bits/bit** across the six held-out phase streams. A wide spread is the price of sequential phase training without replay.

## Notes

- The learner never sees token IDs, word boundaries, labels, or source IDs.
- Every phase is built from untouched random bits plus payload fragments with variable gaps.
- `phase_val` streams are disjoint from training documents and use a different seed.
- The byte probes ask the model to rank the next byte among 256 candidates from a 128-bit context.
- This is a single seed, one GPU, and a fixed recipe; it is not a scaling law.
