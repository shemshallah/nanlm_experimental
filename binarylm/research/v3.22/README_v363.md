# v3.62 promotion / v3.63 capacity-matched scaling
v3.62 all four success (48986037285). Clean WikiText:
50 control 1.882404, 50 recovery 1.882076,
128 control 1.881878, 128 recovery 1.885979 BPB.
19.17..19.92% vs matched v3.61; noisy WikiText 2.614..2.628.
Legacy dev regressed, so v3.62 is WikiText-specialized promotion;
v3.61 retained for general domain. UTF8 sample validity 6/8,
8/8,8/8,8/8 respectively, 128 recovery entirely printable ASCII,
not demonstrated coherent prose. All archived checkpoints/primes
confirmed available in run 48986037285, expire Jan 11 2027.
promoted362.load() restores trained v3.61 and verified original
calibrator, reconstructs 64M dictionary and checks exact hash.
Calibration artifact provenance and shape/finiteness checked;
calibrator content hash not independently pinned in v3.62 logs.

v3.63 extends exactly the same 64M dictionary to 536870912 bits
(512 Mi bits total, 8x), same nine orders, two-way tables and
2^19 slots, same memory capacity. 64M original span starts at
64000000, ends131108864. Additional 469762048 bits start160000000;
reset acquisition context at gap. Original calibration span
140000000..140065536 strictly disjoint; same calibration targets,
same optimizer and 737 parameters. New dictionary acquisition
chunked into 8388608 bits, no cross-gap fictitious context.
Both dictionaries read-only during evaluation; parent frozen.
Old 64M calibrator loaded from actual artifact, not refit.
Exact promoted path parity. Compare v3.61, v3.62, new 512M law,
global and 4/8-bit conditional arbitration over those three.
Arbitration updates only after genuine observations, freezes in
generation; query clocks evolve. Match prior 4 panels, 65536
bits/segment, 8 unconstrained prompts per 3 sampled modes.
Test all four actual trained checkpoints. Report evidence hashes,
calibration losses, validation and generation. No new neural
training, no validation fitting, no test split, no GPU changes.
In report names calibrated_small is 64M v3.62 and calibrated_large
is 512M v3.63. Capacity saturation may limit scaling benefit;
domain selector improvement pending. Target further reduction
and mitigate legacy regressions, not a claim of new measured gain.
