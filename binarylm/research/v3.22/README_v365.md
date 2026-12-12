# v3.65 native predictive distillation
v3.64 CPU known-checkpoint reproduction exact: 50M recovery
1.8365880275, 128M control 1.8329569609 BPB, parity 0 across
all laws. Adapted test still active at publication. No CUDA
certification of hybrid runner. User reports actual v3.42 T4
50M native chunk 1 3.417721 -> 2.863138 BPB on first 16384
validation bits, 3408.83 bits/s, all gates passed. Different
checkpoint and shorter panel than CPU results. Preserve user's
GPU run and checkpoint unchanged.

v3.65 asks whether acquired experience can improve neural
weights instead of requiring external evidence at inference.
Actual v3.56 recovery checkpoints 50/128M. Fixed promoted
v3.63 teacher, training-only disjoint span at 700000000 bits
(after 512M acquisition ends 629762048), 524288 bits.
Teacher distributions precomputed causally, immutable weights
and dictionary checks; both arms generate exactly the same
targets and record fingerprints. Student initialized from
same native weights and Adam history. Control native CE;
distillation 50/50 genuine CE and soft teacher CE, same auxiliary
loss, optimizer/update count and data. Temperature1. No new
native parameters, no target leakage, no greedy. Compare native
alone on same two 65536-bit legacy and WikiText panels as
prior clean benchmark; eight unconstrained samples. No outer
operators at student evaluation. The teacher has additional
training-derived evidence; student may not be able to absorb
all of it. Distillation loss is not proof of transfer. Promote
only if native held-out loss improves relative to matched
control and generation/legacy regression acceptable. Teacher
targets not generated from validation. No independent test.
CPU full-size runs launched; CUDA mode code not yet verified.
