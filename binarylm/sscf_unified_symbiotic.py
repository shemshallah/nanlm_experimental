"""Symbiotic SSCF sidecar: shared predictive innovation, regime and reliability.

The incumbent remains the prediction anchor. PEMA-like event memory, ETS-like
segmentation, expert geometry and conditional reliability are not independent
logit add-ons: they share one causal innovation stream and one controller.

Prequential contract for every bit t:
  1. Build all proposals from x_t and state updated through t-1.
  2. Emit bounded correction to incumbent logit.
  3. Observe y_t, score the correction against the incumbent, then update all state.

This is a disposable research candidate, not a replacement checkpoint.
"""
from __future__ import annotations
import math
import numpy as np
from sscf_unified import SSCFUnifiedSystem, online_mix_adapt


class SSCFUnifiedSymbiotic(SSCFUnifiedSystem):
    VERSION = "symbiotic-v1"

    def __init__(self, *args, memory_capacity=192, memory_temperature=0.20,
                 memory_gain=0.10, linear_gain=0.08, max_correction=0.65,
                 hazard_gain=1.0, min_duration=16, max_duration=2048,
                 state_decay=0.995, learning_rate=0.003,
                 utility_rate=0.025, min_evidence=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.memory_capacity = int(memory_capacity)
        self.memory_temperature = float(memory_temperature)
        self.memory_gain = float(memory_gain)
        self.linear_gain = float(linear_gain)
        self.max_correction = float(max_correction)
        self.hazard_gain = float(hazard_gain)
        self.min_duration = int(min_duration)
        self.max_duration = int(max_duration)
        self.state_decay = float(state_decay)
        self.learning_rate = float(learning_rate)
        self.utility_rate = float(utility_rate)
        self.min_evidence = float(min_evidence)
        self.reset_symbiotic()

    def reset_symbiotic(self):
        self._w = None
        self._g = None
        self._keys = np.zeros((0, 8), np.float32)
        self._residuals = np.zeros(0, np.float32)
        self._memory_utility = np.zeros(0, np.float32)
        self._memory_age = np.zeros(0, np.int64)
        self._tick = 0
        self._duration = 0
        self._hazard_mass = 0.0
        self._surprise_ema = 0.0
        self._surprise_var = 0.25
        self._last_surprise = 0.0
        self._last_error = 0.0
        self._last_drift = 0.0
        self._prev_context = None
        # Small nonzero priors avoid a deadlocked controller: zero trust would
        # suppress proposals forever, leaving no counterfactual evidence to learn from.
        self._memory_trust = 0.25
        self._linear_trust = 0.25
        self._last_memory_delta = 0.0
        self._last_linear_delta = 0.0
        self._diag_count = 0
        self._diag_improved = 0
        self._diag_linear_helped = 0
        self._diag_memory_helped = 0
        self._diag_linear_active = 0
        self._diag_memory_active = 0
        self._diag_boundaries = 0
        self._diag_abs_correction = 0.0
        self._diag_abs_linear = 0.0
        self._diag_abs_memory = 0.0

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + math.exp(-float(np.clip(x, -24.0, 24.0))))

    @staticmethod
    def _prob_loss(logit, target):
        p = SSCFUnifiedSymbiotic._sigmoid(logit)
        return -math.log(max(p if target > 0.5 else 1.0 - p, 1e-9)), p

    def _expert_geometry(self, Xf, y, zbase, mask, wiki_bits, use_wiki_expert):
        """Reconstruct the same causal expert streams used by the incumbent router."""
        zb = np.asarray(zbase, np.float32)
        zs = (zb + Xf @ self.m3_warm_w).astype(np.float32)
        zo = online_mix_adapt(Xf, y, zb, mask, self.m3_warm_w, lr=self.online_lr)
        experts = [zs, zo, zb]
        if use_wiki_expert and wiki_bits is not None:
            experts.append(np.asarray(wiki_bits, np.float32))
        return np.stack(experts, axis=0)

    def _controller_features(self, x, z, expert_logits):
        # Compact, bounded state descriptor. No target-dependent values enter here.
        probs = 1.0 / (1.0 + np.exp(-np.clip(expert_logits, -12.0, 12.0)))
        pmean = float(np.mean(probs))
        disagreement = float(np.std(probs))
        spread = float(np.max(probs) - np.min(probs))
        xnorm = float(np.linalg.norm(x)) + 1e-6
        xn = x / xnorm
        # Eight-dimensional memory key: stable projections plus incumbent/expert state.
        n = len(xn)
        cuts = np.array_split(xn, 4)
        projections = [float(np.mean(c)) if len(c) else 0.0 for c in cuts]
        key = np.asarray([
            *projections,
            math.tanh(float(z)),
            pmean - 0.5,
            disagreement,
            spread,
        ], np.float32)
        key /= float(np.linalg.norm(key)) + 1e-6
        # The adaptive residual model uses the full feature vector and shared regime stats.
        f = np.concatenate((
            np.tanh(x / 3.0),
            np.asarray([
                math.tanh(float(z) / 3.0), disagreement, spread,
                self._surprise_ema / (1.0 + self._surprise_ema),
                self._last_error, self._last_drift,
            ], np.float32)
        )).astype(np.float32)
        return key, f, disagreement, spread

    def predict_bits(self, X, y, zbase, rawn=None, mask=None, ex=None, rss=None,
                     wiki_bits=None, use_wiki_expert=True):
        Xf = self._feature_matrix(X, rawn)
        yy = np.ascontiguousarray(np.asarray(y, np.float32).reshape(-1))
        zb = np.ascontiguousarray(np.asarray(zbase, np.float32).reshape(-1))
        incumbent = np.asarray(
            super().predict_bits(X, yy, zb, rawn=rawn, mask=mask, ex=ex, rss=rss,
                                 wiki_bits=wiki_bits, use_wiki_expert=use_wiki_expert),
            np.float32,
        )
        if len(incumbent) != len(yy):
            raise ValueError("Symbiotic sequence length mismatch")
        if mask is None:
            mask = (self.mask_from_evidence(ex, rss)
                    if ex is not None and rss is not None
                    else np.ones(len(yy), np.float32))
        mask = np.asarray(mask, np.float32).reshape(-1)
        if len(mask) != len(yy):
            raise ValueError("Symbiotic evidence-mask length mismatch")
        experts = self._expert_geometry(Xf, yy, zb, mask, wiki_bits, use_wiki_expert)
        out = np.empty_like(incumbent)

        for t in range(len(yy)):
            z = float(incumbent[t])
            x = Xf[t]
            key, feat, disagreement, spread = self._controller_features(x, z, experts[:, t])

            drift = (0.0 if self._prev_context is None else
                     float(np.clip(1.0 - key @ self._prev_context, 0.0, 2.0)))
            # ETS controls a shared boundary, not an independent output correction.
            std = math.sqrt(max(self._surprise_var, 1e-4))
            surprise_z = (self._last_surprise - self._surprise_ema) / std
            hazard = self._sigmoid(-3.0 + self.hazard_gain * surprise_z + 1.2 * drift)
            hazard = min(0.90, max(0.0, hazard))
            if self._duration >= self.max_duration:
                hazard = 1.0
            self._hazard_mass += hazard
            if self._duration >= self.min_duration and self._hazard_mass >= 1.0:
                self._hazard_mass -= 1.0
                # Consolidate/forget all learners together at a detected boundary.
                if self._w is not None:
                    self._w *= self.state_decay
                    self._g = np.maximum(self._g, 0.1)
                self._memory_utility *= self.state_decay
                self._memory_trust *= self.state_decay
                self._linear_trust *= self.state_decay
                self._duration = 0
                self._diag_boundaries += 1

            if self._w is None:
                self._w = np.zeros(len(feat), np.float32)
                self._g = np.ones(len(feat), np.float32) * 0.1

            # Proposals are computed before y[t] is read.
            linear_raw = float(feat @ self._w)
            linear_delta = float(np.clip(self.linear_gain * self._linear_trust * linear_raw,
                                         -self.max_correction, self.max_correction))
            memory_delta = 0.0
            retrieval_weights = None
            if len(self._keys) and mask[t] >= self.min_evidence:
                sims = self._keys @ key
                ages = np.maximum(0, self._tick - self._memory_age)
                scores = ((sims - 1.0) / max(self.memory_temperature, 1e-4)
                          + np.log(np.maximum(self._memory_utility, 1e-4))
                          - 0.015 * np.log1p(ages))
                scores -= float(np.max(scores))
                retrieval_weights = np.exp(np.clip(scores, -30.0, 0.0))
                retrieval_weights /= float(np.sum(retrieval_weights) + 1e-9)
                relevance = float(np.clip((float(np.max(sims)) - 0.20) / 0.60, 0.0, 1.0))
                retrieved = float(retrieval_weights @ self._residuals)
                memory_delta = float(np.clip(
                    self.memory_gain * self._memory_trust * relevance * retrieved,
                    -self.max_correction, self.max_correction))

            # Shared uncertainty gate: disagreement and drift reduce unsupported intervention.
            uncertainty = float(np.clip(1.0 - 0.45 * disagreement - 0.20 * drift, 0.15, 1.0))
            evidence_gate = float(np.clip(mask[t], 0.0, 1.0))
            correction = evidence_gate * uncertainty * (linear_delta + memory_delta)
            correction = float(np.clip(correction, -self.max_correction, self.max_correction))
            emitted = float(np.clip(z + correction, -12.0, 12.0))
            out[t] = emitted

            # Only now is the current target revealed.
            target = float(yy[t])
            loss0, p0 = self._prob_loss(z, target)
            loss1, p1 = self._prob_loss(emitted, target)
            improvement = float(np.clip(loss0 - loss1, -2.0, 2.0))
            # Overall reward is retained as a diagnostic aggregate; individual
            # gates below use their own counterfactual marginal contributions.
            # Counterfactual marginal credit prevents one helpful mechanism from
            # laundering another harmful mechanism's proposal.
            loss_without_linear, _ = self._prob_loss(float(np.clip(z + evidence_gate * uncertainty * memory_delta, -12.0, 12.0)), target)
            loss_without_memory, _ = self._prob_loss(float(np.clip(z + evidence_gate * uncertainty * linear_delta, -12.0, 12.0)), target)
            linear_improvement = float(np.clip(loss_without_linear - loss1, -2.0, 2.0))
            memory_improvement = float(np.clip(loss_without_memory - loss1, -2.0, 2.0))
            self._diag_count += 1
            self._diag_improved += int(improvement > 0.0)
            self._diag_linear_active += int(abs(linear_delta) > 1e-8)
            self._diag_memory_active += int(abs(memory_delta) > 1e-8)
            self._diag_linear_helped += int(linear_improvement > 0.0 and abs(linear_delta) > 1e-8)
            self._diag_memory_helped += int(memory_improvement > 0.0 and abs(memory_delta) > 1e-8)
            self._diag_abs_correction += abs(correction)
            self._diag_abs_linear += abs(linear_delta)
            self._diag_abs_memory += abs(memory_delta)

            # The shared innovation signal is decomposed into conditional marginal
            # contributions; each mechanism learns whether its addition helped.
            linear_reward = math.tanh(linear_improvement)
            memory_reward = math.tanh(memory_improvement)
            self._linear_trust = float(np.clip(
                0.9998 * self._linear_trust + self.utility_rate * linear_reward *
                (1.0 if abs(linear_delta) > 1e-8 else 0.25), 0.02, 1.0))
            self._memory_trust = float(np.clip(
                0.9998 * self._memory_trust + self.utility_rate * memory_reward *
                (1.0 if abs(memory_delta) > 1e-8 else 0.25), 0.02, 1.0))

            if mask[t] >= self.min_evidence:
                # Online residual learner: updates only after the emitted prediction.
                err = target - p1
                self._g = 0.999 * self._g + 0.001 * (feat * feat)
                self._w += self.learning_rate * err * feat / (np.sqrt(self._g) + 1e-4)
                np.clip(self._w, -1.5, 1.5, out=self._w)

                # Credit the exact pre-update retrieval neighborhood before any
                # capacity eviction or new write can shift memory indices.
                if retrieval_weights is not None and len(self._memory_utility):
                    n = min(len(retrieval_weights), len(self._memory_utility))
                    self._memory_utility[:n] = np.clip(
                        self._memory_utility[:n] * (1.0 + self.utility_rate * memory_improvement *
                                                    retrieval_weights[:n]), 0.02, 4.0)

                # PEMA stores residuals of the emitted prediction, with regime context.
                surprise = -math.log2(max(p1 if target > 0.5 else 1.0 - p1, 1e-9))
                if surprise > 0.75 and abs(err) > 0.025:
                    residual = float(np.clip((target - p1) / (p1 * (1.0 - p1) + 0.05), -3.0, 3.0))
                    self._keys = np.concatenate((self._keys, key[None]), axis=0)[-self.memory_capacity:]
                    self._residuals = np.concatenate((self._residuals, np.asarray([residual], np.float32)))[-self.memory_capacity:]
                    self._memory_utility = np.concatenate((
                        self._memory_utility,
                        np.asarray([max(0.05, 0.5 + max(0.0, memory_improvement))], np.float32)
                    ))[-self.memory_capacity:]
                    self._memory_age = np.concatenate((
                        self._memory_age, np.asarray([self._tick], np.int64)
                    ))[-self.memory_capacity:]

            # Shared lagged temporal statistics for the next bit.
            loss_bits = -math.log2(max(p1 if target > 0.5 else 1.0 - p1, 1e-9))
            delta = loss_bits - self._surprise_ema
            self._surprise_ema = 0.97 * self._surprise_ema + 0.03 * loss_bits
            self._surprise_var = 0.97 * self._surprise_var + 0.03 * delta * delta
            self._last_surprise = loss_bits
            self._last_error = float(np.clip(target - p1, -1.0, 1.0))
            self._last_drift = drift
            self._prev_context = key.copy()
            self._duration += 1
            self._tick += 1

        n = max(1, self._diag_count)
        self.last_diagnostics = {
            "bits": self._diag_count,
            "correction_improved_fraction": self._diag_improved / n,
            "linear_helped_fraction_when_active": self._diag_linear_helped / max(1, self._diag_linear_active),
            "memory_helped_fraction_when_active": self._diag_memory_helped / max(1, self._diag_memory_active),
            "mean_abs_correction": self._diag_abs_correction / n,
            "mean_abs_linear_proposal": self._diag_abs_linear / n,
            "mean_abs_memory_proposal": self._diag_abs_memory / n,
            "temporal_boundaries": self._diag_boundaries,
            "memory_entries": int(len(self._keys)),
            "linear_trust": float(self._linear_trust),
            "memory_trust": float(self._memory_trust),
        }
        return out

    def score_segment(self, *args, **kwargs):
        return super().score_segment(*args, **kwargs)
