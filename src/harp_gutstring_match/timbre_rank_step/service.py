"""Micro-batch ranking gradient accumulator with clipping, decay, and epoch fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math
from typing import Iterable, Sequence

from harp_gutstring_match.octave_shard_sum.contracts import MICRO_SCALE
from harp_gutstring_match.tension_pitch_norm.contracts import NormalizedStringFeature

from .contracts import (
    OptimizerPolicy,
    RankingWeights,
    StagedGradientSummary,
    StaleEpochError,
    WeightStepResult,
)

_QUANT_12 = Decimal("0.000000000001")
_SCALE_DEC = Decimal(MICRO_SCALE)
_ONE_UNIT = Decimal("1")
_ZERO = Decimal("0")


def _safe_sigmoid(score: Decimal) -> Decimal:
    """Overflow/underflow-safe logistic probability in Decimal precision."""
    val = float(score)
    if val >= 0.0:
        if val > 60.0:
            return Decimal("1.000000000000")
        z = math.exp(-val)
        prob = 1.0 / (1.0 + z)
    else:
        if val < -60.0:
            return Decimal("0.000000000000")
        z = math.exp(val)
        prob = z / (1.0 + z)
    return Decimal(f"{prob:.12f}")


def _to_micro(val: Decimal) -> int:
    with localcontext() as ctx:
        ctx.prec = 34
        return int((val * _SCALE_DEC).quantize(_ONE_UNIT, rounding=ROUND_HALF_EVEN))


class TimbreRankOptimizer:
    """Batch-invariant fixed-point micro-batch gradient accumulator for string ranking."""

    def __init__(
        self,
        initial_weights: RankingWeights | None = None,
        policy: OptimizerPolicy | None = None,
    ) -> None:
        self._weights = initial_weights or RankingWeights()
        self._policy = policy or OptimizerPolicy()
        self._active_epoch: int = 0
        self._step_index: int = 0
        self._staged_grad_micro: list[int] = [0, 0, 0, 0]
        self._staged_count: int = 0

    @property
    def weights(self) -> RankingWeights:
        """Return current active ranking weights."""
        return self._weights

    @property
    def active_epoch(self) -> int:
        """Return current active fencing epoch."""
        return self._active_epoch

    @property
    def step_index(self) -> int:
        """Return completed optimizer step count."""
        return self._step_index

    def staged_summary(self) -> StagedGradientSummary:
        """Return immutable snapshot of staged micro-batch gradient buffers."""
        return StagedGradientSummary(
            epoch_id=self._active_epoch,
            staged_count=self._staged_count,
            staged_grad_micro=(
                self._staged_grad_micro[0],
                self._staged_grad_micro[1],
                self._staged_grad_micro[2],
                self._staged_grad_micro[3],
            ),
        )

    def current_learning_rate(self) -> Decimal:
        """Compute step-decay scheduled learning rate."""
        pol = self._policy
        exponent = self._step_index // max(1, pol.decay_every)
        with localcontext() as ctx:
            ctx.prec = 34
            return (pol.initial_lr * (pol.decay_rate ** exponent)).quantize(_QUANT_12)

    def listwise_probabilities(self, raw_scores: Sequence[float]) -> tuple[float, ...]:
        """Compute overflow/underflow-safe normalized listwise probabilities."""
        if not raw_scores:
            return ()
        finite_scores = [float(s) for s in raw_scores]
        max_s = max(finite_scores)
        shifted = [math.exp(max(-700.0, s - max_s)) for s in finite_scores]
        denom = sum(shifted)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(finite_scores)
            return tuple(uniform for _ in finite_scores)
        return tuple(val / denom for val in shifted)

    def accumulate_micro_batch(
        self,
        epoch_id: int,
        features: Iterable[NormalizedStringFeature],
    ) -> StagedGradientSummary:
        """Accumulate exact integer micro-gradients for a micro-batch."""
        if epoch_id != self._active_epoch:
            raise StaleEpochError(
                f"Micro-batch epoch {epoch_id} does not match active epoch {self._active_epoch}"
            )
        w_tuple = self._weights.as_tuple()
        with localcontext() as ctx:
            ctx.prec = 34
            for feat in features:
                f_vec = feat.feature_vector()
                raw_score = (
                    w_tuple[0] * f_vec[0]
                    + w_tuple[1] * f_vec[1]
                    + w_tuple[2] * f_vec[2]
                    + w_tuple[3] * f_vec[3]
                )
                pred_prob = _safe_sigmoid(raw_score)
                err = pred_prob - feat.relevance_label
                for idx in range(4):
                    self._staged_grad_micro[idx] += _to_micro(err * f_vec[idx])
                self._staged_count += 1
        return self.staged_summary()

    def _project_simplex(self, raw_weights: Sequence[Decimal]) -> RankingWeights:
        """Floor weights for numerical stability and renormalize onto the unit simplex."""
        floor = self._policy.min_weight_floor
        with localcontext() as ctx:
            ctx.prec = 34
            floored = [max(floor, w) for w in raw_weights]
            total = sum(floored, _ZERO)
            normed = [(w / total).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN) for w in floored]
            drift = Decimal("1.000000000000") - sum(normed, _ZERO)
            normed[0] = (normed[0] + drift).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
            return RankingWeights(
                tension=normed[0],
                decay=normed[1],
                humidity=normed[2],
                varnish=normed[3],
            )

    def step(self, epoch_id: int, next_epoch_id: int | None = None) -> WeightStepResult:
        """Apply norm-clipped, step-decayed weight update and clear staged buffer."""
        if epoch_id != self._active_epoch:
            raise StaleEpochError(
                f"Step epoch {epoch_id} does not match active epoch {self._active_epoch}"
            )
        prev_weights = self._weights
        lr = self.current_learning_rate()
        count = self._staged_count

        if count == 0:
            if next_epoch_id is not None:
                self._active_epoch = next_epoch_id
            return WeightStepResult(
                epoch_id=self._active_epoch,
                step_index=self._step_index,
                learning_rate=lr,
                raw_grad_norm=_ZERO.quantize(_QUANT_12),
                clipped=False,
                sample_count=0,
                previous_weights=prev_weights,
                updated_weights=prev_weights,
            )

        with localcontext() as ctx:
            ctx.prec = 34
            denom = _SCALE_DEC * Decimal(count)
            mean_grads = [Decimal(g) / denom for g in self._staged_grad_micro]
            sq_norm = sum((g * g for g in mean_grads), _ZERO)
            grad_norm = sq_norm.sqrt() if sq_norm > _ZERO else _ZERO
            clipped = False
            if grad_norm > self._policy.max_grad_norm and grad_norm > _ZERO:
                scale = self._policy.max_grad_norm / grad_norm
                mean_grads = [g * scale for g in mean_grads]
                clipped = True

            current_vec = prev_weights.as_tuple()
            updated_raw = [current_vec[i] - lr * mean_grads[i] for i in range(4)]
            new_weights = self._project_simplex(updated_raw)

        self._weights = new_weights
        self._step_index += 1
        self._staged_grad_micro = [0, 0, 0, 0]
        self._staged_count = 0
        if next_epoch_id is not None:
            self._active_epoch = next_epoch_id

        return WeightStepResult(
            epoch_id=self._active_epoch,
            step_index=self._step_index,
            learning_rate=lr,
            raw_grad_norm=grad_norm.quantize(_QUANT_12),
            clipped=clipped,
            sample_count=count,
            previous_weights=prev_weights,
            updated_weights=new_weights,
        )

    def advance_epoch(self, new_epoch_id: int) -> None:
        """Advance active epoch fence when committing without a weight step."""
        if new_epoch_id < self._active_epoch:
            raise StaleEpochError(
                f"Cannot advance backward from {self._active_epoch} to {new_epoch_id}"
            )
        self._active_epoch = new_epoch_id

    def rollback_to_epoch(
        self,
        target_epoch: int,
        restored_weights: RankingWeights,
        restored_step_index: int = 0,
    ) -> int:
        """Atomically purge staged micro-gradients and restore weights to target_epoch."""
        if target_epoch < 0:
            raise ValueError("target_epoch must be >= 0")
        purged_samples = self._staged_count
        self._staged_grad_micro = [0, 0, 0, 0]
        self._staged_count = 0
        self._weights = restored_weights
        self._step_index = max(0, restored_step_index)
        self._active_epoch = target_epoch
        return purged_samples
