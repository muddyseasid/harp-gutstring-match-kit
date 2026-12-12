"""Offset-invariant median-centered normalizer with epoch-fenced octave profiles."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from harp_gutstring_match.string_pool_slice.contracts import (
    AcousticQuery,
    GutStringRecord,
)

from .contracts import (
    NormConfig,
    NormalizedStringFeature,
    OctaveFeatureProfile,
)

_QUANT_12 = Decimal("0.000000000001")
_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_HUNDRED = Decimal("100")


def _to_decimal(value: float | int | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


class TensionPitchNormalizer:
    """Compute offset-invariant octave profiles and deterministic acoustic features."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._active_epoch: int = 0
        self._epoch_profiles: dict[int, dict[int, OctaveFeatureProfile]] = {0: {}}

    @property
    def active_epoch(self) -> int:
        """Return current active fencing epoch."""
        return self._active_epoch

    @property
    def config(self) -> NormConfig:
        """Return normalization configuration."""
        return self._config

    def _median_and_rms(
        self,
        values: Sequence[Decimal],
    ) -> tuple[Decimal, Decimal, bool]:
        """Compute exact Decimal median and centered RMS without cancellation."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ordered = sorted(values)
            count = len(ordered)
            mid = count // 2
            if count % 2 == 1:
                med = ordered[mid]
            else:
                med = (ordered[mid - 1] + ordered[mid]) / _TWO

            sq_sum = _ZERO
            for val in ordered:
                diff = val - med
                sq_sum += diff * diff

            variance = sq_sum / Decimal(count)
            rms = variance.sqrt() if variance > _ZERO else _ZERO
            if rms <= self._config.zero_variance_eps:
                return med, self._config.default_scale, True
            return med, rms, False

    def fit_octave_profile(
        self,
        octave_band: int,
        records: Sequence[GutStringRecord],
    ) -> OctaveFeatureProfile:
        """Fit a shift-invariant profile for one octave, handling empty/constant pools."""
        filtered = [r for r in records if r.octave_band == octave_band]
        if not filtered:
            return OctaveFeatureProfile(
                octave_band=octave_band,
                sample_count=0,
                tension_median=_ZERO,
                tension_scale=self._config.default_scale,
                decay_median=_ZERO,
                decay_scale=self._config.default_scale,
                is_empty=True,
                is_zero_variance=True,
            )

        tensions = [_to_decimal(r.working_tension_kg) for r in filtered]
        decays = [_to_decimal(r.harmonic_decay_ms) for r in filtered]
        t_med, t_scale, t_const = self._median_and_rms(tensions)
        d_med, d_scale, d_const = self._median_and_rms(decays)
        return OctaveFeatureProfile(
            octave_band=octave_band,
            sample_count=len(filtered),
            tension_median=t_med,
            tension_scale=t_scale,
            decay_median=d_med,
            decay_scale=d_scale,
            is_empty=False,
            is_zero_variance=t_const and d_const,
        )

    def fit_all_octaves(
        self,
        records: Sequence[GutStringRecord],
    ) -> dict[int, OctaveFeatureProfile]:
        """Fit offset-invariant profiles grouped by octave band."""
        octaves = sorted({r.octave_band for r in records})
        return {oct_band: self.fit_octave_profile(oct_band, records) for oct_band in octaves}

    def pin_epoch_profiles(
        self,
        epoch_id: int,
        profiles: dict[int, OctaveFeatureProfile],
    ) -> None:
        """Pin immutable octave reference profiles for a specific epoch."""
        if epoch_id < self._active_epoch:
            raise ValueError(
                f"Cannot pin stale epoch {epoch_id} behind active epoch {self._active_epoch}"
            )
        self._active_epoch = epoch_id
        self._epoch_profiles[epoch_id] = dict(profiles)

    def get_profile(self, octave_band: int) -> OctaveFeatureProfile | None:
        """Look up pinned profile for the current active epoch."""
        current_map = self._epoch_profiles.get(self._active_epoch, {})
        return current_map.get(octave_band)

    def reset_to_epoch(self, target_epoch: int) -> None:
        """Atomically drop profiles from epochs newer than target_epoch."""
        if target_epoch < 0:
            raise ValueError("target_epoch must be >= 0")
        stale_keys = [ep for ep in self._epoch_profiles if ep > target_epoch]
        for ep in stale_keys:
            del self._epoch_profiles[ep]
        self._epoch_profiles.setdefault(target_epoch, {})
        self._active_epoch = target_epoch

    def _varnish_match(self, rec_varnish: str, pref_varnish: str) -> Decimal:
        if rec_varnish == pref_varnish:
            return _ONE
        pair = {rec_varnish, pref_varnish}
        if pair == {"raw", "light_oil"} or pair == {"light_oil", "double_lacquer"}:
            return Decimal("0.55")
        return Decimal("0.20")

    def normalize_record(
        self,
        record: GutStringRecord,
        query: AcousticQuery,
        profile: OctaveFeatureProfile | None = None,
    ) -> NormalizedStringFeature:
        """Produce deterministic standardized compliance features for one candidate."""
        active_profile = profile if profile is not None else self.get_profile(record.octave_band)
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            rec_t = _to_decimal(record.working_tension_kg)
            rec_d = _to_decimal(record.harmonic_decay_ms)
            qry_t = _to_decimal(query.target_tension_kg)
            qry_d = _to_decimal(query.target_decay_ms)

            if active_profile is not None and not active_profile.is_empty:
                t_z = (rec_t - active_profile.tension_median) / active_profile.tension_scale
                d_z = (rec_d - active_profile.decay_median) / active_profile.decay_scale
                qry_t_z = (qry_t - active_profile.tension_median) / active_profile.tension_scale
                qry_d_z = (qry_d - active_profile.decay_median) / active_profile.decay_scale
                t_gap = abs(t_z - qry_t_z)
                d_gap = abs(d_z - qry_d_z)
            else:
                t_z = (rec_t - qry_t) / self._config.fallback_tension_span
                d_z = (rec_d - qry_d) / self._config.fallback_decay_span
                t_gap = abs(t_z)
                d_gap = abs(d_z)

            t_comp = (_ONE / (_ONE + t_gap)).quantize(_QUANT_12)
            d_comp = (_ONE / (_ONE + d_gap)).quantize(_QUANT_12)

            hum_diff = abs(
                _to_decimal(record.hall_humidity_pct) - _to_decimal(query.hall_humidity_pct)
            )
            hum_raw = _ONE - (hum_diff / _HUNDRED)
            h_comp = max(_ZERO, min(_ONE, hum_raw)).quantize(_QUANT_12)
            v_comp = self._varnish_match(record.varnish_code, query.preferred_varnish).quantize(
                _QUANT_12
            )

            return NormalizedStringFeature(
                req_seq=record.req_seq,
                string_sku=record.string_sku,
                octave_band=record.octave_band,
                lot_id=record.lot_id,
                tension_z=t_z.quantize(_QUANT_12),
                decay_z=d_z.quantize(_QUANT_12),
                tension_compliance=t_comp,
                decay_compliance=d_comp,
                humidity_compliance=h_comp,
                varnish_compliance=v_comp,
                relevance_label=_to_decimal(record.relevance_label).quantize(_QUANT_12),
            )

    def normalize_batch(
        self,
        records: Iterable[GutStringRecord],
        query: AcousticQuery,
        profiles: dict[int, OctaveFeatureProfile] | None = None,
    ) -> list[NormalizedStringFeature]:
        """Standardize a batch of candidates in canonical key order."""
        ordered = sorted(records, key=lambda r: r.canonical_key())
        results: list[NormalizedStringFeature] = []
        for rec in ordered:
            prof = profiles.get(rec.octave_band) if profiles is not None else None
            results.append(self.normalize_record(rec, query, profile=prof))
        return results
