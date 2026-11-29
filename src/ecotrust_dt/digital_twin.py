"""Lightweight Digital Twin: state snapshot, short-horizon predictor, and feedback MAE."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Literal
import random

from .models import SiteState

TwinMode = Literal["lookahead", "current", "stale", "noisy"]


@dataclass
class SiteHistory:
    carbon: Deque[float] = field(default_factory=lambda: deque(maxlen=15))
    water: Deque[float] = field(default_factory=lambda: deque(maxlen=15))
    queue_wait: Deque[float] = field(default_factory=lambda: deque(maxlen=15))
    price: Deque[float] = field(default_factory=lambda: deque(maxlen=15))
    outage_ema: float = 0.0
    carbon_ema: float | None = None
    water_ema: float | None = None
    queue_ema: float | None = None


VALID_TWIN_MODES = ("lookahead", "current", "stale", "noisy")


class LightweightDigitalTwin:
    """Continuously synchronized Digital Twin with short-horizon Holt/EMA lookahead."""

    def __init__(
        self,
        horizon_steps: int = 5,
        ema_alpha: float = 0.40,
        trend_beta: float = 0.25,
        mode: TwinMode = "lookahead",
        stale_lag: int = 10,
        noise_std_frac: float = 0.25,
        seed: int = 40,
    ) -> None:
        if mode not in VALID_TWIN_MODES:
            raise ValueError(f"Invalid twin mode {mode!r}; expected one of {VALID_TWIN_MODES}")
        if horizon_steps < 0:
            raise ValueError(f"horizon_steps must be >= 0, got {horizon_steps}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if trend_beta < 0.0:
            raise ValueError(f"trend_beta must be >= 0, got {trend_beta}")
        if stale_lag < 0:
            raise ValueError(f"stale_lag must be >= 0, got {stale_lag}")
        if noise_std_frac < 0.0:
            raise ValueError(f"noise_std_frac must be >= 0, got {noise_std_frac}")
        self.horizon_steps = horizon_steps
        self.ema_alpha = ema_alpha
        self.trend_beta = trend_beta
        self.mode = mode
        self.stale_lag = stale_lag
        self.noise_std_frac = noise_std_frac
        self._rng = random.Random(seed)
        self.histories: Dict[str, SiteHistory] = {}

        # Feedback error accumulators
        self.n_feedback = 0
        self.abs_err_carbon = 0.0
        self.abs_err_water = 0.0
        self.abs_err_queue = 0.0

    def sync_step(self, sites: Dict[str, SiteState], now_s: float) -> None:
        """Synchronize twin state snapshot S_i(t) from live site telemetry."""
        for site_id, state in sites.items():
            h = self.histories.setdefault(site_id, SiteHistory())
            q_wait = state.estimated_queue_wait_s(now_s)
            h.carbon.append(state.carbon_intensity)
            h.water.append(state.water_intensity)
            h.queue_wait.append(q_wait)
            h.price.append(state.spec.base_price_per_kwh * state.price_multiplier)

            h.outage_ema = (
                0.2 * (0.0 if state.available else 1.0) + 0.8 * h.outage_ema
            )
            h.carbon_ema = (
                state.carbon_intensity
                if h.carbon_ema is None
                else self.ema_alpha * state.carbon_intensity + (1.0 - self.ema_alpha) * h.carbon_ema
            )
            h.water_ema = (
                state.water_intensity
                if h.water_ema is None
                else self.ema_alpha * state.water_intensity + (1.0 - self.ema_alpha) * h.water_ema
            )
            h.queue_ema = (
                q_wait
                if h.queue_ema is None
                else self.ema_alpha * q_wait + (1.0 - self.ema_alpha) * h.queue_ema
            )

    def _forecast_series(self, series: Deque[float], ema_val: float | None, current: float) -> float:
        if self.mode == "current" or len(series) < 2:
            return current
        if self.mode == "stale":
            idx = max(0, len(series) - 1 - self.stale_lag)
            return series[idx]
        if self.mode == "noisy":
            noise = self._rng.gauss(0.0, max(1e-6, abs(current) * self.noise_std_frac))
            return max(0.0, current + noise)

        # Lookahead: damped linear trend + EMA anchor over horizon
        vals = list(series)
        recent_slope = (vals[-1] - vals[max(0, len(vals) - 4)]) / max(1, min(3, len(vals) - 1))
        anchor = ema_val if ema_val is not None else vals[-1]
        # Damped lookahead over horizon_steps
        pred = 0.65 * vals[-1] + 0.35 * anchor + self.trend_beta * recent_slope * min(5, self.horizon_steps)
        return max(0.0, pred)

    def predict_site(
        self,
        site_id: str,
        state: SiteState,
        now_s: float,
        polled_queue_s: float | None = None,
        polled_free_slots: int | None = None,
    ) -> Dict[str, float]:
        """Predict near-future carbon intensity, water intensity, queue wait, price, and risk.

        When polled_queue_s / polled_free_slots are supplied (remote telemetry polling):
        - mode == "lookahead" (EcoTrust-DT) uses its synchronized virtual replica (live state)
          plus trend lookahead.
        - mode == "current" relies strictly on the last polled telemetry snapshot.
        - mode == "stale" uses the lagged history snapshot.
        - mode == "noisy" perturbs the virtual replica estimate with Gaussian noise.
        """
        live_q = state.estimated_queue_wait_s(now_s)
        live_free = state.free_slots(now_s)
        obs_q = polled_queue_s if (polled_queue_s is not None and self.mode == "current") else live_q
        obs_free = polled_free_slots if (polled_free_slots is not None and self.mode == "current") else live_free

        current_p = state.spec.base_price_per_kwh * state.price_multiplier
        h = self.histories.get(site_id)
        if h is None:
            return {
                "carbon_intensity": state.carbon_intensity,
                "water_intensity": state.water_intensity,
                "queue_wait_s": obs_q,
                "price": current_p,
                "risk": 0.0 if state.available else 1.0,
            }

        pred_ci = self._forecast_series(h.carbon, h.carbon_ema, state.carbon_intensity)
        pred_wi = self._forecast_series(h.water, h.water_ema, state.water_intensity)
        if self.mode == "current":
            pred_q = obs_q
        elif self.mode == "stale":
            pred_q = self._forecast_series(h.queue_wait, h.queue_ema, obs_q)
        elif self.mode == "noisy":
            noise = self._rng.gauss(0.0, max(1.0, abs(live_q) * self.noise_std_frac))
            pred_q = max(0.0, live_q + noise)
        else:
            # Lookahead: virtual replica live queue + queue growth trend
            trend_q = self._forecast_series(h.queue_wait, h.queue_ema, live_q)
            pred_q = max(live_q, 0.70 * live_q + 0.30 * trend_q)

        # Risk rises with utilization saturation and recent outage history
        if not state.available:
            risk = 1.0
        else:
            free_ratio = obs_free / max(1, state.spec.gpu_capacity)
            congestion_risk = max(0.0, 1.0 - free_ratio)
            risk = min(1.0, 0.7 * congestion_risk + 0.3 * h.outage_ema)

        return {
            "carbon_intensity": pred_ci,
            "water_intensity": pred_wi,
            "queue_wait_s": pred_q,
            "price": current_p,
            "risk": risk,
        }

    def record_feedback(
        self,
        pred_carbon: float,
        actual_carbon: float,
        pred_water: float,
        actual_water: float,
        pred_queue_s: float,
        actual_queue_s: float,
    ) -> None:
        self.n_feedback += 1
        self.abs_err_carbon += abs(actual_carbon - pred_carbon)
        self.abs_err_water += abs(actual_water - pred_water)
        self.abs_err_queue += abs(actual_queue_s - pred_queue_s)

    def mae_summary(self) -> Dict[str, float]:
        if self.n_feedback == 0:
            return {"mae_carbon": 0.0, "mae_water": 0.0, "mae_queue_s": 0.0}
        return {
            "mae_carbon": self.abs_err_carbon / self.n_feedback,
            "mae_water": self.abs_err_water / self.n_feedback,
            "mae_queue_s": self.abs_err_queue / self.n_feedback,
        }
