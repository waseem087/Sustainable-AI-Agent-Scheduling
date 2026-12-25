"""In-flight state synchronizer with decoupled runtime estimation & execution-aligned lookahead."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Literal
import random

from .models import SiteState

TwinMode = Literal["lookahead", "midpoint_only", "queue_only", "sync_no_trend", "current", "local_count", "local_est", "stale", "noisy"]
VALID_TWIN_MODES = ("lookahead", "midpoint_only", "queue_only", "sync_no_trend", "current", "local_count", "local_est", "stale", "noisy")


@dataclass
class SiteHistory:
    carbon: Deque[float] = field(default_factory=lambda: deque(maxlen=15))
    water: Deque[float] = field(default_factory=lambda: deque(maxlen=15))
    queue_wait: Deque[float] = field(default_factory=lambda: deque(maxlen=15))
    free_slots: Deque[int] = field(default_factory=lambda: deque(maxlen=15))
    price: Deque[float] = field(default_factory=lambda: deque(maxlen=15))
    outage_ema: float = 0.0
    carbon_ema: float | None = None
    water_ema: float | None = None
    queue_ema: float | None = None


class LightweightDigitalTwin:
    """In-flight GPU state synchronizer with execution-midpoint trend projection and MAE feedback.

    Crucially, this tracker NEVER reads exact ground-truth future slot completion times
    between telemetry polls; instead, it maintains its own estimated slot table updated with
    scheduler-estimated durations (subject to LLM output-length error) and reconciles against
    cluster state on periodic heartbeats.
    """

    def __init__(
        self,
        horizon_steps: int = 5,
        ema_alpha: float = 0.40,
        trend_beta: float = 0.25,
        mode: TwinMode = "lookahead",
        stale_lag: int = 10,
        noise_std_frac: float = 0.25,
        seed: int = 40,
        mean_service_prior_s: float = 12.0,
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
        self.mean_service_prior_s = mean_service_prior_s
        self._rng = random.Random(seed)
        self.histories: Dict[str, SiteHistory] = {}

        # Decoupled scheduler-local estimated slot tables (reconciled on periodic heartbeats)
        self._est_slots: Dict[str, List[float]] = {}
        # Lightweight dispatch counter for fair Pol-LocalCount baseline (no runtime estimates)
        self._local_dispatched: Dict[str, int] = {}
        self._local_overflow_work_s: Dict[str, float] = {}
        self._polled_q: Dict[str, float] = {}
        self._polled_free: Dict[str, int] = {}

        # Feedback error accumulators
        self.n_feedback = 0
        self.abs_err_carbon = 0.0
        self.abs_err_water = 0.0
        self.abs_err_queue = 0.0

    def sync_step(self, sites: Dict[str, SiteState], now_s: float) -> None:
        """Reconcile tracker state against cluster telemetry heartbeat at now_s."""
        for site_id, state in sites.items():
            h = self.histories.setdefault(site_id, SiteHistory())
            free_now = state.free_slots(now_s)

            # Reconcile estimated slots against current cluster heartbeat snapshot:
            # At heartbeat, cluster reports which slots are currently occupied (not exact future
            # completion times if jobs are still running; use current occupancy + prior remaining
            # or reconciled snapshot). Here heartbeat reconciles completed slots (t <= now_s)
            # while keeping active estimated finish times clamped to >= now_s.
            prev_est = self._est_slots.get(site_id)
            cap = state.spec.gpu_capacity
            q_wait = self.observable_wait(state, now_s, free_now)
            if prev_est is None or len(prev_est) != cap:
                self._est_slots[site_id] = [now_s + q_wait] * (cap - free_now) + [now_s] * free_now
            else:
                # Reconcile exact free count reported by heartbeat without peeking at true future times
                busy_true = cap - free_now
                sorted_est = sorted(prev_est, reverse=True)  # largest remaining first
                reconciled: List[float] = []
                for idx in range(cap):
                    if idx < busy_true:
                        # Still busy on cluster: ensure finish time is strictly in the future
                        reconciled.append(max(now_s + 0.5, sorted_est[idx]))
                    else:
                        # Cluster confirms slot is free now
                        reconciled.append(now_s)
                self._est_slots[site_id] = reconciled

            self._local_dispatched[site_id] = 0
            self._local_overflow_work_s[site_id] = 0.0
            self._polled_q[site_id] = q_wait
            self._polled_free[site_id] = free_now

            h.carbon.append(state.carbon_intensity)
            h.water.append(state.water_intensity)
            h.queue_wait.append(q_wait)
            h.free_slots.append(free_now)
            h.price.append(state.spec.base_price_per_kwh * state.price_multiplier)

            h.outage_ema = 0.2 * (0.0 if state.available else 1.0) + 0.8 * h.outage_ema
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

    def record_local_dispatch(self, site_id: str, now_s: float, est_duration_s: float) -> None:
        """Advance scheduler-local estimated slot state without inspecting ground-truth SiteState."""
        disp = self._local_dispatched.get(site_id, 0) + 1
        self._local_dispatched[site_id] = disp
        if disp > self._polled_free.get(site_id, 0):
            self._local_overflow_work_s[site_id] = self._local_overflow_work_s.get(site_id, 0.0) + max(0.0, est_duration_s)
        slots = self._est_slots.get(site_id)
        if not slots:
            return
        idx = min(range(len(slots)), key=lambda i: slots[i])
        start_s = max(now_s, slots[idx])
        slots[idx] = start_s + max(0.0, est_duration_s)

    def observable_wait(self, state: SiteState, now_s: float, free_now: int) -> float:
        if free_now:
            return 0.0
        # Fixed half-job residual plus the visible backlog, divided by parallelism.
        return self.mean_service_prior_s * (state.queued_jobs(now_s) + 0.5) / state.spec.gpu_capacity

    def polled_wait(self, site_id: str) -> float:
        return self._polled_q[site_id]

    def _est_queue_wait_s(self, site_id: str, now_s: float, fallback_state: SiteState) -> float:
        slots = self._est_slots.get(site_id)
        if not slots:
            return self.observable_wait(fallback_state, now_s, fallback_state.free_slots(now_s))
        return max(0.0, min(slots) - now_s)

    def _est_free_slots(self, site_id: str, now_s: float, fallback_state: SiteState) -> int:
        slots = self._est_slots.get(site_id)
        if not slots:
            return fallback_state.free_slots(now_s)
        return sum(1 for t in slots if t <= now_s)

    def _forecast_series(
        self,
        series: Deque[float],
        ema_val: float | None,
        current: float,
        horizon_min: float,
    ) -> float:
        if self.mode in ("current", "local_count", "local_est", "sync_no_trend") or len(series) < 2:
            return current
        if self.mode == "stale":
            idx = max(0, len(series) - 1 - self.stale_lag)
            return series[idx]
        if self.mode == "noisy":
            sigma = abs(current) * self.noise_std_frac
            if sigma <= 0.0:
                return current
            return max(0.0, current + self._rng.gauss(0.0, sigma))

        # Execution-aligned damped linear projection:
        # When horizon_min -> 0 (uncongested immediate execution), smoothly collapses to current.
        h_eff = max(0.0, min(float(self.horizon_steps), horizon_min))
        if h_eff <= 0.05:
            return current
        vals = list(series)
        recent_slope = (vals[-1] - vals[max(0, len(vals) - 4)]) / max(1, min(3, len(vals) - 1))
        anchor = ema_val if ema_val is not None else vals[-1]
        blend = min(0.35, 0.07 * h_eff)
        pred = (1.0 - blend) * vals[-1] + blend * anchor + self.trend_beta * recent_slope * h_eff
        return max(0.0, pred)

    def predict_site(
        self,
        site_id: str,
        state: SiteState,
        now_s: float,
        polled_queue_s: float | None = None,
        polled_free_slots: int | None = None,
        est_service_s: float = 10.0,
    ) -> Dict[str, float]:
        """Predict execution-window carbon, water, queue wait, price, and operational risk."""
        cap = max(1, state.spec.gpu_capacity)
        est_q = self._est_queue_wait_s(site_id, now_s, state)
        est_free = self._est_free_slots(site_id, now_s, state)

        current_p = state.spec.base_price_per_kwh * state.price_multiplier
        h = self.histories.get(site_id)
        if h is None:
            return {
                "carbon_intensity": state.carbon_intensity,
                "water_intensity": state.water_intensity,
                "queue_wait_s": polled_queue_s if (polled_queue_s is not None and self.mode == "current") else est_q,
                "price": current_p,
                "risk": 0.0 if state.available else 1.0,
            }

        # Determine queue wait & free slots strictly according to mode (fixing A4s live-slot leak
        # and A4n zero-queue 1.0 s noise floor bug)
        if self.mode == "current":
            pred_q = polled_queue_s if polled_queue_s is not None else est_q
            obs_free = polled_free_slots if polled_free_slots is not None else est_free
        elif self.mode == "local_count":
            # Fair reactive baseline: knows polled snapshot + number of jobs it dispatched since poll
            base_q = polled_queue_s if polled_queue_s is not None else est_q
            base_free = polled_free_slots if polled_free_slots is not None else est_free
            dispatched = self._local_dispatched.get(site_id, 0)
            obs_free = max(0, base_free - dispatched)
            overflow = max(0, dispatched - base_free)
            pred_q = base_q + (overflow * self.mean_service_prior_s) / cap
        elif self.mode == "local_est":
            # Intermediate baseline: polled snapshot + local counter using noisy per-request est_service_s (no slot table, no trend)
            base_q = polled_queue_s if polled_queue_s is not None else est_q
            base_free = polled_free_slots if polled_free_slots is not None else est_free
            dispatched = self._local_dispatched.get(site_id, 0)
            obs_free = max(0, base_free - dispatched)
            pred_q = base_q + self._local_overflow_work_s.get(site_id, 0.0) / cap
        elif self.mode in ("sync_no_trend", "midpoint_only"):
            # Slot-tracking ablation without Eq. (2) midpoint/queue trend projection
            pred_q = est_q
            obs_free = est_free
        elif self.mode == "stale":
            idx = max(0, len(h.queue_wait) - 1 - self.stale_lag)
            pred_q = h.queue_wait[idx]
            f_idx = max(0, len(h.free_slots) - 1 - self.stale_lag)
            obs_free = h.free_slots[f_idx] if h.free_slots else 0
        elif self.mode == "noisy":
            # Strictly proportional Gaussian perturbation (zero noise when est_q == 0)
            sigma_q = abs(est_q) * self.noise_std_frac
            pred_q = max(0.0, est_q + self._rng.gauss(0.0, sigma_q)) if sigma_q > 0.0 else est_q
            obs_free = est_free
        else:
            # Lookahead / synchronized state mode: execution-aligned queue + mild trend cushion
            trend_q = self._forecast_series(h.queue_wait, h.queue_ema, est_q, horizon_min=1.0)
            pred_q = max(est_q, 0.85 * est_q + 0.15 * trend_q)
            obs_free = est_free

        # Execution-midpoint horizon (minutes): aligns forecast horizon with actual job execution!
        exec_horizon_min = (pred_q + 0.5 * max(0.0, est_service_s)) / 60.0
        if self.mode == "queue_only":
            pred_ci, pred_wi = state.carbon_intensity, state.water_intensity
        else:
            pred_ci = self._forecast_series(h.carbon, h.carbon_ema, state.carbon_intensity, exec_horizon_min)
            pred_wi = self._forecast_series(h.water, h.water_ema, state.water_intensity, exec_horizon_min)

        if not state.available:
            risk = 1.0
        else:
            free_ratio = obs_free / cap
            congestion_risk = max(0.0, min(1.0, 1.0 - free_ratio))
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


# Clean alias matching the reframed systems terminology
StateSynchronizer = LightweightDigitalTwin
