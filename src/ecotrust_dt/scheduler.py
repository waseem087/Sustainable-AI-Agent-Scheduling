"""Multi-objective fail-closed scheduler supporting fair baselines and paired ablations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Literal, Tuple
import random
import time

from .audit import FlushMode, HashChainedAuditLog
from .digital_twin import LightweightDigitalTwin, TwinMode
from .models import AIRequest, PlacementDecision, SiteState
from .policy_filter import HardPolicyFilter

ArmName = Literal[
    "A1_round_robin",
    "A1b_dt_no_policy",
    "B1_pol_local_count",
    "B1b_local_est",
    "B2_jsq_policy",
    "B3_p2c_policy",
    "A2_current_policy",
    "A3_no_midpoint",
    "A3_midpoint_only",
    "A3_queue_only",
    "A3_ecotrust_dt",
    "A4_stale_dt",
    "A4_noisy_dt",
    "A5_carbon_only",
    "A5_water_only",
]

VALID_ARMS = (
    "A1_round_robin",
    "A1b_dt_no_policy",
    "B1_pol_local_count",
    "B1b_local_est",
    "B2_jsq_policy",
    "B3_p2c_policy",
    "A2_current_policy",
    "A3_no_midpoint",
    "A3_midpoint_only",
    "A3_queue_only",
    "A3_ecotrust_dt",
    "A4_stale_dt",
    "A4_noisy_dt",
    "A5_carbon_only",
    "A5_water_only",
)

# Fixed domain-calibrated reference upper bounds (eliminates dynamic min-max rank reversal & RTT blow-up)
CI_REF_MAX = 750.0   # gCO2e / kWh (coal-heavy grid ceiling)
WI_REF_MAX = 25.0    # L / kWh (stress-adjusted cooling + indirect water ceiling)
PRICE_REF_MAX = 0.25 # USD / kWh (peak EU surge ceiling)


@dataclass
class SchedulerConfig:
    arm: ArmName = "A3_ecotrust_dt"
    horizon_steps: int = 5
    stale_lag: int = 10
    noise_std_frac: float = 0.25
    seed: int = 40
    enable_audit: bool = True
    polled_telemetry_mode: bool = False
    polled_drought_drift: bool = False
    audit_jsonl_path: str | Path | None = None
    audit_flush_mode: FlushMode = "memory"
    audit_fsync_every: int = 100
    tie_break_eps: float = 0.0
    quote_rtt_s: float = 0.0

    def __post_init__(self) -> None:
        if self.arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm {self.arm!r}; expected one of {VALID_ARMS}")


class EcoTrustScheduler:
    """Executes paired scheduling arms over identical arrivals and telemetry."""

    def __init__(self, sites: Dict[str, SiteState], config: SchedulerConfig) -> None:
        self.sites = sites
        self.config = config
        self._rr_idx = 0
        self._rng = random.Random(config.seed + 7919)
        self._site_ids = list(sites.keys())
        self._polled_queue_s: Dict[str, float] = {}
        self._polled_free_slots: Dict[str, int] = {}
        self._polled_drought: Dict[str, bool] = {}

        # FIX: A5_carbon_only and A5_water_only now use live state-sync ("lookahead")
        # so single-objective ablations cleanly isolate objective weights.
        twin_mode: TwinMode = "current"
        if config.arm in (
            "A1b_dt_no_policy",
            "A3_ecotrust_dt",
            "B2_jsq_policy",
            "B3_p2c_policy",
            "A5_carbon_only",
            "A5_water_only",
        ):
            twin_mode = "lookahead"
        elif config.arm == "B1_pol_local_count":
            twin_mode = "local_count"
        elif config.arm == "B1b_local_est":
            twin_mode = "local_est"
        elif config.arm == "A3_no_midpoint":
            twin_mode = "sync_no_trend"
        elif config.arm == "A3_midpoint_only":
            twin_mode = "midpoint_only"
        elif config.arm == "A3_queue_only":
            twin_mode = "queue_only"
        elif config.arm == "A4_stale_dt":
            twin_mode = "stale"
        elif config.arm == "A4_noisy_dt":
            twin_mode = "noisy"

        self.twin = LightweightDigitalTwin(
            horizon_steps=config.horizon_steps,
            mode=twin_mode,
            stale_lag=config.stale_lag,
            noise_std_frac=config.noise_std_frac,
            seed=config.seed,
        )
        self.audit = (
            HashChainedAuditLog(
                jsonl_path=config.audit_jsonl_path,
                flush_mode=config.audit_flush_mode,
                fsync_every=config.audit_fsync_every,
            )
            if config.enable_audit
            else None
        )
        self.decisions: List[PlacementDecision] = []
        self.decision_times_ms: List[float] = []

    def close(self) -> None:
        if self.audit is not None:
            self.audit.close()

    @staticmethod
    def _unpack_weights(weights: Tuple[float, ...]) -> Tuple[float, float, float, float, float]:
        """Normalize 5-tuple (a,b,g,d,z) or 6-tuple (a,b,g,d,e,z) -> 5-tuple merging e into g."""
        w_sum = sum(weights)
        norm = [w / w_sum for w in weights]
        if len(norm) == 5:
            return (norm[0], norm[1], norm[2], norm[3], norm[4])
        # Fold redundant queue weight e into unified latency/queue headroom term g
        return (norm[0], norm[1], norm[2] + norm[4], norm[3], norm[5])

    def sync_telemetry(self, now_s: float) -> None:
        self.twin.sync_step(self.sites, now_s)
        if self.config.polled_telemetry_mode:
            self._polled_queue_s = {
                sid: self.twin.polled_wait(sid) for sid in self.sites
            }
            self._polled_free_slots = {
                sid: st.free_slots(now_s) for sid, st in self.sites.items()
            }
        if self.config.polled_drought_drift:
            self._polled_drought = {
                sid: st.drought_restricted for sid, st in self.sites.items()
            }

    def schedule_request(
        self,
        req: AIRequest,
        now_s: float,
        env_lookup: Callable[[str, float], Tuple[float, float]] | None = None,
        drought_override_map: Dict[str, bool] | None = None,
        commit_check: Callable[[str], Tuple[float, List[str]]] | None = None,
    ) -> PlacementDecision:
        t0 = time.perf_counter()
        arm = self.config.arm
        if commit_check is not None and (arm != "A3_ecotrust_dt" or self.config.quote_rtt_s):
            raise ValueError("Delayed commitment requires EcoTrust without the client-only quote delay")

        # A1_round_robin: standard hardware-fit cluster RR (no governance policy, no sustainability)
        if arm == "A1_round_robin":
            feasible, rejected = HardPolicyFilter.hardware_feasible_sites(req, self.sites)
            if not feasible:
                chosen = None
            else:
                chosen = feasible[self._rr_idx % len(feasible)]
                self._rr_idx += 1
            return self._finalize_decision(req, chosen, feasible, rejected, {}, now_s, t0, env_lookup)

        preds = {
            sid: self.twin.predict_site(
                sid,
                st,
                now_s,
                polled_queue_s=self._polled_queue_s.get(sid) if self.config.polled_telemetry_mode else None,
                polled_free_slots=self._polled_free_slots.get(sid) if self.config.polled_telemetry_mode else None,
                est_service_s=req.est_service_s,
            )
            for sid, st in self.sites.items()
        }
        pred_waits = {sid: preds[sid]["queue_wait_s"] for sid in self.sites}

        # Polled arms (A2, A4s) see polled drought state when drought drift is enabled;
        # callers may also pass drought_override_map to model WAN policy-propagation lag.
        drought_override = (
            drought_override_map
            if drought_override_map is not None
            else (
                self._polled_drought
                if (self.config.polled_drought_drift and arm in ("A2_current_policy", "A4_stale_dt"))
                else None
            )
        )

        if arm == "A1b_dt_no_policy":
            # Hardware fit only (separating GPU OOMs cleanly from governance violations)
            feasible, rejected = HardPolicyFilter.hardware_feasible_sites(req, self.sites)
        else:
            feasible, rejected = HardPolicyFilter.filter_sites(
                req,
                self.sites,
                now_s,
                predicted_waits_s=pred_waits,
                enforce_slo_filter=True,
                drought_override=drought_override,
            )
            if not feasible:
                feasible, rejected = HardPolicyFilter.filter_sites(
                    req,
                    self.sites,
                    now_s,
                    predicted_waits_s=pred_waits,
                    enforce_slo_filter=False,
                    drought_override=drought_override,
                )

        if not feasible:
            return self._finalize_decision(req, None, feasible, rejected, preds, now_s, t0, env_lookup)

        # Credible baseline B2: Join-Shortest-Queue + Hard Policy (ties broken by carbon+water)
        if arm == "B2_jsq_policy":
            chosen = min(
                feasible,
                key=lambda sid: (
                    round(preds[sid]["queue_wait_s"], 3),
                    preds[sid]["carbon_intensity"] / CI_REF_MAX + preds[sid]["water_intensity"] / WI_REF_MAX,
                    sid,
                ),
            )
            return self._finalize_decision(req, chosen, feasible, rejected, preds, now_s, t0, env_lookup)

        # Credible baseline B3: Power-of-Two-Choices + Hard Policy
        # Sample 2 sites from feasible set
        if arm == "B3_p2c_policy":
            if len(feasible) <= 2:
                pair = list(feasible)
            else:
                pair = self._rng.sample(feasible, 2)
            # Joint latency and environmental score on the sampled pair.
            chosen = min(
                pair,
                key=lambda sid: (
                    0.50 * min(1.0, (self.sites[sid].spec.base_latency_s.get(req.src_region, 0.05)
                                     + preds[sid]["queue_wait_s"] + req.est_service_s) / req.slo_seconds)
                    + 0.25 * min(1.0, preds[sid]["carbon_intensity"] / CI_REF_MAX)
                    + 0.25 * min(1.0, preds[sid]["water_intensity"] / WI_REF_MAX),
                    sid,
                ),
            )
            return self._finalize_decision(req, chosen, feasible, rejected, preds, now_s, t0, env_lookup)

        # Scale-invariant 5-term EcoScore (no min-max RTT blow-up, no queue triple-counting)
        if arm == "A5_carbon_only":
            alpha, beta, gamma, delta, zeta = (1.0, 0.0, 0.0, 0.0, 0.0)
        elif arm == "A5_water_only":
            alpha, beta, gamma, delta, zeta = (0.0, 1.0, 0.0, 0.0, 0.0)
        else:
            alpha, beta, gamma, delta, zeta = self._unpack_weights(req.weights)

        scores: Dict[str, float] = {}
        for sid in feasible:
            st = self.sites[sid]
            pr = preds[sid]
            net_s = st.spec.base_latency_s.get(req.src_region, 0.05)
            c_norm = min(1.0, pr["carbon_intensity"] / CI_REF_MAX)
            w_norm = min(1.0, pr["water_intensity"] / WI_REF_MAX)
            l_norm = min(1.5, (net_s + pr["queue_wait_s"] + req.est_service_s) / req.slo_seconds)
            p_norm = min(1.0, pr["price"] / PRICE_REF_MAX)
            r_norm = min(1.0, pr["risk"])
            score = alpha * c_norm + beta * w_norm + gamma * l_norm + delta * p_norm + zeta * r_norm
            if self.config.tie_break_eps > 0.0:
                score += self._rng.uniform(0.0, self.config.tie_break_eps)
            scores[sid] = score

        chosen = min(feasible, key=lambda sid: (scores[sid], sid))
        # A synchronous simulation hook advances policy state before any reservation.
        delay = 0.0
        if commit_check is not None:
            commit_s, reasons = commit_check(chosen)
            if commit_s < now_s:
                raise ValueError("Commitment precedes selection")
            delay = commit_s - now_s
            now_s = commit_s
            if reasons:
                rejected[chosen] = reasons
                chosen = None
        return self._finalize_decision(req, chosen, feasible, rejected, preds, now_s, t0, env_lookup,
                                       commit_delay_s=delay)

    def _finalize_decision(
        self,
        req: AIRequest,
        chosen: str | None,
        feasible: List[str],
        rejected: Dict[str, List[str]],
        preds: Dict[str, Dict[str, float]],
        now_s: float,
        t0: float,
        env_lookup: Callable[[str, float], Tuple[float, float]] | None = None,
        commit_delay_s: float = 0.0,
    ) -> PlacementDecision:
        if chosen is None:
            dec = PlacementDecision(
                request_id=req.request_id,
                step=req.arrival_step,
                selected_site=None,
                feasible_sites=feasible,
                rejected_reasons=rejected,
                queue_wait_s=0.0,
                network_latency_s=0.0,
                service_time_s=0.0,
                total_latency_s=0.0,
                slo_met=False,
                predicted_carbon=0.0,
                actual_carbon=0.0,
                predicted_water=0.0,
                actual_water=0.0,
                predicted_queue_wait_s=0.0,
                cost=0.0,
                policy_violation=False,
                violation_categories=[],
                hardware_oom=False,
            )
        else:
            st = self.sites[chosen]
            net_s = st.spec.base_latency_s.get(req.src_region, 0.05) + commit_delay_s
            # Update scheduler-local tracker using ESTIMATED duration (decoupled from ground truth)
            self.twin.record_local_dispatch(chosen, now_s, req.est_service_s)
            # Ground-truth cluster executes with TRUE service_time_s
            q_wait = st.reserve_slot(now_s, req.service_time_s)
            # Additional client-visible attestation round trip, outside the GPU queue.
            if HardPolicyFilter.needs_attestation(req):
                net_s += self.config.quote_rtt_s
            total_lat = net_s + q_wait + req.service_time_s
            if env_lookup is not None:
                exec_mid_s = now_s + q_wait + 0.5 * req.service_time_s
                actual_ci, actual_wi = env_lookup(chosen, exec_mid_s)
            else:
                actual_ci, actual_wi = st.carbon_intensity, st.water_intensity

            actual_c = req.energy_kwh * actual_ci
            actual_w = req.energy_kwh * actual_wi
            cost = req.energy_kwh * st.spec.base_price_per_kwh * st.price_multiplier
            pr = preds.get(chosen, {})
            pred_c = req.energy_kwh * pr.get("carbon_intensity", st.carbon_intensity)
            pred_w = req.energy_kwh * pr.get("water_intensity", st.water_intensity)
            pred_q = pr.get("queue_wait_s", q_wait)

            gov_viols, hw_oom = HardPolicyFilter.audit_ground_truth(req, st)
            violation = len(gov_viols) > 0

            self.twin.record_feedback(pred_c, actual_c, pred_w, actual_w, pred_q, q_wait)
            dec = PlacementDecision(
                request_id=req.request_id,
                step=req.arrival_step,
                selected_site=chosen,
                feasible_sites=feasible,
                rejected_reasons=rejected,
                queue_wait_s=q_wait,
                network_latency_s=net_s,
                service_time_s=req.service_time_s,
                total_latency_s=total_lat,
                slo_met=(total_lat <= req.slo_seconds),
                predicted_carbon=pred_c,
                actual_carbon=actual_c,
                predicted_water=pred_w,
                actual_water=actual_w,
                predicted_queue_wait_s=pred_q,
                cost=cost,
                policy_violation=violation,
                violation_categories=gov_viols,
                hardware_oom=hw_oom,
            )

        if self.audit is not None:
            self.audit.append(
                request_id=req.request_id,
                step=req.arrival_step,
                data_class=req.data_class.value,
                feasible_sites=feasible,
                rejected_count=len(rejected),
                selected_site=dec.selected_site,
                slo_met=dec.slo_met,
                policy_violation=dec.policy_violation,
                predicted_carbon=dec.predicted_carbon,
                actual_carbon=dec.actual_carbon,
                predicted_water=dec.predicted_water,
                actual_water=dec.actual_water,
            )

        self.decisions.append(dec)
        self.decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return dec
