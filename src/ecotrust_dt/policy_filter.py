"""Hard non-negotiable policy filter separating hardware fit from governance invariants."""

from __future__ import annotations

from typing import Dict, List, Tuple

from .models import AIRequest, DataClass, SiteState

GOVERNANCE_TAGS = ("residency_violation", "missing_attestation", "drought_restriction")
HARDWARE_TAGS = ("site_outage", "insufficient_gpu_memory")


class HardPolicyFilter:
    """Evaluates F(i, r) = HardwareFit(i,r) & Governance(i,r) & LatencySLO(i,r)."""

    @staticmethod
    def needs_attestation(request: AIRequest) -> bool:
        return request.requires_attestation or request.data_class in (
            DataClass.CONFIDENTIAL,
            DataClass.RESTRICTED,
        )

    @staticmethod
    def check_hardware_fit(request: AIRequest, state: SiteState) -> List[str]:
        """Standard cluster resource checks (outage + GPU VRAM fit)."""
        reasons: List[str] = []
        if not state.available:
            reasons.append("site_outage")
        if state.spec.gpu_memory_gb < request.gpu_memory_gb:
            reasons.append("insufficient_gpu_memory")
        return reasons

    @staticmethod
    def check_governance(request: AIRequest, state: SiteState) -> List[str]:
        """Non-negotiable legal, security, and watershed compliance predicates."""
        reasons: List[str] = []
        spec = state.spec
        if spec.region not in request.allowed_regions:
            reasons.append("residency_violation")
        if HardPolicyFilter.needs_attestation(request) and not spec.supports_attestation:
            reasons.append("missing_attestation")
        if state.drought_restricted:
            reasons.append("drought_restriction")
        return reasons

    @staticmethod
    def hardware_feasible_sites(
        request: AIRequest,
        sites: Dict[str, SiteState],
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        """Return sites satisfying standard hardware availability & GPU VRAM fit only."""
        feasible: List[str] = []
        rejected: Dict[str, List[str]] = {}
        for site_id, state in sites.items():
            hw_reasons = HardPolicyFilter.check_hardware_fit(request, state)
            if not hw_reasons:
                feasible.append(site_id)
            else:
                rejected[site_id] = hw_reasons
        return feasible, rejected

    @staticmethod
    def filter_sites(
        request: AIRequest,
        sites: Dict[str, SiteState],
        now_s: float,
        predicted_waits_s: Dict[str, float] | None = None,
        enforce_slo_filter: bool = True,
        drought_override: Dict[str, bool] | None = None,
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        feasible: List[str] = []
        rejected: Dict[str, List[str]] = {}

        for site_id, state in sites.items():
            reasons = HardPolicyFilter.check_hardware_fit(request, state)
            spec = state.spec

            # Governance predicates (optionally using polled drought flag to test drift)
            if spec.region not in request.allowed_regions:
                reasons.append("residency_violation")
            if HardPolicyFilter.needs_attestation(request) and not spec.supports_attestation:
                reasons.append("missing_attestation")
            is_drought = (
                drought_override[site_id]
                if drought_override is not None and site_id in drought_override
                else state.drought_restricted
            )
            if is_drought:
                reasons.append("drought_restriction")

            # Latency SLO Guardrail (uses scheduler's estimated duration, not ground truth)
            if enforce_slo_filter:
                net_s = spec.base_latency_s.get(request.src_region, 0.05)
                q_wait = (
                    predicted_waits_s[site_id]
                    if predicted_waits_s is not None and site_id in predicted_waits_s
                    else (0.0 if state.free_slots(now_s) else 12.0 * (state.queued_jobs(now_s) + 0.5) / spec.gpu_capacity)
                )
                est_total_s = net_s + q_wait + request.est_service_s
                if est_total_s > request.slo_seconds:
                    reasons.append("slo_exceeded")

            if not reasons:
                feasible.append(site_id)
            else:
                rejected[site_id] = reasons

        return feasible, rejected

    @staticmethod
    def check_invariants(request: AIRequest, chosen_state: SiteState) -> bool:
        """Return True iff chosen_state satisfies all hardware and governance hard invariants."""
        return (
            not HardPolicyFilter.check_hardware_fit(request, chosen_state)
            and not HardPolicyFilter.check_governance(request, chosen_state)
        )

    @staticmethod
    def audit_ground_truth(request: AIRequest, ground_truth_state: SiteState) -> Tuple[List[str], bool]:
        """Independent ground-truth compliance audit separating governance breaches from OOM."""
        gov = HardPolicyFilter.check_governance(request, ground_truth_state)
        hw = HardPolicyFilter.check_hardware_fit(request, ground_truth_state)
        oom = "insufficient_gpu_memory" in hw
        return gov, oom
