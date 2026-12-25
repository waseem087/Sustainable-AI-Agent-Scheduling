"""Core data models for EcoTrust federated cloud-edge scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import heapq
from typing import Dict, List, Optional, Tuple


class DataClass(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


@dataclass(frozen=True)
class SiteSpec:
    site_id: str
    region: str
    site_type: str  # "cloud" or "edge"
    gpu_capacity: int
    gpu_memory_gb: float
    supports_attestation: bool
    pue: float
    base_price_per_kwh: float
    base_latency_s: Dict[str, float]  # src_region -> network RTT in seconds

    def __post_init__(self) -> None:
        if not self.site_id or not self.region:
            raise ValueError("site_id and region must be non-empty strings")
        if self.site_type not in ("cloud", "edge"):
            raise ValueError(f"site_type must be 'cloud' or 'edge', got {self.site_type!r}")
        if self.gpu_capacity < 1:
            raise ValueError(f"gpu_capacity must be >= 1, got {self.gpu_capacity}")
        if self.gpu_memory_gb <= 0.0:
            raise ValueError(f"gpu_memory_gb must be > 0, got {self.gpu_memory_gb}")
        if self.pue < 1.0:
            raise ValueError(f"pue must be >= 1.0, got {self.pue}")
        if self.base_price_per_kwh < 0.0:
            raise ValueError(f"base_price_per_kwh must be >= 0, got {self.base_price_per_kwh}")


@dataclass
class SiteState:
    spec: SiteSpec
    available: bool
    drought_restricted: bool
    carbon_intensity: float  # gCO2e / kWh
    water_intensity: float   # L / kWh (combined WUE + PUE*EWIF)*(1+WSF)
    price_multiplier: float = 1.0
    slot_free_at_s: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.carbon_intensity < 0.0 or self.water_intensity < 0.0:
            raise ValueError("carbon_intensity and water_intensity must be >= 0")
        if self.price_multiplier < 0.0:
            raise ValueError("price_multiplier must be >= 0")
        if not self.slot_free_at_s:
            self.slot_free_at_s = [0.0] * self.spec.gpu_capacity
        elif len(self.slot_free_at_s) != self.spec.gpu_capacity:
            raise ValueError("slot_free_at_s length must match spec.gpu_capacity")

    # Only the count of jobs still waiting at a heartbeat is observable.
    _queued_starts: List[float] = field(default_factory=list, init=False, repr=False)

    def queued_jobs(self, now_s: float) -> int:
        while self._queued_starts and self._queued_starts[0] <= now_s:
            heapq.heappop(self._queued_starts)
        return len(self._queued_starts)

    def free_slots(self, now_s: float) -> int:
        return sum(1 for t in self.slot_free_at_s if t <= now_s)

    def estimated_queue_wait_s(self, now_s: float) -> float:
        if not self.slot_free_at_s:
            return float("inf")
        earliest = min(self.slot_free_at_s)
        return max(0.0, earliest - now_s)

    def reserve_slot(self, now_s: float, duration_s: float) -> float:
        """Assign job to the earliest-available GPU slot and return queue wait (s)."""
        if duration_s < 0.0:
            raise ValueError(f"duration_s must be >= 0, got {duration_s}")
        if not self.slot_free_at_s:
            raise RuntimeError("Cannot reserve slot on a site with zero GPU slots")
        idx = min(range(len(self.slot_free_at_s)), key=lambda i: self.slot_free_at_s[i])
        start_s = max(now_s, self.slot_free_at_s[idx])
        if start_s > now_s:
            heapq.heappush(self._queued_starts, start_s)
        wait_s = start_s - now_s
        self.slot_free_at_s[idx] = start_s + duration_s
        return wait_s


@dataclass(frozen=True)
class AIRequest:
    request_id: str
    arrival_step: int
    arrival_s: float
    src_region: str
    workload_type: str
    gpu_memory_gb: float
    energy_kwh: float
    service_time_s: float
    slo_seconds: float
    data_class: DataClass
    allowed_regions: Tuple[str, ...]
    requires_attestation: bool
    weights: Tuple[float, ...]  # 5-tuple (a,b,g,d,z) or 6-tuple (a,b,g,d,e,z)
    estimated_service_time_s: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if self.gpu_memory_gb < 0.0:
            raise ValueError("gpu_memory_gb must be >= 0")
        if self.energy_kwh < 0.0:
            raise ValueError("energy_kwh must be >= 0")
        if self.service_time_s < 0.0:
            raise ValueError("service_time_s must be >= 0")
        if self.slo_seconds <= 0.0:
            raise ValueError("slo_seconds must be > 0")
        if len(self.weights) not in (5, 6) or any(w < 0.0 for w in self.weights) or sum(self.weights) <= 0.0:
            raise ValueError("weights must be a 5- or 6-tuple of non-negative values with positive sum")

    @property
    def est_service_s(self) -> float:
        return self.estimated_service_time_s if self.estimated_service_time_s is not None else self.service_time_s


@dataclass
class PlacementDecision:
    request_id: str
    step: int
    selected_site: Optional[str]
    feasible_sites: List[str]
    rejected_reasons: Dict[str, List[str]]
    queue_wait_s: float
    network_latency_s: float
    service_time_s: float
    total_latency_s: float
    slo_met: bool
    predicted_carbon: float
    actual_carbon: float
    predicted_water: float
    actual_water: float
    predicted_queue_wait_s: float
    cost: float
    policy_violation: bool
    violation_categories: List[str] = field(default_factory=list)
    hardware_oom: bool = False
