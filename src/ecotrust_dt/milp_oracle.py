"""Constrained-MILP Oracle baseline solved via exact HiGHS (scipy.optimize.milp) or PuLP/CBC."""

from __future__ import annotations

from typing import Callable, Dict, List, Literal, Tuple
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .models import AIRequest, PlacementDecision, SiteState
from .policy_filter import HardPolicyFilter
from .scheduler import CI_REF_MAX, PRICE_REF_MAX, WI_REF_MAX, EcoTrustScheduler


class ConstrainedMILPOracle:
    """Per-minute exact batch MILP oracle with full foresight of CI/WI and slot availability.

    Solves the exact binary placement MILP at each minute step subject to:
      1. HardPolicyFilter feasibility mask F(i, r) = 1 (all non-SLO hard invariants).
      2. Per-site 60-second GPU slot-second capacity constraints with linearized overload slack.
      3. Identical scale-invariant carbon + water + latency + cost objective to EcoTrust.
    """

    def __init__(self, sites: Dict[str, SiteState], backend: Literal["highs", "cbc"] = "highs") -> None:
        self.sites = sites
        self.site_ids = list(sites.keys())
        self.backend = backend
        self.decisions: List[PlacementDecision] = []
        self.batch_solve_times_s: List[float] = []
        self.decision_times_ms: List[float] = []

    def schedule_batch(
        self,
        batch: List[AIRequest],
        step_s: float,
        env_lookup: Callable[[str, float], Tuple[float, float]] | None = None,
    ) -> List[PlacementDecision]:
        if not batch:
            return []

        t0 = time.perf_counter()
        req_feasible: List[Tuple[List[str], Dict[str, List[str]]]] = []
        admissible_indices: List[int] = []
        for idx, req in enumerate(batch):
            feas, rej = HardPolicyFilter.filter_sites(req, self.sites, req.arrival_s, enforce_slo_filter=False)
            req_feasible.append((feas, rej))
            if feas:
                admissible_indices.append(idx)

        chosen_map: Dict[int, str] = {}
        if admissible_indices:
            if self.backend == "cbc":
                chosen_map = self._solve_cbc(batch, admissible_indices, req_feasible, step_s, env_lookup)
            else:
                chosen_map = self._solve_highs(batch, admissible_indices, req_feasible, step_s, env_lookup)

        solve_s = time.perf_counter() - t0
        self.batch_solve_times_s.append(solve_s)
        per_req_ms = (solve_s * 1000.0) / max(1, len(batch))

        out: List[PlacementDecision] = []
        for idx, req in enumerate(batch):
            feas, rej = req_feasible[idx]
            chosen = chosen_map.get(idx)
            if chosen is None:
                dec = PlacementDecision(
                    request_id=req.request_id,
                    step=req.arrival_step,
                    selected_site=None,
                    feasible_sites=feas,
                    rejected_reasons=rej,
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
                net_s = st.spec.base_latency_s.get(req.src_region, 0.05)
                q_wait = st.reserve_slot(req.arrival_s, req.service_time_s)
                total_lat = net_s + q_wait + req.service_time_s
                if env_lookup is not None:
                    ci_val, wi_val = env_lookup(chosen, req.arrival_s + q_wait + 0.5 * req.service_time_s)
                else:
                    ci_val, wi_val = st.carbon_intensity, st.water_intensity
                actual_c = req.energy_kwh * ci_val
                actual_w = req.energy_kwh * wi_val
                cost = req.energy_kwh * st.spec.base_price_per_kwh * st.price_multiplier
                gov_viols, hw_oom = HardPolicyFilter.audit_ground_truth(req, st)
                dec = PlacementDecision(
                    request_id=req.request_id,
                    step=req.arrival_step,
                    selected_site=chosen,
                    feasible_sites=feas,
                    rejected_reasons=rej,
                    queue_wait_s=q_wait,
                    network_latency_s=net_s,
                    service_time_s=req.service_time_s,
                    total_latency_s=total_lat,
                    slo_met=(total_lat <= req.slo_seconds),
                    predicted_carbon=actual_c,
                    actual_carbon=actual_c,
                    predicted_water=actual_w,
                    actual_water=actual_w,
                    predicted_queue_wait_s=q_wait,
                    cost=cost,
                    policy_violation=len(gov_viols) > 0,
                    violation_categories=gov_viols,
                    hardware_oom=hw_oom,
                )
            self.decisions.append(dec)
            self.decision_times_ms.append(per_req_ms)
            out.append(dec)

        return out

    def _solve_highs(
        self,
        batch: List[AIRequest],
        admissible_indices: List[int],
        req_feasible: List[Tuple[List[str], Dict[str, List[str]]]],
        step_s: float,
        env_lookup: Callable[[str, float], Tuple[float, float]] | None,
    ) -> Dict[int, str]:
        """Exact in-process HiGHS MILP (zero subprocess spawn overhead)."""
        var_pairs: List[Tuple[int, str]] = []
        c_vec: List[float] = []
        integrality: List[int] = []
        lb: List[float] = []
        ub: List[float] = []

        for idx in admissible_indices:
            req = batch[idx]
            feas, _ = req_feasible[idx]
            alpha, beta, gamma, delta, _ = EcoTrustScheduler._unpack_weights(req.weights)
            for sid in feas:
                st = self.sites[sid]
                q_est = st.estimated_queue_wait_s(req.arrival_s)
                if env_lookup is not None:
                    ci_val, wi_val = env_lookup(sid, req.arrival_s + q_est + 0.5 * req.service_time_s)
                else:
                    ci_val, wi_val = st.carbon_intensity, st.water_intensity
                net_s = st.spec.base_latency_s.get(req.src_region, 0.05)
                c_norm = min(1.0, ci_val / CI_REF_MAX)
                w_norm = min(1.0, wi_val / WI_REF_MAX)
                l_norm = min(1.5, (net_s + q_est + req.service_time_s) / req.slo_seconds)
                p_norm = min(1.0, (st.spec.base_price_per_kwh * st.price_multiplier) / PRICE_REF_MAX)
                var_pairs.append((idx, sid))
                c_vec.append(alpha * c_norm + beta * w_norm + gamma * l_norm + delta * p_norm)
                integrality.append(1)  # binary
                lb.append(0.0)
                ub.append(1.0)

        n_bin = len(var_pairs)
        n_sites = len(self.site_ids)
        site_to_col = {sid: n_bin + k for k, sid in enumerate(self.site_ids)}
        avg_gamma = 0.25
        for sid in self.site_ids:
            st = self.sites[sid]
            c_vec.append(avg_gamma / max(1.0, st.spec.gpu_capacity * 25.0))
            integrality.append(0)  # continuous excess load slack
            lb.append(0.0)
            ub.append(np.inf)

        n_vars = n_bin + n_sites
        n_req = len(admissible_indices)
        n_rows = n_req + n_sites
        A = np.zeros((n_rows, n_vars), dtype=float)
        row_lb = np.full(n_rows, -np.inf, dtype=float)
        row_ub = np.full(n_rows, np.inf, dtype=float)

        req_to_row = {idx: r for r, idx in enumerate(admissible_indices)}
        for col, (idx, sid) in enumerate(var_pairs):
            r = req_to_row[idx]
            A[r, col] = 1.0
            s_row = n_req + self.site_ids.index(sid)
            A[s_row, col] = batch[idx].service_time_s

        for r in range(n_req):
            row_lb[r] = 1.0
            row_ub[r] = 1.0

        for k, sid in enumerate(self.site_ids):
            st = self.sites[sid]
            s_row = n_req + k
            A[s_row, site_to_col[sid]] = -1.0
            backlog_s = sum(max(0.0, t - step_s) for t in st.slot_free_at_s)
            row_ub[s_row] = st.spec.gpu_capacity * 60.0 - backlog_s

        res = milp(
            c=np.array(c_vec, dtype=float),
            integrality=np.array(integrality, dtype=int),
            bounds=Bounds(np.array(lb), np.array(ub)),
            constraints=LinearConstraint(A, row_lb, row_ub),
        )

        chosen_map: Dict[int, str] = {}
        if res.x is not None:
            for col, (idx, sid) in enumerate(var_pairs):
                if res.x[col] > 0.5:
                    chosen_map[idx] = sid
        for idx in admissible_indices:
            if idx not in chosen_map:
                chosen_map[idx] = req_feasible[idx][0][0]
        return chosen_map

    def _solve_cbc(
        self,
        batch: List[AIRequest],
        admissible_indices: List[int],
        req_feasible: List[Tuple[List[str], Dict[str, List[str]]]],
        step_s: float,
        env_lookup: Callable[[str, float], Tuple[float, float]] | None,
    ) -> Dict[int, str]:
        """PuLP/CBC backend matching WaterWise's exact solver for wall-time parity benchmarking."""
        import pulp

        prob = pulp.LpProblem("EcoTrust_Constrained_MILP_CBC", pulp.LpMinimize)
        x: Dict[Tuple[int, str], pulp.LpVariable] = {}
        excess = {sid: pulp.LpVariable(f"ex_{sid}", lowBound=0.0) for sid in self.site_ids}
        obj_terms = []
        for idx in admissible_indices:
            req = batch[idx]
            feas, _ = req_feasible[idx]
            alpha, beta, gamma, delta, _ = EcoTrustScheduler._unpack_weights(req.weights)
            for sid in feas:
                var = pulp.LpVariable(f"x_{idx}_{sid}", cat="Binary")
                x[(idx, sid)] = var
                st = self.sites[sid]
                q_est = st.estimated_queue_wait_s(req.arrival_s)
                if env_lookup is not None:
                    ci_val, wi_val = env_lookup(sid, req.arrival_s + q_est + 0.5 * req.service_time_s)
                else:
                    ci_val, wi_val = st.carbon_intensity, st.water_intensity
                net_s = st.spec.base_latency_s.get(req.src_region, 0.05)
                coeff = (
                    alpha * min(1.0, ci_val / CI_REF_MAX)
                    + beta * min(1.0, wi_val / WI_REF_MAX)
                    + gamma * min(1.5, (net_s + q_est + req.service_time_s) / req.slo_seconds)
                    + delta * min(1.0, (st.spec.base_price_per_kwh * st.price_multiplier) / PRICE_REF_MAX)
                )
                obj_terms.append(coeff * var)
            prob += pulp.lpSum(x[(idx, sid)] for sid in feas) == 1
        for sid, st in self.sites.items():
            assigned = [batch[idx].service_time_s * x[(idx, sid)] for idx in admissible_indices if (idx, sid) in x]
            if assigned:
                backlog = sum(max(0.0, t - step_s) for t in st.slot_free_at_s)
                prob += backlog + pulp.lpSum(assigned) - excess[sid] <= st.spec.gpu_capacity * 60.0
                obj_terms.append((0.25 / max(1.0, st.spec.gpu_capacity * 25.0)) * excess[sid])
        prob += pulp.lpSum(obj_terms)
        prob.solve(pulp.PULP_CBC_CMD(msg=False))
        chosen_map: Dict[int, str] = {}
        for idx in admissible_indices:
            feas, _ = req_feasible[idx]
            for sid in feas:
                val = pulp.value(x[(idx, sid)])
                if val is not None and val > 0.5:
                    chosen_map[idx] = sid
                    break
            if idx not in chosen_map:
                chosen_map[idx] = feas[0]
        return chosen_map
