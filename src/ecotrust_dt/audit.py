"""Pseudonymize request IDs with HMAC-SHA256 and link records with SHA-256."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, IO, List, Literal, Tuple

FlushMode = Literal["memory", "buffered", "fsync"]


@dataclass
class AuditEntry:
    seq: int
    request_digest: str
    step: int
    data_class: str
    feasible_sites: List[str]
    rejected_count: int
    selected_site: str | None
    slo_met: bool
    policy_violation: bool
    predicted_carbon: float
    actual_carbon: float
    predicted_water: float
    actual_water: float
    prev_hash: str
    record_hash: str


class HashChainedAuditLog:
    """Stores keyed-HMAC pseudonymous placement metadata in an append-only SHA-256 chain."""

    GENESIS_HASH = "0" * 64

    def __init__(
        self,
        hmac_key: bytes | None = None,
        jsonl_path: str | Path | None = None,
        flush_mode: FlushMode = "memory",
        fsync_every: int = 100,
    ) -> None:
        self._hmac_key = os.urandom(32) if hmac_key is None else hmac_key
        self.flush_mode: FlushMode = flush_mode
        self.fsync_every = max(1, int(fsync_every))
        self.entries: List[AuditEntry] = []
        self._fh: IO[str] | None = None
        if jsonl_path is not None and flush_mode != "memory":
            out = Path(jsonl_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            self._fh = out.open("w", encoding="utf-8")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            if self.flush_mode == "fsync":
                os.fsync(self._fh.fileno())
            self._fh.close()
            self._fh = None

    @staticmethod
    def _hash_payload(payload: Dict[str, Any]) -> str:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def pseudonymize_request(self, request_id: str) -> str:
        """Return a 16-hex-character pseudonym under the current log key."""
        return hmac.new(self._hmac_key, request_id.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def append(
        self,
        request_id: str,
        step: int,
        data_class: str,
        feasible_sites: List[str],
        rejected_count: int,
        selected_site: str | None,
        slo_met: bool,
        policy_violation: bool,
        predicted_carbon: float,
        actual_carbon: float,
        predicted_water: float,
        actual_water: float,
    ) -> AuditEntry:
        seq = len(self.entries)
        prev_hash = self.entries[-1].record_hash if self.entries else self.GENESIS_HASH
        sites_copy = list(feasible_sites)
        payload = {
            "seq": seq,
            "request_digest": self.pseudonymize_request(request_id),
            "step": step,
            "data_class": data_class,
            "feasible_sites": sites_copy,
            "rejected_count": int(rejected_count),
            "selected_site": selected_site,
            "slo_met": bool(slo_met),
            "policy_violation": bool(policy_violation),
            "predicted_carbon": round(float(predicted_carbon), 8),
            "actual_carbon": round(float(actual_carbon), 8),
            "predicted_water": round(float(predicted_water), 8),
            "actual_water": round(float(actual_water), 8),
            "prev_hash": prev_hash,
        }
        rec_hash = self._hash_payload(payload)
        entry = AuditEntry(**payload, record_hash=rec_hash)
        self.entries.append(entry)

        if self._fh is not None:
            self._fh.write(json.dumps(asdict(entry), sort_keys=True, separators=(",", ":")) + "\n")
            if self.flush_mode == "fsync" and ((seq + 1) % self.fsync_every == 0):
                self._fh.flush()
                os.fsync(self._fh.fileno())

        return entry

    def verify_chain(self, expected_head: str | None = None, expected_count: int | None = None) -> Tuple[bool, str]:
        """Verify integrity of every record and link in the hash chain and any supplied trusted checkpoint."""
        expected_prev = self.GENESIS_HASH
        for idx, entry in enumerate(self.entries):
            if entry.seq != idx:
                return False, f"Sequence mismatch at index {idx}"
            if entry.prev_hash != expected_prev:
                return False, f"Broken prev_hash link at seq {idx}"
            payload = vars(entry).copy()
            rec_hash = payload.pop("record_hash")
            if self._hash_payload(payload) != rec_hash:
                return False, f"Tampered record_hash at seq {idx}"
            expected_prev = rec_hash
        if expected_head is not None and expected_prev != expected_head:
            return False, "Unexpected chain head"
        if expected_count is not None and len(self.entries) != expected_count:
            return False, "Unexpected record count"
        return True, f"Verified {len(self.entries)} audit records"

    def to_jsonl(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for entry in self.entries:
                f.write(json.dumps(asdict(entry), sort_keys=True) + "\n")

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "HashChainedAuditLog":
        log = cls()
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    log.entries.append(AuditEntry(**json.loads(line)))
        return log
