"""Per-account allocation ledger for the 16-hour access windows.

This is planning software, not billing: actual consumption must be reconciled with scheduler /
administrator records. Rules:

* Each owner has one window (default 16 h) covering *all* their jobs, however they are split.
* Requests that would push the total past ``limit - reserve`` (default 14 h) are allowed with a
  warning; requests past ``limit`` are refused.
* There is no implicit reset. The limit only changes through an explicit renewal event that
  records who verified it with the cluster administrator.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from chord.io import atomic_write_text


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class JobRecord:
    job_id: str
    owner: str
    node_hours: float           # allocated node-hours (one A100 node => GPU-hours too)
    kind: str = "gpu"
    status: str = "planned"     # planned | running | completed | failed | cancelled
    start_utc: str | None = None
    end_utc: str | None = None
    note: str = ""


@dataclass
class Renewal:
    owner: str
    new_limit_hours: float
    verified_by: str            # human who confirmed with the administrator
    evidence: str               # ticket/email reference
    recorded_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class BudgetDecision:
    allowed: bool
    owner: str
    requested_hours: float
    consumed_hours: float
    limit_hours: float
    remaining_after: float
    warnings: list[str]
    reason: str = ""


@dataclass
class BudgetWindow:
    owner: str
    limit_hours: float = 16.0
    reserve_hours: float = 2.0
    renewal_verified: bool = False

    @property
    def planned_ceiling(self) -> float:
        return self.limit_hours - self.reserve_hours


class BudgetLedger:
    # Cancelled-before-start jobs consume nothing; everything else counts (queued time may be
    # charged on some sites, so failed jobs still count their allocation).
    COUNTED = {"planned", "running", "completed", "failed"}

    def __init__(self, windows: list[BudgetWindow] | None = None):
        self.windows: dict[str, BudgetWindow] = {w.owner: w for w in windows or []}
        self.jobs: list[JobRecord] = []
        self.renewals: list[Renewal] = []

    def window(self, owner: str) -> BudgetWindow:
        if owner not in self.windows:
            self.windows[owner] = BudgetWindow(owner)
        return self.windows[owner]

    def consumed(self, owner: str) -> float:
        return sum(j.node_hours for j in self.jobs if j.owner == owner and j.status in self.COUNTED)

    def check(self, owner: str, hours: float) -> BudgetDecision:
        if hours <= 0:
            raise ValueError("requested hours must be positive")
        w = self.window(owner)
        used = self.consumed(owner)
        after = used + hours
        warnings = []
        if not w.renewal_verified:
            warnings.append("renewal status unknown: treating this window as the account's "
                            "entire quota")
        if after > w.limit_hours + 1e-9:
            return BudgetDecision(False, owner, hours, used, w.limit_hours, w.limit_hours - used,
                                  warnings, f"{used:.2f} h used + {hours:.2f} h requested exceeds "
                                  f"the {w.limit_hours:.0f} h window")
        if after > w.planned_ceiling - 1e-9:
            warnings.append(f"reaches {after:.2f} h of {w.limit_hours:.0f} h: inside the "
                            f"{w.reserve_hours:.0f} h reserve" if after > w.planned_ceiling + 1e-9
                            else f"reaches the planned {w.planned_ceiling:.0f} h ceiling")
        return BudgetDecision(True, owner, hours, used, w.limit_hours, w.limit_hours - after, warnings)

    def record(self, job: JobRecord, enforce: bool = True) -> BudgetDecision:
        decision = self.check(job.owner, job.node_hours)
        if enforce and not decision.allowed:
            raise BudgetExceeded(decision.reason)
        if any(j.job_id == job.job_id for j in self.jobs):
            raise ValueError(f"duplicate job_id {job.job_id}")
        self.jobs.append(job)
        return decision

    def update_status(self, job_id: str, status: str, end_utc: str | None = None,
                      node_hours: float | None = None) -> None:
        for j in self.jobs:
            if j.job_id == job_id:
                j.status = status
                j.end_utc = end_utc or j.end_utc
                if node_hours is not None:
                    j.node_hours = node_hours
                return
        raise KeyError(job_id)

    def renew(self, renewal: Renewal) -> None:
        """Only path to a new limit. Requires a named human verifier and evidence."""
        if not renewal.verified_by.strip() or not renewal.evidence.strip():
            raise ValueError("a renewal needs verified_by and evidence")
        w = self.window(renewal.owner)
        w.limit_hours = renewal.new_limit_hours
        w.renewal_verified = True
        self.renewals.append(renewal)

    def report(self) -> dict:
        owners = sorted(set(self.windows) | {j.owner for j in self.jobs})
        return {o: {"consumed_h": round(self.consumed(o), 3),
                    "limit_h": self.window(o).limit_hours,
                    "remaining_h": round(self.window(o).limit_hours - self.consumed(o), 3),
                    "renewal_verified": self.window(o).renewal_verified,
                    "n_jobs": sum(1 for j in self.jobs if j.owner == o)} for o in owners}

    # ----- persistence (JSONL event log; small, safe to keep in git) -----

    def save(self, path: str | Path) -> None:
        lines = [json.dumps({"type": "window", **asdict(w)}) for w in self.windows.values()]
        lines += [json.dumps({"type": "job", **asdict(j)}) for j in self.jobs]
        lines += [json.dumps({"type": "renewal", **asdict(r)}) for r in self.renewals]
        atomic_write_text(path, "".join(line + "\n" for line in lines))

    @classmethod
    def load(cls, path: str | Path) -> "BudgetLedger":
        ledger = cls()
        p = Path(path)
        if not p.exists():
            return ledger
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            kind = rec.pop("type")
            if kind == "window":
                ledger.windows[rec["owner"]] = BudgetWindow(**rec)
            elif kind == "job":
                ledger.jobs.append(JobRecord(**rec))
            elif kind == "renewal":
                ledger.renewals.append(Renewal(**rec))
        return ledger
