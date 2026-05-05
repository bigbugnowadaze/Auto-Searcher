"""Ledger writer. Every pass appends a record. JSON for machines, MD for humans."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List


@dataclass
class PassRecord:
    n: int
    op: str
    objective: str
    why_frontier: str
    progress_criterion: str
    kill_criterion: str
    queries: List[str] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    mechanisms: List[Dict[str, Any]] = field(default_factory=list)
    prototype: Dict[str, Any] = field(default_factory=dict)
    baseline: Dict[str, Any] = field(default_factory=dict)
    falsification: Dict[str, Any] = field(default_factory=dict)
    decision: str = ""
    notes: str = ""
    agent_state: Dict[str, str] = field(default_factory=dict)
    wall_seconds: float = 0.0


@dataclass
class Ledger:
    out_dir: str
    started_at: float = field(default_factory=time.time)
    passes: List[PassRecord] = field(default_factory=list)

    def __post_init__(self):
        os.makedirs(self.out_dir, exist_ok=True)

    def add(self, rec: PassRecord) -> None:
        self.passes.append(rec)
        self.flush()

    def flush(self) -> None:
        with open(os.path.join(self.out_dir, "ledger.json"), "w") as f:
            json.dump({
                "started_at": self.started_at,
                "passes": [asdict(p) for p in self.passes],
            }, f, indent=2, default=str)
        with open(os.path.join(self.out_dir, "ledger.md"), "w") as f:
            f.write(self._markdown())

    def _markdown(self) -> str:
        lines = ["# Auto-Searcher ledger", ""]
        lines.append(f"Started: {time.ctime(self.started_at)}  ")
        lines.append(f"Passes: {len(self.passes)}")
        lines.append("")
        for p in self.passes:
            lines.append(f"## PASS {p.n} — op={p.op}")
            lines.append(f"- Objective: {p.objective}")
            lines.append(f"- Why frontier: {p.why_frontier}")
            lines.append(f"- Progress: {p.progress_criterion}")
            lines.append(f"- Kill: {p.kill_criterion}")
            if p.queries:
                lines.append("- Queries:")
                for q in p.queries:
                    lines.append(f"  - `{q}`")
            if p.sources:
                lines.append(f"- Sources: {len(p.sources)}")
                for s in p.sources[:6]:
                    lines.append(f"  - [{s.get('arxiv_id','?')}] {s.get('title','')[:90]}")
            if p.mechanisms:
                lines.append("- Mechanisms extracted:")
                for m in p.mechanisms[:8]:
                    lines.append(f"  - {m['mechanism']} ⟵ {m['arxiv_id']} ({m['category']})")
            if p.prototype:
                lines.append(f"- Prototype: {json.dumps(p.prototype, default=str)[:400]}")
            if p.baseline:
                lines.append(f"- Baseline: {json.dumps(p.baseline, default=str)[:400]}")
            if p.falsification:
                lines.append(f"- Falsification: {json.dumps(p.falsification, default=str)[:600]}")
            if p.decision:
                lines.append(f"- Decision: {p.decision}")
            if p.notes:
                lines.append(f"- Notes: {p.notes}")
            if p.agent_state:
                lines.append(f"- Agents: {p.agent_state.get('a','')} | {p.agent_state.get('b','')} | {p.agent_state.get('joint','')}")
            lines.append("")
        return "\n".join(lines)

    def write_final(self, status: str, body: str) -> None:
        with open(os.path.join(self.out_dir, "FINAL.md"), "w") as f:
            f.write(f"# {status}\n\n{body}\n")
