"""Dual-agent boolean state machine.

Two agents (A and B) each carry an 8-axis cognitive state. Each axis is
strictly boolean and mutually exclusive with its complement, giving each agent
2**8 = 256 modes and the joint pair 65_536 modes. A turn-taking constraint
(SPEAK XOR LISTEN across the pair) cuts the live mode set roughly in half.

The 8 axes are an attempt to expand the "talking/listening while thinking"
prompt to its maximum useful conclusion: every cognitive contrast you might
want a reasoner to make explicit is forced into a one-bit choice.

Axes (bit index : positive_pole / negative_pole):
    0 : SPEAK     / LISTEN     -- communication channel
    1 : THINK     / IDLE       -- internal compute
    2 : PROPOSE   / CRITIQUE    -- stance toward content
    3 : EXPLORE   / EXPLOIT     -- search policy
    4 : REMEMBER  / FORGET      -- memory recruitment
    5 : COMMIT    / DEFER       -- decision posture
    6 : BELIEVE   / DOUBT       -- epistemic posture
    7 : ATTACK    / DEFEND      -- adversarial role

The joint 16-bit vector deterministically picks the next loop operation.
Outcomes flip bits via simple update rules so the machine is closed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


AXES = [
    ("SPEAK", "LISTEN"),
    ("THINK", "IDLE"),
    ("PROPOSE", "CRITIQUE"),
    ("EXPLORE", "EXPLOIT"),
    ("REMEMBER", "FORGET"),
    ("COMMIT", "DEFER"),
    ("BELIEVE", "DOUBT"),
    ("ATTACK", "DEFEND"),
]


@dataclass
class Agent:
    """One side of the dialogue. ``bits[i] == 1`` means the positive pole."""

    name: str
    bits: int = 0  # 8-bit register; bit i is axis i

    def set(self, axis: int, positive: bool) -> None:
        if positive:
            self.bits |= 1 << axis
        else:
            self.bits &= ~(1 << axis)

    def get(self, axis: int) -> bool:
        return bool((self.bits >> axis) & 1)

    def label(self) -> str:
        parts = []
        for i, (pos, neg) in enumerate(AXES):
            parts.append(pos if self.get(i) else neg)
        return f"{self.name}[{' '.join(parts)}]"


@dataclass
class DualAgent:
    """A speaks while B listens, then they swap. Every tick yields an op."""

    a: Agent = field(default_factory=lambda: Agent("A"))
    b: Agent = field(default_factory=lambda: Agent("B"))
    tick: int = 0

    def __post_init__(self) -> None:
        # Initial posture: both EXPLORE so the first op is SEARCH.
        # A speaks-thinks-proposes-explores; B listens-thinks-critiques-explores.
        for axis, pos in enumerate([1, 1, 1, 1, 1, 0, 0, 0]):
            self.a.set(axis, bool(pos))
        for axis, pos in enumerate([0, 1, 0, 1, 1, 0, 0, 0]):
            self.b.set(axis, bool(pos))

    # ---- joint state queries (boolean compositions, not metaphors) -----
    def joint(self) -> int:
        return (self.a.bits & 0xFF) | ((self.b.bits & 0xFF) << 8)

    def both(self, axis: int, positive: bool) -> bool:
        return self.a.get(axis) == positive and self.b.get(axis) == positive

    def either(self, axis: int, positive: bool) -> bool:
        return self.a.get(axis) == positive or self.b.get(axis) == positive

    def speaker(self) -> Agent:
        return self.a if self.a.get(0) else self.b

    def listener(self) -> Agent:
        return self.b if self.a.get(0) else self.a

    # ---- decision: joint state -> next loop operation ------------------
    # Axis legend: 0 SPEAK 1 THINK 2 PROPOSE 3 EXPLORE 4 REMEMBER
    #              5 COMMIT 6 BELIEVE 7 ATTACK
    #
    # The predicates below are pure boolean compositions over the joint
    # 16-bit register. Each phase is gated by a *unique* boolean signature.
    # WRITE_NOT_YET_SOLVED is intentionally not encoded here — it is forced
    # by the loop layer when the mutation budget is exhausted, so the
    # boolean machine only ever proposes positive operations.
    def decide(self) -> str:
        # Turn-taking invariant: exactly one speaker each tick.
        if self.a.get(0) == self.b.get(0):
            forced_speaker = self.a if self.tick % 2 == 0 else self.b
            other = self.b if forced_speaker is self.a else self.a
            forced_speaker.set(0, True)
            other.set(0, False)

        commit_both    = self.both(5, True)
        believe_both   = self.both(6, True)
        doubt_both     = self.both(6, False)
        attack_both    = self.both(7, True)
        attack_any     = self.either(7, True)
        explore_both   = self.both(3, True)
        not_explore    = self.both(3, False)
        remember_both  = self.both(4, True)
        not_remember   = self.both(4, False)
        think_both     = self.both(1, True)
        propose_both   = self.both(2, True)
        propose_any    = self.either(2, True)

        # 1. PROMOTE: both COMMIT + both BELIEVE + no live attack.
        if commit_both and believe_both and not attack_both:
            return "PROMOTE"
        # 2. MUTATE: both DOUBT + both PROPOSE + still ATTACKING + something COMMITTED.
        if commit_both and doubt_both and propose_both and attack_any:
            return "MUTATE"
        # 3. FALSIFY: both ATTACK + both DOUBT + both not PROPOSING.
        if attack_both and doubt_both and not propose_both:
            return "FALSIFY"
        # 4. RUN_BASELINE: both COMMIT + both DOUBT + neither ATTACK + not PROPOSING.
        if commit_both and doubt_both and not attack_any and not propose_both:
            return "RUN_BASELINE"
        # 5. BUILD_PROTO: not EXPLORE + not REMEMBER + THINK + PROPOSE + not COMMIT.
        if not_explore and not_remember and think_both and propose_both and not commit_both:
            return "BUILD_PROTO"
        # 6. EXTRACT_MECH: not EXPLORE + REMEMBER + THINK + PROPOSE + not COMMIT.
        if not_explore and remember_both and think_both and propose_both and not commit_both:
            return "EXTRACT_MECH"
        # 7. SEARCH_ARXIV: both EXPLORE + any PROPOSE.
        if explore_both and propose_any:
            return "SEARCH_ARXIV"
        return "WRITE_LEDGER"

    # ---- update: outcome flips bits ------------------------------------
    def update(self, op: str, outcome: Dict[str, float]) -> None:
        """Bit-flip rules. ``outcome`` carries numeric facts that drive flips."""
        # Always swap the speaking channel each tick.
        self.a.set(0, not self.a.get(0))
        self.b.set(0, not self.b.get(0))
        self.tick += 1

        beat = outcome.get("beats_baseline", 0.0)  # >0 means mechanism beat baseline
        novel = outcome.get("novelty_margin", 0.0)  # >0 means contrast survived
        stable = outcome.get("stability", 0.0)  # in [0,1]
        ran = outcome.get("ran", 0.0)

        if op == "SEARCH_ARXIV":
            # Move to EXTRACT phase. Stay in REMEMBER, drop EXPLORE.
            self.a.set(3, False); self.b.set(3, False)
            self.a.set(4, True);  self.b.set(4, True)
            self.a.set(1, True);  self.b.set(1, True)
            self.a.set(2, True);  self.b.set(2, True)

        elif op == "EXTRACT_MECH":
            # Drop REMEMBER, keep PROPOSE+THINK -> next BUILD.
            self.a.set(3, False); self.b.set(3, False)
            self.a.set(4, False); self.b.set(4, False)
            self.a.set(1, True);  self.b.set(1, True)
            self.a.set(2, True);  self.b.set(2, True)
            self.a.set(5, False); self.b.set(5, False)

        elif op == "BUILD_PROTO":
            if ran > 0:
                # Candidate exists -> COMMIT. Drop PROPOSE, keep DOUBT.
                self.a.set(5, True);  self.b.set(5, True)
                self.a.set(2, False); self.b.set(2, False)
                self.a.set(6, False); self.b.set(6, False)
                self.a.set(7, False); self.b.set(7, False)
            else:
                # Build failed: re-explore.
                self.a.set(3, True); self.b.set(3, True)
                self.a.set(5, False); self.b.set(5, False)
                self.a.set(4, True);  self.b.set(4, True)

        elif op == "RUN_BASELINE":
            # Both flip ATTACK ON, ready for FALSIFY.
            self.a.set(7, True); self.b.set(7, True)
            self.a.set(6, False); self.b.set(6, False)
            self.a.set(2, False); self.b.set(2, False)

        elif op == "FALSIFY":
            if beat > 0 and novel > 0 and stable > 0.5:
                # Promotion-bound: BELIEVE on, ATTACK off, COMMIT stays.
                self.a.set(6, True);  self.b.set(6, True)
                self.a.set(7, False); self.b.set(7, False)
                self.a.set(5, True);  self.b.set(5, True)
                self.a.set(2, False); self.b.set(2, False)
            else:
                # Mutation-bound: keep COMMIT (so MUTATE rule fires), keep
                # ATTACK, set PROPOSE both.
                self.a.set(6, False); self.b.set(6, False)
                self.a.set(7, True);  self.b.set(7, True)
                self.a.set(2, True);  self.b.set(2, True)
                self.a.set(5, True);  self.b.set(5, True)

        elif op == "MUTATE":
            # After mutating params, re-attack: drop PROPOSE so FALSIFY rule fires.
            self.a.set(2, False); self.b.set(2, False)
            self.a.set(7, True);  self.b.set(7, True)
            self.a.set(5, True);  self.b.set(5, True)
            self.a.set(6, False); self.b.set(6, False)

        elif op == "PROMOTE":
            self.a.set(5, True)
            self.b.set(5, True)
            self.a.set(6, True)
            self.b.set(6, True)

    def snapshot(self) -> Tuple[str, str, str]:
        return self.a.label(), self.b.label(), f"joint=0x{self.joint():04x}"
