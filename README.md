# Auto-Searcher

A Python tool that runs the entire autonomous cross-domain research-and-build
discovery loop end-to-end. The loop is driven by a dual-agent boolean state
machine; numerical falsification decides whether the final report is
`DEFENSIBLE BREAKOUT CANDIDATE` or `NOT YET SOLVED — CONTINUE LOOP`.

The tool — not the operator — performs the loop.

## Run

```
python3 run.py --out-dir runs/run_$(date +%s) --max-passes 14
```

Artifacts:

- `runs/<dir>/ledger.md`   — human-readable pass-by-pass record
- `runs/<dir>/ledger.json` — machine record
- `runs/<dir>/FINAL.md`    — `DEFENSIBLE BREAKOUT CANDIDATE` or `NOT YET SOLVED — CONTINUE LOOP`

Dependencies: `numpy`, `scipy`, plus the standard library. PyTorch is permitted
but not required — the next mutation step (`LearnedSlicedReservoirSignature`)
documented in the failure-continuation ledger is the natural place to add it.

## Dual-agent boolean state machine

Two agents (`A`, `B`) each carry an 8-bit cognitive register. Each axis is
strictly boolean and mutually exclusive with its complement. The pair gives a
16-bit joint state per tick (65,536 modes), with a turn-taking constraint
(SPEAK XOR LISTEN across the pair).

| bit | positive pole | negative pole |
| --- | ------------- | ------------- |
|  0  | SPEAK         | LISTEN        |
|  1  | THINK         | IDLE          |
|  2  | PROPOSE       | CRITIQUE      |
|  3  | EXPLORE       | EXPLOIT       |
|  4  | REMEMBER      | FORGET        |
|  5  | COMMIT        | DEFER         |
|  6  | BELIEVE       | DOUBT         |
|  7  | ATTACK        | DEFEND        |

The joint 16-bit register deterministically picks the next loop operation:

```
PROMOTE       ⇐ COMMIT both ∧ BELIEVE both ∧ ¬ATTACK both
MUTATE        ⇐ COMMIT both ∧ DOUBT both ∧ PROPOSE both ∧ ATTACK any
FALSIFY       ⇐ ATTACK both ∧ DOUBT both ∧ ¬PROPOSE
RUN_BASELINE  ⇐ COMMIT both ∧ DOUBT both ∧ ¬ATTACK ∧ ¬PROPOSE
BUILD_PROTO   ⇐ ¬EXPLORE ∧ ¬REMEMBER ∧ THINK ∧ PROPOSE ∧ ¬COMMIT
EXTRACT_MECH  ⇐ ¬EXPLORE ∧  REMEMBER ∧ THINK ∧ PROPOSE ∧ ¬COMMIT
SEARCH_ARXIV  ⇐ EXPLORE both ∧ PROPOSE any
WRITE_LEDGER  ⇐ default
```

`WRITE_NOT_YET_SOLVED` is intentionally NOT encoded as a boolean condition: it
is forced by the loop layer when the mutation budget is exhausted, so the
boolean machine itself only ever proposes positive operations. This is the
honesty-rule short-circuit.

## Honesty guarantees

- arXiv search is real (`http://export.arxiv.org/api/query`) with paced
  retries. On hard failures the tool reports zero hits, not fabricated ones.
- The falsification harness compares the candidate `reservoir_wasserstein_signature`
  against six baselines (FFT magnitude, DCT, autocorrelation, ordinal-pattern
  histogram, reservoir-quantile-only, projection-quantile-only) on a synthetic
  6-class generator zoo via leave-one-out 1-NN.
- A NaN in any baseline cancels promotion (incomplete comparator set).
- Promotion requires `novelty_margin > 0.05`, `stability > 0.5`, AND
  `candidate_acc > best_baseline_acc`.
- If those bars are not cleared, the loop emits `NOT YET SOLVED — CONTINUE LOOP`
  with the exact ledger fields the prompt requires:
  - what was searched
  - what mechanisms were extracted
  - what was built or tested
  - what failed
  - what looked derivative
  - what survived partially
  - what the next mutation should be
  - exact queries and prototype steps for the next pass

## Layout

```
auto_searcher/
  dual_agent.py     # 8-axis boolean register + decide() / update()
  arxiv_search.py   # paced arXiv API + rule-based mechanism keyword extraction
  datasets.py       # deterministic synthetic generators (Lorenz, Mackey-Glass, …)
  mechanisms.py     # ESN, RFF, sliced Wasserstein, ordinal patterns, hybrid
  baselines.py      # FFT, DCT, autocorrelation, …
  falsify.py        # LOO-1NN harness across signatures with noise robustness
  ledger.py         # JSON+Markdown ledger writer
  loop.py           # top-level discovery loop
run.py              # entry point
```
