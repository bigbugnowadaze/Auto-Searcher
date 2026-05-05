"""Entry point. Runs the full autonomous discovery loop end-to-end.

Usage:
    python run.py [--out-dir runs/run_<ts>] [--max-passes 14]

The tool — not the user — performs the loop. The dual-agent boolean
state machine selects every operation; numerical falsification decides
whether the final report is DEFENSIBLE BREAKOUT or NOT YET SOLVED.
"""

from __future__ import annotations

import argparse
import os
import time

from auto_searcher.loop import run_loop


def main() -> int:
    ap = argparse.ArgumentParser(description="Auto-Searcher discovery loop")
    ap.add_argument("--out-dir", default=f"runs/run_{int(time.time())}")
    ap.add_argument("--max-passes", type=int, default=14)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    result = run_loop(out_dir=args.out_dir, max_passes=args.max_passes)
    print("\n=== DONE ===")
    print(f"  status:    {result['status']}")
    print(f"  passes:    {result['passes']}")
    print(f"  out_dir:   {result['out_dir']}")
    print(f"  ledger:    {result['out_dir']}/ledger.md")
    print(f"  final:     {result['out_dir']}/FINAL.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
