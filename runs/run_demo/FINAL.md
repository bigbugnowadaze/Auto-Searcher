# NOT YET SOLVED — CONTINUE LOOP

No defensible breakout discovery has been achieved yet.

## Current ledger
- Passes completed: 9
- Sources searched (cumulative): 0
- Distinct queries issued: 2
- Mechanism keyword matches: 0
- Prototype runs: 1

## Mechanisms extracted (top)
- (none)

## Falsification result
- candidate_acc       = 0.972
- candidate_acc_noisy = 0.944
- best_baseline_acc   = 1.000
- novelty_margin      = -0.028
- stability           = 0.971

Per-signature LOO-1NN accuracy:
- clean: ablate_proj=0.861, ablate_reservoir=0.861, autocorr=0.778, candidate_resW=0.972, dct=0.167, fft_mag=0.889, ordinal_hist=1.000
- noisy: ablate_proj=0.861, ablate_reservoir=0.806, autocorr=0.778, candidate_resW=0.944, dct=0.167, fft_mag=0.889, ordinal_hist=0.833

## Failed assumptions
- That a single hybrid signature would beat well-tuned classical baselines on a heterogeneous toy zoo.
- That keyword extraction = mechanism extraction (it isn't; it only narrows reading).

## Derivative paths killed
- identity_param_set_v1
- identity_param_set_v2

## Surviving fragments
- Reservoir-quantile-only signature is competitive on chaotic series and underperforms on white noise; it is not novel — already covered by reservoir-computing literature, and it loses to FFT magnitude on stationary spectra.
- Ordinal-pattern histogram is a strong, cheap, well-known baseline; do not claim it.

## Best next mutation
- Replace fixed random projections with *task-conditioned* projections learned by maximizing class-conditional sliced Wasserstein distance between reservoir state distributions, using a tiny PyTorch head; that *might* yield a contrastive signature whose novelty contrast against fft+autocorr+ordinal can be measured.

## Next exact search queries
- `arXiv: contrastive sliced Wasserstein reservoir projection`
- `arXiv: time series classification reservoir state distribution`
- `arXiv: distributional embedding chaotic system fingerprint`
- `arXiv: learned random projection optimal transport classification`

## Next exact prototype step
- Implement `LearnedSlicedReservoirSignature(n_res, n_proj)` in PyTorch:
  1. Roll reservoir states with detached weights.
  2. Treat the projection matrix as trainable.
  3. Optimise the average pairwise sliced-Wasserstein distance between class-conditional state clouds, via Adam, on a held-out training split.
  4. Re-run the LOO-1NN harness on the held-out test split.
  5. Compare against fft, dct, autocorr, ordinal, and the unlearned candidate. Promote only if margin > 0.05 and stability > 0.7.
