# Calibrating and replaying the model order offline

Python tools used to make revision 2 of the model order (`tuning/model-order.jl`, see
`tuning/MODEL-ORDER.md`). They need Python 3 with `numpy` and `pyarrow`, no GPU and no Julia.
Run them from the repository root (paths are relative to it):

- `model_order.py`: a port of `model-order.jl` (`REV1`, `REV2`, other `Params`).
- `validate.py`: compares the port with the Julia model's estimates and order positions, as
  exported by `model-scores.jl` (`GK_CALIB_JULIA_SCORES`).
- `analyse.py`: the model's errors per TC against a sweep (`GK_CALIB_SWEEP`, default
  `tuning/verify/configs.arrow`): rank correlation, the best configurations missing from the
  order, measured/estimated time per kernel, edge and indexing.
- `regress.py`: fits the per-kernel, indexing, edge and padding factors on the TCs that were not
  held out.
- `calib.py`: per-TC bases (`build_base`, cached in `GK_CALIB_CACHE`), fast re-ordering under a
  parameter set (`order`), and the replay (`replay`): the real order restricted to the sweep's
  timed configurations, with every 10th slot from a random order, as in the tuner.
- `evalp.py <set> <TCs>`, `summ.py <sets...>`: replays parameter sets and summarises them.
- `evalf.py <TCs> [soft]`: replays revision 3's random slots (drawn from the configurations the
  model estimates within k times its best estimate) for several k and random shares.

The held-out TCs (1-7, 15-18, 31-48; TC8 moved to the design set for revision 3) must not be
used to choose parameters.
