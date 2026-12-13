# UniDriveVLA Research & Engineering Logs

> **Purpose**: Keep a verifiable ledger of every adopted, dropped, neutral, and open change across
> open-loop (`nuScenes`), pseudo-closed-loop (`NAVSIM`), and closed-loop (`LEAD` / `Bench2Drive` / `NeuroNCAP`)
> evaluations so no ablation is repeated blindly and no metric gain is accepted below the seed noise floor.

---

## Decision Legend

- **`Adopted`**: Verified improvement above the benchmark noise floor with zero regression on safety / protocol parity.
- **`Dropped`**: Negative, neutral-with-complexity, or causally harmful change; explicitly recorded to prevent re-introduction.
- **`Neutral`**: Within noise floor; retained only as an opt-in switch (`default: off`) if useful for specific regimes.
- **`Open`**: Implemented behind a clean opt-in switch; awaiting controlled multi-seed GPU ablation.

---

## Mandatory Entry Template

```markdown
### [YYYY-MM-DD] <Short Experiment Title> — `Adopted | Dropped | Neutral | Open`

- **Baseline Commit**: `quirk-fix@<sha>`
- **Pinned Eval Commits**:
  - NAVSIM: `<devkit version / sha>`
  - LEAD: `<sha>`
  - Bench2Drive: `<sha>`
  - NeuroNCAP: `<sha>`
- **Switch / Config Diff**: `profile.<key>=<val>` (default remains `<legacy_val>`)
- **Compute Budget**: `<N> x <GPU>, <steps/epochs>, <wall hours>`
- **Noise Floor**: `±<x.x>` across `<K>` seeds
- **Multi-Metric Results**:

| Benchmark | Split | Primary Metric | Δ vs Baseline | Secondary Metrics (NC / DAC / TTC / Coll / L2) |
| :--- | :--- | :---: | :---: | :--- |
| NAVSIM | `navtest` / `navhard_two_stage` | PDMS / EPDMS | `+/-0.0` | ... |
| LEAD | `val` / CARLA LB 2.0 | DS / RC / IS | `+/-0.0` | ... |
| Bench2Drive | `val` / closed-loop 220 | DS / SR | `+/-0.0` | ... |
| nuScenes | `val` (upstream) | avg L2 / Coll | `+/-0.0` | ... |

- **Findings & Failure Modes**: <concise root cause>
- **Rollback**: <exact single-flag revert>
```

---

## Ledger

### [2026-12-04] Framework Hardening (A0–A6) & 4 Optional Model Switches (B1–B4) — `Open`

- **Baseline Commit**: `quirk-fix@66aaedb` (upstream / main parity baseline, 43/43 CPU regression checks).
- **Framework Engineering (`Track A`, zero class rewrites)**:
  - `A0`: Shared `relocate_missing_assets` across `serve.py` and `infer.py`.
  - `A1`: Startup declarative contract (`drivevla/contract.py`) with static profile checks, 1-sample >20% timestamp-interval fail-fast, and held-out split leakage rejection.
  - `A2`: Generic `cache_manifest.json` signature checking (`drivevla/data/cache_manifest.py`) with exact per-field diff and legacy warning fallback.
  - `A3`: Lock-free evaluation sharding (`shard_index/num_shards`), Parquet/JSONL trajectory export, zero-tolerance coverage merge (`eval/sharding.py`), `faulthandler`, `sched_getaffinity`, and `StepWatchdog` (`train/runtime_ops.py`).
  - `A4`: `train.keep_last_n_resume` DCP pruning + `train.keep_last_n_epoch_ckpts` + standalone `tools/soup_checkpoints.py`.
  - `A5`: Vectorized NumPy physical plausibility filter (`tools/data_converter/plausibility.py`) behind `--plausibility-filter`.
  - `A6`: 2-batch fast-path numerical gate (`tools/verify_fast_paths.py`) + atomic NVMe Copy-on-Read mirror (`data/local_mirror.py`).
- **Model / Inference Switches (`Track B`, defaults preserve `66aaedb` except NAVSIM GT ego fix)**:
  - `B1` (`profile.flow_noise_temperature`, default `1.0`): set `0.0` for deterministic zero-init ODE denoising (0-retrain A/B via CLI).
  - `B2` (Open/Closed-loop Ego Status Separation):
    - NAVSIM: `config/profile/navsim.yaml` sets `infer_use_gt_ego_status: true` (fixes train/infer GT velocity+accel mismatch).
    - Closed-loop: LEAD `velocity_encoder` computes `speed / 25.0` and projection in `fp32`; B2D adds opt-in `profile.b2d_speed_only_status=true`.
    - Open-loop nuScenes (`w/o ego`): inference locked to `use_gt_ego_status=False`; opt-in `profile.train_pred_ego_status_prob=0.5` mixes detached stage-1 `ego_status_pred` during training.
  - `B3` (`profile.flow_num_noise_draws`, default `1`): opt-in sequence-packed multi-noise-draw training (`K=4`) with block-diagonal suffix mask & repeated RoPE positions (1.00× VLM + Sparse4D + KV-cache VRAM).
  - `B4` (LEAD-only `profile.lead_tp_empty_prob`, default `0.0`; `profile.lead_flow_decoupled_mask`, default `false`): independent 3-TP dropout to learnable `tp_null_token` (allocated only when enabled to keep legacy `strict=True` checkpoint parity) + decoupled RouteFlow/TrajFlow suffix attention mask.
- **Explicitly Excluded (`Dropped` by design review)**:
  - Physical-space `x_0` L1 loss & Uniform `t`, `lateral_lambda` / `jerk_penalty` / dynamic `CollisionLoss`, `with_depth_supervision=True`, duplicate QK-Norm (Qwen3 already has it), past camera frames, closed-loop speed noise/dropout, TP coordinate noise, hard-sample reweighting, higher `weight_decay`, Critic head, Heun / multi-sample averaging, PyTorch Lightning / CUDA Graph / 123D runtime lock-in.
- **Next Verification Gate**:
  1. Run `tests/run_checks.py` (all existing CPU checks + `check_garage_upgrades` + `check_framework_merge`) on the Linux training environment.
  2. Run 0-retrain `flow_noise_temperature=0.0` + NAVSIM `infer_use_gt_ego_status=true` A/B on existing checkpoints.
  3. Run controlled GPU ablations for `flow_num_noise_draws=4`, `train_pred_ego_status_prob=0.5`, and LEAD `lead_tp_empty_prob=0.5` + `lead_flow_decoupled_mask=true`.
