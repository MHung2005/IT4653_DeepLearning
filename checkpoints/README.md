# Checkpoints

Release assets for the official Track A and Track B results in [`results/`](../results/).

They are **not committed to Git** (~3.42 GiB required, plus 958 MB optional diagnostic). Upload them to GitHub or Hugging Face, then fetch and verify them.

| File | Track | Step | Role | SHA-256 |
| --- | --- | ---: | --- | --- |
| `track_a/sparnet_25k.pt` | A | 25,000 | SPARNet-x4-L1 Track A final test | `8f991195542340fba5f3f0bf5aaf8d44a30e32c57fb32a506467a1673b66c87a` |
| `track_a/hifacegan_10k.pt` | A | 10,000 | HiFaceGAN-x4-L1 Track A final test | `962d310bfb2ded572bf499a6c4e8169b3744d619b24067df3a7f442f3b0fefab` |
| `track_a/psfrgan_10k.pt` | A | 10,000 | PSFRGAN-x4-L1 Track A final test (includes `parse_net.*`) | `3e25337d61ef348ed498e1853c9bf4e371db0812e14546b8ca5859f5871db9d5` |
| `track_a/psfr_fpn_10k.pt` | A | 10,000 | PSFR-FPN-x4 ParseNet for Track A evaluation | `4d1b9bf8624c8b6d98b39e5d8e29c8aee5bada2220a6a178531ceeddf18bf43e` |
| `track_b/sparnet_best.pt` | B | 21,000 | SPARNet-x4-L1 Track B final test | `78186797fe5c91166bf2df1a3d71c1b1c070ff964a0c07cdda154a4738695e07` |
| `track_b/hifacegan_best.pt` | B | 25,000 | HiFaceGAN-x4-L1 Track B final test | `27ba110970a9087337eb85579fb056241e578b7c6bba5b0927ed65a5527dac98` |
| `track_b/psfrgan_best.pt` | B | 21,000 | PSFRGAN-x4-L1 Track B final test (includes `parse_net.*`) | `d52a492ad7c4476d33dbf2b95fcf318ec4654dd39f003948b8f7cbd98a44bc55` |
| `track_b/hifacegan_25k_bn_recal.pt` (optional) | B | 25,000 | BatchNorm diagnostic copy; not used for final metrics | `479de13e27b1f4de6dae14cb4aa794ded921b4f7fd546a457119d67d913ef7fa` |

`checkpoints/manifest.json` is the machine-readable source of truth: expected size, SHA-256, model args, role, and expected outputs.

## GitHub Release

```bash
gh release create checkpoints-v1 \
  runs/checkpoints/track_a/sparnet_25k.pt#sparnet_25k.pt \
  runs/checkpoints/track_a/hifacegan_10k.pt#hifacegan_10k.pt \
  runs/checkpoints/track_a/psfrgan_10k.pt#psfrgan_10k.pt \
  runs/checkpoints/track_a/psfr_fpn_10k.pt#psfr_fpn_10k.pt \
  runs/checkpoints/track_b/sparnet_best.pt#sparnet_best.pt \
  runs/checkpoints/track_b/hifacegan_best.pt#hifacegan_best.pt \
  runs/checkpoints/track_b/psfrgan_best.pt#psfrgan_best.pt \
  --title "Checkpoints v1"
```

Then point the manifest or download command at the repository:

```bash
python -m tools.fetch_checkpoints --base-url \
  https://github.com/<owner>/<repo>/releases/download/checkpoints-v1
```

Also fill `release.github_base_url` in `checkpoints/manifest.json` so the command works without options.

## Hugging Face

```bash
huggingface-cli upload <owner>/face-sr-checkpoints runs/checkpoints --repo-type model
python -m tools.fetch_checkpoints --url-template \
  "https://huggingface.co/<owner>/face-sr-checkpoints/resolve/main/{path}"
```

## Fetch and verify

```bash
# Download from the source configured above.
python -m tools.fetch_checkpoints --base-url ...

# Check everything already present.
python -m tools.fetch_checkpoints --verify-only

# Check only selected files.
python -m tools.fetch_checkpoints --files track_b/psfrgan_best.pt
```

Verification is byte-exact: expected size plus SHA-256 from `checkpoints/manifest.json`.

Expected result snapshots are in [`results/`](../results/): Track A final test [`results/final_test_2824_v1/comparison_test2824.json`](../results/final_test_2824_v1/comparison_test2824.json) and Track B final report [`results/track_b_b4_v1/reports/b4_final_test_report.json`](../results/track_b_b4_v1/reports/b4_final_test_report.json).
