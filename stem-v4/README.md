# Stem v4 experimental

Five float32 stereo outputs including piano. The model accepts 352,800 stereo frames at 44.1 kHz and needs TensorFlow Lite with Select TF Ops. Download the raw TFLite file (49,355,344 bytes) or decompress the gzip file once before loading it. Both contain the same model.

## What changed

Starting from v3 Half 8s, the graph processes 448 internal frames instead of 512, preserving the external window. One linear encoder–decoder pair now has 320 hidden channels instead of 512. The conversion computes a low-rank projection using a blend of synthetic activation second moments and an isotropic input prior. It folds the projection into the existing INT8 filter pair and encoder bias. No training or custom runtime is required.

This adapts the weighting principle of [Distribution-Aware Tensor Decomposition](https://arxiv.org/abs/2511.04494) to a pair of existing convolutions. [Real-Time Music Source Separation on a Low-Power Audio DSP](https://arxiv.org/abs/2609.12201) motivates testing the compute cost and the consequences of changing context separately. Its separator is a different architecture.

## Measurements and limitations

Median 8-second inference time fell from 1.078 s for v3 Half to 0.937 s for v4 in five alternating pairs with four CPU threads and a warmup on this Linux host. The timings include copying outputs and checking finiteness. Android performance remains untested.

Four excerpts from three recordings produced five finite outputs. Peak sample difference from v2 reached 0.12442, versus 0.03828 for v3 Half. The largest v4 difference from v3 Half was 0.09113. These exceed the earlier 0.0002 near-equivalence criterion. Differences from an older model do not determine separation quality. Listen and test on-device before considering rollout.

The tagged source includes metrics.json with per-stem comparisons (2, 3 and 4 refer to v2, v3 Half and v4). Fixtures were the first and last eight seconds of Deezer's Spleeter example, plus eight seconds starting at 60 s in SoundHelix Songs 1 and 2. Calibration used only the synthetic input in verify.py. The release workflow checks the pinned calibration and TFLite hashes. The speed.py flags --v2 and --v3 select baseline and candidate respectively.

SHA-256 of the uncompressed model is `f76a7013f8071ce26fd664039659101b58b7b776f0cbf99896c5675d93ea0827`.
