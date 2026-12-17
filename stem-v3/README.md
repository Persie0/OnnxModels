# Stem v3 Half

Experimental five-stem Spleeter models for TensorFlow Lite with Select TF Ops. Pick one file. Each is 51,816,032 bytes, 49.4% smaller than the 102,427,888-byte v2 model.

- **5stems_half_8s.tflite** accepts 352,800 stereo frames at 44.1 kHz, matching the v2 input and five float32 output shapes.
- **5stems_half_520192.tflite** accepts 520,192 stereo frames at 44.1 kHz. Update chunk length and buffers before use. With a one-second overlap, this window covers a three-minute track in 17 calls versus 26. Different chunk boundaries can change the separation.

The 25 largest filters use per-channel INT8 storage. Fifteen smaller filters stay in FP16. Computation remains float32, so file savings do not imply proportional RAM or speed savings.

## Validation

TensorFlow CPU 2.16.1 produced five finite stereo outputs. The eight-second model differed from v2 by up to 0.01773 on two overlapping excerpts of the same recording and 0.01572 on a synthetic mixture. The longer model differed by up to 0.00902 on looped music compared with v2 weights at the same window length. Both exceed the 0.0002 near-equivalence target. These are sample differences, not listening scores. Test on-device before rollout.

The tagged source includes the SHA-pinned build workflow, verification script and paired timing script. See THIRD_PARTY_NOTICES.md for attribution.

## SHA-256

```
eecf3393deb66bea6a8860834f3cc9b22b35d55f1a5097d34d3cd17412381f2d  5stems_half_8s.tflite
e070fdc8e43f2976ba005b0401bd3b2853fd60cbcf6309a9da4e0489b3d9fcf8  5stems_half_520192.tflite
```
