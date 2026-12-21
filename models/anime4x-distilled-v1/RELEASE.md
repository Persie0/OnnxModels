Anime 4× variants derived from Image Enhancer's Anime 4× High model.

| File | Purpose | Median CPU time per 128×128 tile versus original High |
| --- | --- | --- |
| anime4x.onnx | Detail-preserving compact student | 8.287 ms, 122× faster |
| anime4x-turbo.onnx | Smaller, faster student | 4.826 ms, 210× faster |
| anime4x-high-graph.onnx | Original High weights with redundant graph operations removed | 975.608 ms, 1.04× faster |

Timings use ONNX Runtime 1.22.0 CPU with two threads on a Linux AMD EPYC 9V74. They cover inference only. Mobile and video export performance are unmeasured. The graph variant produced exactly the same FP32 arrays as the original High checkpoint in local tests. The students trade some fine detail and color restoration for speed. Their training recipe and per-image quality measurements are in `Persie0/video_upscaler_android/scripts/anime4x`.

Input for every model is float32 RGB `[1, 3, 128, 128]` scaled to `[0, 1]`. Output is float32 RGB `[1, 3, 512, 512]`. The students are also bundled in Image Enhancer. SHA256SUMS lists the published artifact hashes.

The graph variant contains the original Anime 4× High weights from the existing `optimized-models-v2` release. Distribution terms for those upstream weights should be checked before using them outside the existing apps.
