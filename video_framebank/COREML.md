# Frame-bank Core ML export (verification build)

This exports Sophia's `video/framebank` model for **one object, initialized by a box**, with forward video propagation. The optional Swift integration is described in `SWIFT.md`. The photo path is unaffected. These are float32 verification packages, not a phone performance claim or a quantized release.

## Reproduce

From the repository root, in a Python 3.12 environment:

```sh
bash video_framebank/setup.sh
python -m pip install -r video_framebank/requirements-coreml.txt
python video_framebank/prepare_coreml_clip.py
python video_framebank/capture_reference.py \
  --frames video_framebank/out/reference_frames --box 380,355,890,665 \
  --out video_framebank/out/golden
python video_framebank/export_coreml.py \
  --golden video_framebank/out/golden --out video_framebank/out/coreml
python video_framebank/validate_coreml.py \
  --packages video_framebank/out/coreml --golden video_framebank/out/golden \
  --frames video_framebank/out/reference_frames --out video_framebank/out/validation
python video_framebank/validate_coreml_prompts.py \
  --golden video_framebank/out/golden --packages video_framebank/out/coreml \
  --out video_framebank/out/validation/prompts.json
```

Use fresh output directories for a new reference clip. `prepare_coreml_clip.py` extracts the first 18 frames of EdgeTAM's bundled `23_racecar.mp4`. The capture manifest records frame hashes, adapter hash, dependency commits and PyTorch version. The reference is run before applying any export adaptations.

The export command converts each component in its own process. A combined-process conversion crashed locally; isolated conversion succeeded. The validation runner retains each model's previous NumPy input buffers through the next prediction. Without that lifetime guard, this Mac's Core ML Python bridge crashed during input-binder cleanup. The guard changes ownership only, not numerical values. Neither issue is evidence about Swift runtime behavior.

## Model boundary

All tensors are **float32**, NCHW unless stated otherwise, batch size one. Deployment target: iOS 18 / macOS 15. Validation uses macOS Core ML `CPU_ONLY`.

| Package | Inputs | Outputs |
|---|---|---|
| `ImageFeatures` | `image [1,3,1024,1024]` | `high0 [1,32,256,256]`, `high1 [1,64,128,128]`, `pixel [1,256,64,64]` |
| `BoxDecoder` | `pixel`, `high0`, `high1`, `coords [1,2,2]` | `masks [1,1,256,256]`, `high_masks [1,1,1024,1024]`, `ptr [1,256]`, `score [1,1]` |
| `MemoryAttention` | `pixel`, `memory [1,N,64]`, `memory_pos [1,N,64]`, `key_cos [1,N,128]`, `key_sin [1,N,128]` | `conditioned [1,256,64,64]` |
| `TrackDecoder` | conditioned features under the input name `pixel`, `high0`, `high1` | Same outputs as `BoxDecoder` |
| `PromptMemoryEncoder` | **unconditioned** `pixel`, `mask [1,1,1024,1024]`, `score [1,1]` | `memory [1,512,64]`, `memory_pos [1,512,64]` |
| `MemoryEncoder` | Same inputs as prompt memory encoder | Same outputs as prompt memory encoder |

`score` is an object-presence logit, not an IoU estimate. Masks are logits, with foreground at `> 0`. The decoder packages retain reference mask selection, object-pointer selection and no-object handling. The initial box decoder adds the learned no-memory embedding internally; do not add it again in Swift. Prompt memory binarizes the high-resolution mask; later memory uses its sigmoid. These are separate packages to preserve that distinction.

### Preprocessing and coordinates

Match the reference video loader: resize the RGB frame to **1024 by 1024**, convert to [0,1], then normalize channels by mean `[0.485,0.456,0.406]` and std `[0.229,0.224,0.225]`. The reference uses Pillow's RGB resize. The exported encoder includes the antialiased 1024-to-512 resize. Box corners are `[x0,y0,x1,y1]`, scaled independently by `1024 / originalWidth` and `1024 / originalHeight`, and reshaped to `[1,2,2]`. Output masks stretch back to original frame dimensions.

**Do not reuse the app's letterboxing or its single max-dimension prompt scale.** The current app encoder also exposes only the final embedding; these adapters need intermediate features. `ImageFeatures` exports the L0 encoder, all three adapters, and decoder high-resolution projections together.

The reference L0 neck uses bicubic interpolation, which the converter does not support. `FixedResize` implements the same fixed-size linear interpolation operator using separable constant matrices, including antialiasing at the encoder input. It does not replace bicubic with bilinear. The memory-attention rotary embedding is expressed using real sine/cosine operations instead of complex tensors, preserving the reference calculation.

### Host-owned memory state

A Swift implementation must preserve the reference's packing order and state transitions:

- First frame: image features → box decoder → prompt memory encoder. Keep this prompt memory and its object pointer.
- Later frames: image features → memory attention → tracking decoder → memory encoder. Feed the **current unconditioned** pixel features to the memory encoder.
- Spatial memory: prompt frame first, followed by available non-prompt memories from oldest to newest among the previous six processed frames. The prompt frame is not duplicated as a non-prompt frame.
- Add learned temporal position index 6 to prompt memory positions. For a previous non-prompt frame of age `a` (1…6), add index `a-1`.
- Pointer history is separate from spatial memory: prompt pointer first, followed by up to 15 recent non-prompt pointers, newest first. Split each 256-vector into four 64-channel tokens and append after all spatial tokens. Their positional embeddings are zero.
- Each spatial frame has 512 tokens: the first 256 have identity rotary coefficients; the last 256 use the exported key rotary coefficients. Every pointer token has identity coefficients. `rotary_keys()` is the executable reference.
- `N` is genuinely variable, bounded 516…3648. No zero-padded dummy memories are introduced. All four sequence inputs must have the same valid `N`; the bounds alone do not make arbitrary token arrangements valid.
- The reference video predictor rounds spatial memory features to **bfloat16** before caching, then promotes them when packing attention inputs. This is distinct from float16 and from Sophia's optional simulated int8 mode. The end-to-end check preserves this behavior through the Python host. Swift must match it or separately validate a different storage policy.
- Clear all spatial memories and pointer history when selecting a new object or restarting tracking. Do not combine this path with the app's box-feedback, motion-prediction or re-ID updates.

`host-constants.json` describes the little-endian float32 binary files for temporal positions and rotary coefficients. The export validation uses EdgeTAM's Python host. Separate native Swift state, preprocessing and sequence checks are documented in `SWIFT.md`; iPhone timing remains pending.

## Validation and scope

See `COREML_RESULTS.json` for the measured results. Component checks require finite outputs, matching shapes, and `atol=0.005, rtol=0.005`. The temporal feedback test requires mask IoU ≥ 0.99 with the Python reference on every frame. These gates are set in the validation scripts, not inferred from a successful conversion.

The smoke test covers initialization, growing/full spatial memory, eviction, and saturated pointer history. Separate prompts target another car and a sky region to check that box coordinates are not frozen by tracing. This is not a DAVIS benchmark, a broad accuracy claim, or an iPhone latency measurement. Initial masks/click prompts, correction prompts, multiple objects, reverse tracking and model quantization are outside the exported contract.

The optional CUDA connected-components hole-filling extension is unavailable on this Mac and is skipped by both runs. No int8 memory simulation is enabled. The comparison therefore checks the available float32 reference computation (with its bfloat16 memory cache), not every optional setting in Sophia's evaluation.
