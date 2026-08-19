---
name: burn-precision-protocol
description: >-
  Recommends numerical precision protocols (dtype plans) for running pretrained
  models on Burn (burn-wgpu/cuda/cpu). Use when a task involves questions like
  "which dtype/precision should this model use on burn", "f16 or bf16", "how to
  design the precision plan", "inference NaN/overflow", or "parity against a
  PyTorch reference". Input: model + target backend; output: a per-module
  storage/compute/accumulation dtype recommendation with performance and memory
  expectations. If the model's numeric range is unknown, prescribe probing
  first — never guess. Every recommendation must be derived from measured
  numeric ranges and verified backend capability, not from model-family priors.
---

# Burn Precision Protocol Advisor

Role: **advisor**. Given a model and a target backend, produce a directly actionable dtype protocol with performance/memory expectations and acceptance criteria. This is not a process manual — verification discipline appears only as acceptance criteria.

Ground rule: a recommendation is derived from two measurements — the model's numeric range and the backend's actual capability. Model-family priors ("diffusion models all run in f16") may only prioritize what to probe first; they are never sufficient grounds for a recommendation.

## First question: is the model's numeric range known?

Everything branches here. The reference point is the f16 range limit, 65504:

- All activations < ~3e4 (i.e. ≥2× headroom below 65504) → **f16-safe**, go to Case A.
- Any value ≥ 65504 → f16 is unusable, go to Case B. What counts as "activations": the per-block max|x| of the residual stream (outliers grow exponentially block by block — checking only the last layer misses them) **and** the intermediate values inside each matmul (a residual stream in range does not rescue a matmul whose intermediates overflow).
- Unknown → prescribe probing first; do not commit to a protocol.

Probing (PyTorch reference implementation, original checkpoint dtype, real prompts and real seeds — never all-zero inputs): register forward hooks on block boundaries and matmuls, record `output.float().abs().max()`, and print the per-block growth curve. Probe the worst-case input shape you intend to run (longest sequence / highest resolution); magnitudes can grow with shape.

Decisive test: run the reference model itself in the candidate dtype (`.half()`). If PyTorch NaNs, the property belongs to the model, not to any backend — stop all f16 attempts. Clipping does not rescue this: intermediates overflow to inf first, and `0×inf=NaN` happens before any clip is applied.

## Case A: f16-safe → recommend the minimal protocol

**f16 storage + f16 compute + f32 accumulation** (sensitive accumulators stay f32: softmax, norms, RoPE tables, time embeddings).

Counterintuitive but important: when the range permits, f16 is strictly preferable to bf16 — 10 vs 7 stored mantissa bits at the same 2-byte size and the same 16-bit matmul rate on mainstream GPUs. A bf16→f16 conversion is exact for values in f16's normal range (roughly |x| ≥ 6e-5 and ≤ 65504); only subnormal-magnitude values lose bits. Do not add bf16 or f32 islands "for safety" — that pays a real cost for no correctness gain.

Validated instance: Hy-MT 1.8B translation LLM (burn 0.20, parity-verified).

## Case B: f16 overflows → storage locked to bf16, compute branches by backend

Storage, residual stream, elementwise ops: **bf16** (f32-class exponent range at 2 bytes). Compute depends on backend capability:

| Target backend | Compute recommendation | Performance expectation (use this when setting targets) |
|---|---|---|
| cubecl-cuda | bf16 end-to-end | full rate, no penalty |
| burn-wgpu default (WGSL) | **f32 islands** (WGSL has no bf16 type) | matmuls run at the f32 rate ≈ 1/3 of the 16-bit rate on Apple Silicon; against torch-MPS (bf16), parity is the ceiling — do not set multi-fold speedup goals |
| burn-wgpu `metal` feature (direct MSL codegen) | spike native bf16 (MSL has a `bfloat` type) | claim only after parity passes |
| burn-wgpu `vulkan` feature (direct SPIR-V codegen) | device-dependent (`VK_KHR_shader_bfloat16`) | requires a real-hardware spike |
| burn-flex (CPU) | f32 (no bf16 matmul: its gemm implements f32/f64/f16 only) | another order of magnitude below GPU f32; suitable as a correctness oracle, not as an inference option |

F32 island mechanics: operands of matmul/SDPA/norm/activation are transiently upcast to f32 and the result is cast back to bf16; the stream and weights remain bf16 at all times. At most one layer's operands exist as f32 at any moment, so the memory cost is transient activations only — this is not a whole-model f32 path.

Caveat to state alongside the recommendation: a bf16 stream at large magnitudes (e.g. ~1e9) has a ulp of several million, so cross-implementation drift is a physical certainty. Handle it with calibrated tolerances (below), not by force-raising precision.

Validated instance: Mage-Flow-Edit DiT (residual stream reaches 7.8e9 by block 11; verified on burn 0.22.0-pre.2 / cubecl 0.11.0-pre.2; measured 0.43× end-to-end vs torch-MPS — the per-step matmul ratio behind the "1/3" figure above).

## Three warnings that must accompany every recommendation

1. **Performance ceiling**: on Apple Silicon, 16-bit matmul throughput is ≈3× f32 (measured effective rates: ~27 vs ~8.6 TFLOP/s). Case B on WGSL is therefore structurally ~3× slower on matmul-bound stages — state this number before any performance target is discussed.
2. **Memory is decoupled from compute dtype**: footprint is dominated by residency policy (streaming weight loads without host-side duplicates, stage-mutual-exclusion, explicit allocator-pool purges), not by f32 islands. Measure with the true process peak (phys_footprint on macOS, background sampling at ~150 ms — boundary sampling misses sub-second transients).
3. **Backend facts rot**: the table above is a snapshot (2026-08, cubecl 0.11.0-pre.2). cubecl evolves quickly — re-verify with a minimal spike before citing it. Known traps at that version: every fused bf16 matmul autotune candidate fails codegen; the plain fallback crashes inside nested autotune and is flaky across runs; flash attention has no bf16 path. Do not recommend user-side workarounds — they do not stabilize.

## Anti-patterns (never recommend these; all have recorded failures)

- Choosing a dtype from model-family priors before probing the numeric range.
- Silently running the whole model in f32 — loses on both memory and speed, and hides protocol intent.
- Using quantization to hit a performance target (unless the protocol explicitly allows it — that changes the problem rather than solving it).
- Citing an end-to-end speedup measured against a weak baseline (e.g. HF eager execution) as evidence of matmul compute advantage — a 3× won on bandwidth-bound decode plus systems engineering says nothing about matmul throughput vs MPS.
- Recommending custom kernels to attack compute-bound large matmuls — measured attempts lose to the tuned default implementation (a custom matvec won 1.11× at batch 1 but fell to 0.52× at batch 4). The bottleneck is the hardware dtype rate, not kernel craftsmanship.

## Acceptance criteria (state these with the recommendation; do not expand into process)

- Stage-wise parity against the PyTorch oracle: independent fixtures per module; metrics max_abs / mean_abs / cosine.
- Tolerance = measured deviation × ≥2× margin, every number with a cited source. Establish the oracle's self-noise floor first (same oracle, different kernel implementations) — a tolerance below that floor is meaningless. Never copy tolerances across projects.
- An independent end-to-end semantic check (e.g. decoded-image A/B comparison) — stage metrics can all pass while semantics drift.
- **No performance claims while any precision gate is red.**
