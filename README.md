# burn-precision-protocol

An agent skill (standard `SKILL.md` format) that recommends **numerical precision protocols** — per-module storage / compute / accumulation dtype plans — for running pretrained models on the [Burn](https://github.com/tracel-ai/burn) deep-learning framework (burn-wgpu, cubecl-cuda, burn-flex CPU).

## What it does

Given a model and a target backend, the skill produces:

- a dtype recommendation per module (f16, bf16, or f32 islands over a bf16 stream);
- performance and memory expectations grounded in measured hardware dtype rates;
- acceptance criteria (stage-wise parity against a PyTorch oracle, calibrated tolerances, an independent end-to-end semantic check).

The decision procedure is measurement-driven: **probe the model's numeric range first, verify backend capability with a minimal spike, then declare the protocol**. Model-family priors ("diffusion models all run in f16") are explicitly demoted to probe-ordering hints — never grounds for a recommendation.

Two validated reference cases are baked in:

- **Case A (f16-safe)** — Hy-MT 1.8B translation LLM: f16 storage + f32 accumulation, zero performance penalty.
- **Case B (f16 overflow)** — Mage-Flow-Edit DiT: the residual stream reaches 7.8e9 (f16 max is 65504), so bf16 storage with f32 matmul islands on the WGSL path; measured 0.43× vs torch-MPS, with the ceiling analysis explaining why.

## Contents

- Range-first decision tree, including the decisive test: if the PyTorch reference itself NaNs in f16, the property belongs to the model — stop, and don't reach for clipping (`0×inf=NaN` happens first).
- Backend capability matrix (WGSL / direct-MSL / direct-SPIR-V / CUDA / CPU) — **snapshot 2026-08, cubecl 0.11.0-pre.2; re-verify before citing**, this layer rots fast.
- Measured rate ratios on Apple Silicon (16-bit matmul ≈ 3× f32) for setting realistic performance targets.
- Anti-patterns with recorded failures: whole-model f32, quantization as a speedup, custom kernels vs tuned matmul (1.11× at batch 1, 0.52× at batch 4), weak-baseline speedups cited as compute advantage.
- Acceptance criteria: tolerance = measured deviation × ≥2× margin with cited sources; oracle self-noise floor first; **no performance claims while any precision gate is red**.

## Install

```sh
git clone https://github.com/huahuadeliaoliao/burn-precision-protocol \
  ~/.kimi-code/skills/burn-precision-protocol
```

Or copy `SKILL.md` into your agent's skills directory (user scope `~/.kimi-code/skills/<name>/`, or the equivalent project-scope location). The file follows the common `SKILL.md` convention (YAML frontmatter with `name`/`description`), so it loads in Kimi Code and other agents that adopt the same format.

## Origin and maintenance

Distilled from two real porting efforts on Apple Silicon: a BF16-only diffusion DiT on burn-wgpu (15 GB memory gate, parity-verified against PyTorch) and an f16 LLM runtime with custom cubecl kernels. The methodology (probe → declare → verify) is durable; the backend matrix is a dated snapshot — please update it as cubecl/wgpu evolve, and treat anything version-stamped as a hint to re-measure rather than a fact to trust.
