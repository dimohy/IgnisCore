---
name: "RotorQuant / PlanarQuant / IsoQuant"
description: "RotorQuant(Clifford rotor) → PlanarQuant(2D Givens) → IsoQuant(4D quaternion) 계열의 block-diagonal rotation 기반 KV 캐시 압축을 Vulkan Compute Shader로 구현한다. TurboQuant 대비 더 빠르고 파라미터 효율적인 대안."
version: "1.0"
owner: "team"
---

# 목적

- TurboQuant의 dense WHT를 **block-diagonal rotation**으로 대체하는 접근법을 참조 구현으로 활용한다.
- RotorQuant 계열 3개 알고리즘(RotorQuant, PlanarQuant, IsoQuant)의 구현체를 분석하여, IgnisCore의 Vulkan Compute Shader 구현에 활용한다.
- 소스코드 위치: `.github/skills/rotorquant-skill/src/`
- llama.cpp fork: https://github.com/johndpope/llama-cpp-turboquant (branch: `feature/planarquant-kv-cache`)

# 적용 시점

- TurboQuant 대안으로 block-diagonal rotation 기반 양자화를 구현할 때
- Prefill 속도가 중요한 시나리오 (PlanarQuant/IsoQuant의 O(d) rotation은 WHT의 O(d log d)보다 빠름)
- 2D Givens / 4D quaternion rotation을 Vulkan Compute Shader로 구현할 때
- 두 방식(TurboQuant vs RotorQuant 계열)을 비교 벤치마크할 때

# TurboQuant와의 관계

RotorQuant 계열은 TurboQuant과 **같은 프레임워크**(normalize → rotate → Lloyd-Max quantize → inverse-rotate)를 공유하되, **rotation 단계만 다르다**:

| 속성 | TurboQuant (WHT) | PlanarQuant (Givens) | IsoQuant (Quaternion) | RotorQuant (Clifford) |
|------|------------------|---------------------|-----------------------|----------------------|
| Rotation 구조 | Dense d×d | Block-diagonal 2×2 | Block-diagonal 4×4 | Block 3×3 (Cl(3,0)) |
| 파라미터 수 (d=128) | 16,384 | 128 | 128 | ~2,400 |
| FMAs per rotation | O(d log d) | O(d) — 4 FMAs/pair | O(d) — 16 FMAs/block | O(d) — ~28 FMAs/block |
| Prefill 속도 | baseline | **5.3x faster** | ~5x faster | ~3x faster |
| Decode 속도 | baseline | **28% faster** | ~25% faster | ~similar |
| PPL (3-bit, Llama 8B) | 7.07 | 7.05 | **6.91** | ~7.0 |
| 상태 | Production (llama.cpp) | **Production (llama.cpp)** | **Production (llama.cpp)** | Research only |

> **결론**: PlanarQuant(가장 단순, 가장 빠름)과 IsoQuant(가장 좋은 품질)이 실전 투입 수준. RotorQuant 자체는 연구용.

---

# 알고리즘 패밀리

## 1. PlanarQuant — 2D Givens Rotation (SO(2))

가장 단순하고 가장 빠른 변형. 인접 원소 쌍을 독립적으로 2D 회전.

### 핵심 수학

```
Forward rotation:  [v0', v1'] = [cos θ · v0 - sin θ · v1,  sin θ · v0 + cos θ · v1]
Inverse rotation:  [v0, v1]  = [cos θ · v0' + sin θ · v1', -sin θ · v0' + cos θ · v1']
```

- n_groups = ceil(d/2) 개의 독립 2D 회전
- 파라미터: n_groups × 1 = d/2 개의 각도 θ (seed에서 결정론적 생성)
- 4 FMAs per pair → 총 2d FMAs

### 인코딩 흐름

```
Input: x [D] (float)
  ↓
(1) L2 normalize → store norm as d (half)
  ↓
(2) Pad to even length, reshape to (n_groups, 2)
  ↓
(3) Per-pair Givens rotation: v_rot = R(θ_i) × v_i
  ↓
(4) Lloyd-Max quantize each coordinate: index = argmin |v_rot[j] - centroid[k]|
  ↓
(5) Pack indices into 3/4-bit format → qs[]
  ↓
Output: block { d, qs[] }
```

### 디코딩 흐름

```
Input: block { d, qs[] }
  ↓
(1) Unpack indices → centroid lookup
  ↓
(2) Reshape to (n_groups, 2)
  ↓
(3) Per-pair inverse Givens: v = R(-θ_i) × v_rot_i
  ↓
(4) Scale by norm d
  ↓
Output: x_hat [D]
```

### GLSL 의사코드

```glsl
// Rotation parameters (precomputed, stored as uniform)
// Per group: vec2(cos θ, sin θ)
layout(binding=2) readonly buffer RotParams { vec2 rot2[]; };

void planar_rotate_forward(inout float v0, inout float v1, uint group_id) {
    float c = rot2[group_id].x;  // cos θ
    float s = rot2[group_id].y;  // sin θ
    float t0 = c * v0 - s * v1;
    float t1 = s * v0 + c * v1;
    v0 = t0; v1 = t1;
}

void planar_rotate_inverse(inout float v0, inout float v1, uint group_id) {
    float c = rot2[group_id].x;
    float s = rot2[group_id].y;
    float t0 =  c * v0 + s * v1;  // transpose = negate sin
    float t1 = -s * v0 + c * v1;
    v0 = t0; v1 = t1;
}
```

---

## 2. IsoQuant — 4D Quaternion Rotation (SO(4))

PPL 최적 변형. 4D 블록을 quaternion sandwich product로 회전.

### 핵심 수학

SO(4)의 isoclinic 분해: $SO(4) \cong SU(2) \times SU(2)$

두 가지 모드:
- **IsoQuant-Full**: $T(v) = q_L \cdot v \cdot \bar{q_R}$ — full SO(4), 6 DOF per block
- **IsoQuant-Fast**: $T(v) = q_L \cdot v$ — isoclinic subgroup, 3 DOF per block

### Hamilton Product (quaternion multiply)

```glsl
// q = (w, x, y, z), Hamilton product: 16 multiplies + 12 adds
vec4 quat_mul(vec4 a, vec4 b) {
    return vec4(
        a.x*b.x - a.y*b.y - a.z*b.z - a.w*b.w,   // w
        a.x*b.y + a.y*b.x + a.z*b.w - a.w*b.z,   // x
        a.x*b.z - a.y*b.w + a.z*b.x + a.w*b.y,   // y
        a.x*b.w + a.y*b.z - a.z*b.y + a.w*b.x    // z
    );
}

vec4 quat_conj(vec4 q) {
    return vec4(q.x, -q.y, -q.z, -q.w);
}

// Forward: T(v) = q_L * v * conj(q_R)    [Full mode]
// Inverse: T^{-1}(v) = conj(q_L) * v * q_R
```

### 인코딩/디코딩

TurboQuant/PlanarQuant과 동일한 프레임워크:
1. Normalize → store norm
2. Pad to multiple of 4, reshape to (n_groups, 4)
3. **Quaternion forward rotation** per block
4. Lloyd-Max quantize per coordinate
5. Pack → store

디코딩: Unpack → centroid → **Quaternion inverse rotation** → scale by norm

---

## 3. RotorQuant — Clifford Cl(3,0) Rotor (연구용)

원본 논문의 접근. Clifford 대수의 rotor sandwich product로 3D 블록 회전.

### Cl(3,0) 기저

```
Multivector basis: [1, e1, e2, e3, e12, e13, e23, e123]
                   grade-0  grade-1     grade-2        grade-3
MV_DIM = 8  (2^3 = 8 components)
```

### Rotor Sandwich

```
R = cos(θ/2) + sin(θ/2) · B̂    (B̂ = unit bivector)
Forward:  R x R̃                 (̃ = Clifford reverse)
Inverse:  R̃ x R
```

- 벡터를 3개씩 묶어 grade-1 (e1, e2, e3)에 임베딩
- Rotor sandwich 후 grade-aware 양자화 (vector + trivector 별도 bitbudget)
- 파라미터: 3 per group (bivector 방향) — but 8 components per MV → 오버헤드

> **IgnisCore에서는 PlanarQuant 또는 IsoQuant를 우선 구현하는 것을 권장**. RotorQuant 자체는 하드웨어 정렬이 나쁘고 MV 확장 오버헤드가 있음.

---

# Lloyd-Max 코드북

TurboQuant과 **동일한 고정 센트로이드**를 사용:

```glsl
const float tbq_c3[8] = float[8](
    -2.1520, -1.3440, -0.7560, -0.2451,
     0.2451,  0.7560,  1.3440,  2.1520
);

const float tbq_c4[16] = float[16](
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9423, -0.6568, -0.3880, -0.1284,
     0.1284,  0.3880,  0.6568,  0.9423,
     1.2562,  1.6180,  2.0690,  2.7326
);
```

---

# QJL (Quantized Johnson-Lindenstrauss) 보정

TurboQuant과 **완전히 동일한 메커니즘**. QJL은 rotation 방식에 독립적:

```
Stage 1: MSE quantizer (PlanarQuant/IsoQuant/RotorQuant)
Stage 2: QJL 1-bit sign on residual (same math as TurboQuant)

Inner product correction:
  <y, x> ≈ <y, x_mse> + d_qjl × √(π/2)/m × Σ(y_proj[i] × sign_i)
```

> PlanarQuantProd = PlanarQuantMSE + QJL (K 전용, V에는 MSE만)

---

# Deferred Quantization (핵심 최적화)

RotorQuant 계열의 **가장 큰 실전 이점**:

```
Prefill 단계: K 캐시를 FP16으로 저장 (양자화 스킵)
  → Prefill 중 rotation/quantize 오버헤드 제로
  → 오차 누적(error compounding) 방지

Decode 단계: 새 토큰의 K를 양자화하여 저장
  → 이전 FP16 K들도 점진적으로 양자화 변환 (double-buffer)
```

**효과**: Prefill 속도 5.3x 향상(TurboQuant 대비), PPL 3x 개선(roundtrip 대비)

---

# V Cache Inverse Rotation

TurboQuant(WHT)과의 핵심 차이점:

- **TurboQuant**: WHT는 attention weighted sum에서 자기상쇄(self-cancelling) 성질이 있어 V에 separate inverse transform이 불필요한 경우가 있음
- **PlanarQuant/IsoQuant**: **V dequant 시 반드시 inverse rotation을 적용해야 함** — Givens/quaternion rotation은 attention 가중합에서 자동 상쇄되지 않음
- llama.cpp fork의 commit `6e5a4aa`에서 이 문제를 수정 — inverse rotation 미적용 시 PPL 15,369 → 적용 후 7.05

---

# 핵심 소스 파일 맵

| 구현 목적 | 참조 파일 (rotorquant-skill/src/) | IgnisCore 대응 |
|-----------|----------------------------------|---------------|
| PlanarQuant 알고리즘 | `turboquant/planarquant.py` | GLSL planar rotation 셰이더 |
| IsoQuant 알고리즘 | `turboquant/isoquant.py` | GLSL quaternion rotation 셰이더 |
| RotorQuant 알고리즘 | `turboquant/rotorquant.py` | (참고용, 연구) |
| Clifford 대수 | `turboquant/clifford.py` | (참고용, 연구) |
| Lloyd-Max 코드북 | `turboquant/lloyd_max.py` | GLSL 상수 배열 |
| QJL 보정 | `turboquant/compressors.py` | GLSL QJL 셰이더 |
| CUDA dequant 커널 | `turboquant/csrc/` | GLSL 참조 |
| Triton 커널 | `turboquant/triton_planarquant.py` | Vulkan 병렬화 참조 |
| Triton IsoQuant 커널 | `turboquant/triton_isoquant.py` | Vulkan 병렬화 참조 |
| Metal 셰이더 | `turboquant/rotor_fused.metal` | Compute shader 참조 |
| PPL 벤치마크 | `turboquant/benchmark_perplexity.py` | 검증 스크립트 |
| llama.cpp 통합 | llama.cpp fork (별도 repo) | KV 캐시 통합 |

---

# Vulkan 구현 매핑 가이드

## PlanarQuant (추천 — 가장 단순)

```
셰이더 파일:
  planar_encode.comp    — KV 벡터 → planar3/planar4 블록
  planar_decode.comp    — planar3/planar4 블록 → KV 벡터
  planar_attention.comp — Q·K_planar dot product + optional QJL

Workgroup layout:
  - 1 invocation per 2D pair (n_groups invocations per vector)
  - 또는 1 invocation per vector (sequential pairs, 더 단순)

Rotation 파라미터:
  - Uniform buffer: vec2[n_groups] = {(cos θ_i, sin θ_i)}
  - 컨텍스트 초기화 시 1회 생성 (seed 기반 결정론적)
```

## IsoQuant (추천 — 최고 품질)

```
셰이더 파일:
  iso_encode.comp    — KV 벡터 → iso3/iso4 블록
  iso_decode.comp    — iso3/iso4 블록 → KV 벡터
  iso_attention.comp — Q·K_iso dot product + optional QJL

Workgroup layout:
  - 1 invocation per 4D block (n_groups invocations per vector)

Rotation 파라미터:
  - Uniform buffer: vec4[n_groups] × 2 = {q_L_i, q_R_i} (Full mode)
  - 또는: vec4[n_groups] = {q_L_i} (Fast mode)
```

## 블록 메모리 레이아웃

PlanarQuant/IsoQuant의 블록 구조는 TurboQuant과 동일:

```
planar3 / iso3 (3-bit, 256 elements):
  struct block_planar3 {       // 98 bytes
      half   d;                // L2 norm
      uint8  qs[96];           // 256 × 3 bits packed
  };

planar4 / iso4 (4-bit, 256 elements):
  struct block_planar4 {       // 130 bytes
      half   d;                // L2 norm
      uint8  qs[128];          // 256 × 4 bits packed
  };
```

> 블록 구조가 TBQ3/TBQ4와 동일하므로, **패킹/언패킹 코드 재사용 가능**. rotation만 교체하면 됨.

---

# 구현 시 주의사항

1. **V dequant에는 반드시 inverse rotation을 적용** — WHT와 달리 Givens/quaternion은 자기상쇄되지 않음
2. **Deferred quantization 구현 시 double-buffer** — prefill 중 FP16 저장, decode 시 점진적 양자화
3. **Rotation 파라미터는 seed 기반 결정론적 생성** — 인코딩/디코딩 시 동일 seed 사용 필수
4. **float32 정밀도로 rotation 수행** — half로 rotation 시 정밀도 누적 오차 발생
5. **PlanarQuant이 가장 Vulkan 친화적** — pair-wise 독립 연산 = 완벽한 병렬화, inter-element dependency 없음

# 참고 문서

- RotorQuant paper: https://www.scrya.com/rotorquant.pdf (Clifford algebra vector quantization)
- IsoQuant paper (arXiv:2603.28430): https://arxiv.org/abs/2603.28430 (SO(4) isoclinic rotations)
- TurboQuant (ICLR 2026): https://arxiv.org/abs/2504.19874 (baseline comparison)
- RotorQuant repo: https://github.com/scrya-com/rotorquant
- IsoQuant/PlanarQuant (ParaMind2025): https://github.com/ParaMind2025/isoquant
- llama.cpp fork: https://github.com/johndpope/llama-cpp-turboquant/tree/feature/planarquant-kv-cache
- QJL paper: https://arxiv.org/abs/2406.03482
