---
name: "TurboQuant KV 캐시 압축"
description: "TurboQuant(ICLR 2026, Google DeepMind)의 llama.cpp 구현체를 참고하여 Walsh-Hadamard Transform + Lloyd-Max 양자화 + QJL 보정 기반 KV 캐시 압축을 Vulkan Compute Shader로 구현한다."
version: "1.0"
owner: "team"
---

# 목적

- TurboQuant 알고리즘을 **Vulkan Compute Shader + C#** 으로 구현하기 위한 참조 지침을 제공한다.
- llama.cpp CUDA 구현체(`.github/skills/turbo-quant-skill/src/turboquant/`)를 **유일한 참조 구현**으로 삼는다.
- PRD Phase 5(TurboQuant KV 캐시 압축)를 이 스킬에 따라 구현한다.

# 적용 시점

- KV 캐시 양자화/역양자화 셰이더 구현 시
- Walsh-Hadamard Transform(WHT/IWHT) 구현 시
- Lloyd-Max 코드북 최적 센트로이드 계산/적용 시
- QJL(Quantized Johnson-Lindenstrauss) 잔차 보정 구현 시
- Attention sharpening 보정 적용 시
- head_dim별 자동 타입 매핑 구현 시

# 소스 참조 규칙

1. **알고리즘 세부는 반드시 llama.cpp 구현에서 추출한다** — 논문의 수식과 실제 코드가 다를 수 있다.
2. **메모리 레이아웃(블록 크기, 패킹 방식, 바이트 오프셋)은 코드에서 직접 확인한다.**
3. **CUDA 커널의 병렬화 패턴을 Vulkan workgroup으로 변환한다** — warp shuffle → subgroup op, shared memory → shared storage.
4. **llama.cpp 코드를 복사하지 않는다** — 알고리즘과 수학적 원리를 이해하여 C#/GLSL로 재구현한다.

# 핵심 소스 파일 맵

| 구현 목적 | 참조 파일 (turboquant/modified_files/) | IgnisCore 대응 |
|-----------|---------------------------------------|---------------|
| TBQ 타입 정의 (42~61) | `ggml/include/ggml.h` | `Model/ModelConfig.cs` |
| 블록 구조체 | `ggml/src/ggml-quants.h` | GLSL struct / C# struct |
| 양자화/역양자화 함수 | `ggml/src/ggml-quants.c` | GLSL Compute Shader |
| 타입 레지스트리 (크기/이름) | `ggml/src/ggml.c` | C# enum + 속성 |
| KV 캐시 통합 | `src/llama-kv-cache.cpp` | `Engine/KvCache.cs` |
| 컨텍스트 head_dim 매핑 | `src/llama-context.cpp` | `Engine/InferenceSession.cs` |
| CUDA attention 커널 | `ggml/src/ggml-cuda/template-instances/` | GLSL attention 셰이더 |
| CPU 참조 구현 | `ggml/src/ggml-cpu/` | C# CPU 폴백 |

---

# 알고리즘 개요

## 1. TurboQuant 타입 체계 (20개 타입, ID 42~61)

3개 패밀리 × head_dim 변형:

| 패밀리 | 구조 | K용 | V용 | 비고 |
|--------|------|-----|-----|------|
| **TBQ** | b-bit Lloyd-Max | ✅ | ✅ | 순수 MSE 양자화 |
| **TBQP** | (b-1)-bit MSE + 1-bit QJL | ✅ (K 전용) | ❌ | 내적 보정 포함 |

> **TBQP는 K 전용** — QJL 보정은 Q·K dot product에서만 의미가 있으며, V 캐시에 사용하면 오히려 품질 저하.

### head_dim별 서브타입 자동 매핑

| 접미사 | blck_size | 대상 head_dim | 비고 |
|--------|-----------|--------------|------|
| `_0` | 256 | 256 | 기본, Gemma 4 global attention |
| `_1` | 128 | 128 | Llama, Qwen3, Mistral |
| `_2` | 64 | 64 | 소형 모델 |
| `_3` | 64 (cross-head 8×64=512) | 64 | 실험적, 현재 미사용 |
| `_4` | 256+256+64(f16) | 576(MLA) | DeepSeek/GLM MLA |

사용자 입력 `tbq3` → head_dim 감지 → 자동으로 `tbq3_0`/`tbq3_1`/`tbq3_2` 등으로 매핑.

---

## 2. 블록 메모리 레이아웃

### TBQ3 (3-bit Lloyd-Max, 256 elements)
```
struct block_tbq3_0 {        // 98 bytes total
    half   d;                // L2 norm (2 bytes)
    uint8  qs[96];           // 256 × 3 bits packed (96 bytes)
};
// Compression: 256 × 16 bits(f16) = 512 bytes → 98 bytes = 5.2x
```

### TBQ4 (4-bit Lloyd-Max, 256 elements)
```
struct block_tbq4_0 {        // 130 bytes total
    half   d;                // L2 norm (2 bytes)
    uint8  qs[128];          // 256 × 4 bits packed (128 bytes)
};
```

### TBQP3 (2-bit MSE + 1-bit QJL, 256 elements)
```
struct block_tbqp3_0 {       // 100 bytes total
    half   d;                // MSE norm (2 bytes)
    half   d_qjl;            // QJL residual norm (2 bytes)
    uint8  qs[64];           // 256 × 2 bits packed (64 bytes)
    uint8  qjl[32];          // 256 × 1 bit signs (32 bytes)
};
```

### MLA 블록 (TBQ3_4, 576 elements = 256+256+64)
```
struct block_tbq3_4 {
    half   d1;               // Sub-block 1 norm
    uint8  qs1[96];          // 256 × 3 bits
    half   d2;               // Sub-block 2 norm
    uint8  qs2[96];          // 256 × 3 bits
    half   rope[64];         // 64 × f16 (RoPE passthrough, NO quantization)
};
```

---

## 3. Lloyd-Max 코드북 (고정 상수)

가우시안 분포에 최적화된 고정 센트로이드:

```glsl
// 3-bit: 8 centroids
const float tbq_c3[8] = float[8](
    -2.1520, -1.3440, -0.7560, -0.2451,
     0.2451,  0.7560,  1.3440,  2.1520
);

// 4-bit: 16 centroids
const float tbq_c4[16] = float[16](
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9423, -0.6568, -0.3880, -0.1284,
     0.1284,  0.3880,  0.6568,  0.9423,
     1.2562,  1.6180,  2.0690,  2.7326
);
```

> WHT 후 좌표는 CLT에 의해 가우시안에 수렴하므로, 고정 코드북이 유효하다.

---

## 4. Walsh-Hadamard Transform (WHT/IWHT)

### 핵심 수학

WHT는 자기역원(self-inverse up to scaling): $H \cdot H = D \cdot I$

Butterfly 재귀 구조 (O(D log D)):
```glsl
// Fast IWHT (in-place, D elements)
void tbq_iwht(float data[], int D) {
    for (int len = 1; len < D; len *= 2) {
        for (int i = 0; i < D; i += 2 * len) {
            for (int j = 0; j < len; j++) {
                float u = data[i + j];
                float v = data[i + j + len];
                data[i + j]       = u + v;  // butterfly add
                data[i + j + len] = u - v;  // butterfly subtract
            }
        }
    }
    // Scale by 1/D
    for (int i = 0; i < D; i++) data[i] /= float(D);
}
```

### WHT의 역할

- **Decorrelation**: 실세계 벡터의 에너지 집중을 분산 → 좌표별 독립 양자화 가능
- **CLT 활용**: D 차원 WHT 후 각 좌표는 가우시안에 근사 → Lloyd-Max 코드북 최적
- **head_dim 제약**: D ≥ 128이어야 CLT 수렴 충분 (D=64는 불충분 → q8_0 폴백)

---

## 5. QJL (Quantized Johnson-Lindenstrauss) 보정

### 목적

Lloyd-Max만으로는 **내적 추정이 편향(biased)** 됨. QJL은 잔차의 1-bit sign을 저장하여 **비편향(unbiased) 내적 추정**을 제공.

### 인코딩 (K 캐시 저장 시)

```
1. x_norm = L2_norm(x)
2. x_hat = x / x_norm
3. y = WHT(x_hat)                      // decorrelation
4. q_lm = nearest_centroid(y, tbq_c[]) // Lloyd-Max 양자화
5. r = y - q_lm                        // residual
6. d_qjl = L2_norm(r)
7. qjl_bits = sign(r)                  // 1-bit per element
8. Store: { d=x_norm, d_qjl, qs=pack(q_lm indices), qjl=pack(qjl_bits) }
```

### 디코딩 (Attention score 계산 시)

K의 기본 복원:
```
1. Unpack q_lm indices from qs[]
2. values = tbq_c[indices] × d
3. IWHT(values)                         // inverse transform
```

QJL 보정 (K·Q dot product에만 적용):
```
Q·K ≈ Q·K_mse + d_qjl × Σ(Q_wht[i] × sign_i)
```

> **V에 QJL을 적용하면 안 되는 이유**: QJL은 Q·K 내적의 기대값을 보정하는 것이지, V 벡터 자체의 복원 정밀도를 높이지 않는다. V dequant는 MSE centroid만 사용.

---

## 6. Attention Sharpening

양자화 노이즈가 attention score에 분산을 추가 → softmax 평탄화 → 보정 필요.

### 동적 α 공식

$$\alpha(N) = 1 + c \cdot \sqrt{\ln N}$$

$$c = \frac{1}{2 \cdot \text{SQNR}_{\text{eff}} \cdot \sqrt{\ln N_0}}$$

- $N$ = 현재 KV 토큰 수 (runtime)
- $N_0$ = 2048 (기준 컨텍스트 크기)
- $\sqrt{\ln N}$ 항: 극치 통계학(EVT) — N개 토큰 중 최대 노이즈 기대값

### 타입별 SQNR 및 α 계수

| 타입 | 구조 | Effective SQNR | α 계수 (c) |
|------|------|---------------|-----------|
| TBQ3 | 3-bit Lloyd-Max (8 levels) | 31.2 | 0.016 |
| TBQP3 | 2-bit MSE + 1-bit QJL | 13.8 | 0.036 |
| TBQ4 | 4-bit Lloyd-Max (16 levels) | 56.2 | 0.009 |
| TBQP4 | 3-bit MSE + 1-bit QJL | 24.5 | 0.020 |

> TBQP3가 TBQ3보다 α가 큰 이유: QJL이 K 복원 MSE는 개선하지만, attention score에 **두 번째 노이즈 소스**(random projection)를 추가하여 softmax 분산 증가.

### Softmax에 적용

```glsl
// Before softmax
float score = dot(Q, K) * alpha_N;  // α-scaled score
// Then standard softmax
```

---

## 7. Attention Rotation (attn_rot)

pre-attention 단계에서 Q, K에 Hadamard 행렬을 곱하여 추가 decorrelation:

| K 타입 | attn_rot_k | 이유 |
|--------|-----------|------|
| TBQ (non-QJL) | ON | double rotation (attn_rot + WHT) → 더 나은 decorrelation |
| TBQP (QJL) | OFF | QJL의 SRHT + WHT가 이미 충분, attn_rot 중복 시 간섭 |
| 항상 | attn_rot_v = OFF | IWHT decode에 역rotation 없음, V에 적용하면 복구 불가 |

Hadamard 행렬은 컨텍스트 초기화 시 1회 사전 계산:
```csharp
// Per dimension (64, 128, 256, 512)
float[,] H_n = GenerateHadamardMatrix(n);
// Upload to GPU as uniform buffer
```

---

## 8. 전체 데이터 흐름

### 인코딩 (KV 캐시 저장)

```
Input: K or V vector [D] (float)
  ↓
(1) L2 normalize → store norm as `d` (half)
  ↓
(2) [K only, if attn_rot_k] Hadamard rotation: K = H × K
  ↓
(3) Forward WHT: y = WHT(normalized_vector)
  ↓
(4) Lloyd-Max quantize: index = argmin |y[i] - centroid[j]|
  ↓
(5) Pack indices into 3/4-bit format → qs[]
  ↓
(6) [TBQP only] Compute residual, store QJL sign bits + d_qjl
  ↓
Output: block { d, qs[], [d_qjl, qjl[]] }
```

### 디코딩 (Attention 계산 시)

```
Input: block { d, qs[], ... }
  ↓
(1) Unpack indices from qs[]
  ↓
(2) Centroid lookup: value = tbq_c[index]
  ↓
(3) Scale by norm: value *= d
  ↓
(4) Inverse WHT: IWHT(values) → spatial domain
  ↓
(5) [K only, if attn_rot_k] Inverse Hadamard: K = H^T × K
  ↓
(6) Compute Q·K dot product
  ↓
(7) [TBQP K only] Add QJL correction: score += d_qjl × Σ(Q_wht[i] × sign_i)
  ↓
(8) Apply attention sharpening: score *= α(N)
  ↓
(9) Softmax → attention weights → weighted V sum → output
```

---

## 9. 구현 시 주의사항

### 정밀도

- **IWHT butterfly 누적은 반드시 float32** — half2 누적은 512-point IWHT에서 오차 증폭 → 비결정적 MoE expert routing
- V IWHT 결과를 shared memory에 쓸 때 **float 스테이징 사용** — half 직접 저장 시 type mismatch 증폭

### head_dim 처리

- head_dim=64: K는 q8_0 자동 폴백 (WHT CLT 수렴 불충분), V만 TBQ 유지
- head_dim=128+: 정상 TBQ/TBQP 사용
- head_dim이 2의 거듭제곱이 아닌 경우: f16/q8_0 폴백

### SWA (Sliding Window Attention) 캐시

- **SWA 레이어의 KV는 항상 f16** — SWA 캐시는 작지만(윈도우 크기 제한) 레이어 수가 많아 전체 품질 지배
- 자동 업그레이드: TBQ 타입 지정해도 SWA 레이어는 f16으로 오버라이드

### V Rotation 금지

- V에 attn_rot 적용 ❌ — IWHT decode 경로에 역rotation이 없으므로 회전된 채로 출력 → 품질 파괴

### PPL vs 실제 품질

- **PPL만으로 양자화 품질을 판단하면 안 된다** — WHT가 attention을 평활화하면 PPL은 개선되지만 실제 생성은 파괴됨
- 반드시 **실제 텍스트 생성 테스트**로 검증 (파울리 테스트: "Wolfgang Pauli" → "볼프강 파울리")

---

## 10. Vulkan 구현 매핑 가이드

| CUDA 개념 | Vulkan/GLSL 대응 |
|-----------|-----------------|
| warp (32 threads) | subgroup (vendor별 32/64) |
| `__syncthreads()` | `barrier()` |
| `__shfl_xor_sync()` | `subgroupShuffleXor()` |
| shared memory `__shared__` | `shared` storage qualifier |
| `threadIdx.x` | `gl_LocalInvocationID.x` |
| `blockIdx.x` | `gl_WorkGroupID.x` |
| `blockDim.x` | `gl_WorkGroupSize.x` |
| `atomicAdd` | `atomicAdd` (GLSL 4.3+) |
| template instances | specialization constants |
| half2 intrinsics | `float16_t` / `f16vec2` (VK_KHR_shader_float16_int8) |

### 권장 Vulkan 셰이더 구조

```
tq_encode.comp      — KV 벡터 → TBQ 블록 (WHT + Lloyd-Max + pack)
tq_decode.comp       — TBQ 블록 → KV 벡터 (unpack + centroid + IWHT)
tq_attention.comp    — Q·K_tbq dot product + QJL correction + sharpening
tq_iwht.comp         — 단독 IWHT (V 출력 후처리용)
```

# 참고 문서

- TurboQuant 논문: https://arxiv.org/abs/2504.19874 (ICLR 2026, Google DeepMind)
- TurboQuant llama.cpp fork: https://github.com/AmesianX/TurboQuant
- llama.cpp 본체: https://github.com/ggml-org/llama.cpp
- Walsh-Hadamard Transform: https://en.wikipedia.org/wiki/Hadamard_transform
- Lloyd-Max Quantization: https://en.wikipedia.org/wiki/Lloyd%27s_algorithm
- Johnson-Lindenstrauss Lemma: https://en.wikipedia.org/wiki/Johnson%E2%80%93Lindenstrauss_lemma
