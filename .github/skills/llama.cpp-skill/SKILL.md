---
name: "llama.cpp 레퍼런스"
description: "llama.cpp 구현체를 참고하여 GGML 텐서 연산, 양자화 시스템, KV 캐시, 백엔드 추상화 등의 구현 지침을 제공한다."
version: "1.0"
owner: "team"
---

# 목적

- llama.cpp의 아키텍처·구현 패턴을 **참조 구현(reference implementation)** 으로 활용한다.
- IgnisCore(C# + Vulkan) 개발 시 llama.cpp의 검증된 구현을 근거로 삼아, 동일 기능을 Vulkan Compute Shader + C#으로 구현한다.
- 소스코드 위치: `.github/skills/llama.cpp-skill/src/`

# 적용 시점

- LLM 추론 파이프라인(Embedding → Attention → MLP → Sampling) 구현 시
- GGML 양자화 타입(Q4_0, Q8_0, IQ 등)을 C#/Vulkan으로 포팅할 때
- KV 캐시 관리(슬롯 할당, 시퀀스 추적, SWA) 구현 시
- 새로운 모델 아키텍처(Gemma, LLaMA, Qwen 등) 지원을 추가할 때
- 텐서 연산 커널(GEMM, RMSNorm, RoPE, Softmax 등) 정확성 검증 시

# 소스 참조 규칙

1. **구현 전 반드시 llama.cpp 소스를 먼저 읽는다** — 추측이나 일반 지식 대신 실제 코드를 근거로 삼는다.
2. **알고리즘의 정확한 수식/상수를 코드에서 추출한다** — RoPE theta, GeLU 계수, softmax 수치 안정화 등.
3. **메모리 레이아웃(row-major/col-major, stride, padding)을 확인한다** — llama.cpp와 동일한 데이터 배치 유지.
4. **llama.cpp 코드를 복사하지 않는다** — 알고리즘과 구조만 참고하여 C#/Vulkan으로 재구현한다.

# 아키텍처 레이어 맵

```
┌─────────────────────────────────────────────────────┐
│  High-Level API (include/llama.h)                   │
│  llama_model, llama_context, llama_batch             │
└───────────────────────┬─────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────┐
│  Llama Core (src/)                                  │
│  llama-model, llama-context, llama-kv-cache          │
│  llama-graph, llama-arch, llama-vocab                │
└───────────────────────┬─────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────┐
│  GGML Tensor Library (ggml/)                        │
│  ggml.h — 텐서 정의, 그래프 빌드, 연산              │
│  ggml-quants.h — 양자화/역양자화 커널               │
│  ggml-backend.h — 백엔드 추상화                     │
└───────────────────────┬─────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────┐
│  Backend (ggml/src/)                                │
│  ggml-cpu/ | ggml-cuda/ | ggml-vulkan/ | ggml-metal/│
└─────────────────────────────────────────────────────┘
```

# 핵심 소스 파일 맵

| 구현 목적 | llama.cpp 참조 파일 | IgnisCore 대응 |
|-----------|-------------------|---------------|
| 텐서 타입/연산 정의 | `ggml/include/ggml.h` | `Gpu/TensorOps.cs` |
| 양자화 블록 구조 | `ggml/src/ggml-quants.h` | TurboQuant 셰이더 |
| 양자화/역양자화 함수 | `ggml/src/ggml-quants.c` | GLSL Compute Shader |
| 모델 로딩 | `src/llama-model.cpp` | `Model/ModelWeights.cs` |
| KV 캐시 관리 | `src/llama-kv-cache.cpp` | `Engine/KvCache.cs` |
| 컨텍스트 초기화 | `src/llama-context.cpp` | `Engine/InferenceSession.cs` |
| 그래프 빌드(포워드 패스) | `src/llama-graph.cpp` | `Engine/TransformerEngine.cs` |
| 아키텍처 정의(Gemma 등) | `src/llama-arch.cpp` | `Model/ModelConfig.cs` |
| 토크나이저 | `src/llama-vocab.cpp` | `Model/Tokenizer.cs` |
| 샘플링 | `src/llama-sampler.cpp` | `Engine/Sampler.cs` |
| CUDA 커널 참고 | `ggml/src/ggml-cuda/` | GLSL Compute Shader |

# 양자화 타입 체계

llama.cpp의 `ggml_type` enum (42개 타입):

| 카테고리 | 타입 | 비트 | 비고 |
|---------|------|------|------|
| 부동소수점 | F32, F16, BF16, F64 | 32/16/16/64 | 기본 정밀도 |
| 정수 | I8, I16, I32, I64 | 8/16/32/64 | 임베딩/인덱스 용도 |
| Q-시리즈 | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 | 4~8 | 블록 양자화(기본) |
| K-시리즈 | Q2_K ~ Q8_K | 2~8 | K-quant(혼합 정밀도) |
| IQ-시리즈 | IQ1_S ~ IQ4_XS | 1.5~4 | 개선된 양자화 |
| TQ-시리즈 | TQ1_0, TQ2_0 | 1~2 | Ternary 양자화 |
| 특수 | MXFP4, NVFP4, Q1_0 | 1~4 | 하드웨어 특화 |

# KV 캐시 구조

```
KV Cache (per layer):
  K tensor: [n_embd_k, n_ctx]  — Key 벡터 저장
  V tensor: [n_embd_v, n_ctx]  — Value 벡터 저장

Features:
  - Slot 기반 위치 할당 (seq_id → slot mapping)
  - seq_cp / seq_rm / seq_add — 시퀀스 조작
  - SWA (Sliding Window Attention) 지원
  - GPU offload (offload_kqv)
  - 양자화 캐시 지원 (q8_0, q4_0, TBQ 등)
```

# 소스 탐색 가이드

llama.cpp 소스를 참조할 때의 탐색 순서:

1. **연산/알고리즘 확인** → `ggml/include/ggml.h`에서 `ggml_op` enum과 함수 시그니처 확인
2. **CPU 참조 구현** → `ggml/src/ggml.c` 또는 `ggml/src/ggml-cpu/`에서 순수 C 구현 확인
3. **GPU 커널** → `ggml/src/ggml-cuda/` 또는 `ggml/src/ggml-vulkan/`에서 병렬화 패턴 확인
4. **양자화 세부** → `ggml/src/ggml-quants.h`(블록 구조), `ggml-quants.c`(인코딩/디코딩)
5. **모델 레이어 연결** → `src/llama-graph.cpp`에서 Transformer 포워드 패스의 연산 순서 확인
6. **KV 캐시 로직** → `src/llama-kv-cache.cpp`에서 캐시 슬롯 관리, 양자화 캐시 경로 확인

# 참고 문서

- llama.cpp GitHub: https://github.com/ggml-org/llama.cpp
- GGUF 포맷 스펙: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- GGML 양자화 해설: https://github.com/ggml-org/llama.cpp/wiki/Quantization
