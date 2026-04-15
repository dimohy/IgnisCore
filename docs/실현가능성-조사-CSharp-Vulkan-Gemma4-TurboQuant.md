# 실현가능성 조사: C# + Vulkan으로 Gemma 4 추론 엔진 구축 + TurboQuant 적용

> 조사일: 2026-04-10  
> 에이전트: 실현가능성-조사관

---

## 조사 질문

1. **C#으로 llama.cpp 같은 LLM 추론 엔진을 직접 구축하면서 Vulkan Compute Shader를 GPU 백엔드로 사용할 수 있는가?**
2. **TurboQuant 알고리즘을 Vulkan Compute Shader 위에 직접 구현하여 Gemma 4 추론에 적용할 수 있는가?**

---

## 조사 결과

### 1. TurboQuant — 알고리즘 본질 확인

논문([arXiv:2504.19874](https://arxiv.org/abs/2504.19874), ICLR 2026 채택)을 정밀 분석한 결과:

- TurboQuant의 핵심 연산은 **순수 수학 연산 3가지**:
  1. **랜덤 직교 회전** (Π · x) — 행렬-벡터 곱
  2. **Lloyd-Max 스칼라 양자화** — 사전 계산된 코드북에서 가장 가까운 centroid 찾기 (좌표별 독립 연산, 완벽히 병렬화 가능)
  3. **QJL (Quantized JL) 변환** — 잔차 벡터에 sign(S · r) 적용 (행렬-벡터 곱 + sign 함수)

- 논문 원문: *"Our data-oblivious algorithms, suitable for online applications"*, *"highly accelerator-friendly—a critical attribute for modern AI workloads"*
- **CUDA/Triton 의존성은 기존 구현체의 선택이지, 알고리즘의 제약이 아님**
- 코드북은 사전 계산 후 저장해두는 것이므로, 런타임에는 룩업만 수행

**결론: TurboQuant은 Vulkan Compute Shader로 완전히 구현 가능한 하드웨어 독립적 알고리즘**

### 2. C# + Vulkan 생태계

- **[Silk.NET](https://github.com/dotnet/Silk.NET)** (5k stars, .NET Foundation 공식 프로젝트): C#에서 Vulkan API 완전 바인딩 제공. Compute Shader 포함. v2.23 안정, v3.0 개발 중
- **Silk.NET.Vulkan** 패키지: Vulkan 1.3+ 전체 API 지원, Compute Pipeline 생성·실행 가능
- 기존 C# + Vulkan LLM 추론 엔진은 **GitHub에 0건** — 선례 없는 개척 프로젝트
- C# 성능: .NET 8/9의 NativeAOT, `Span<T>`, `stackalloc`, SIMD intrinsics로 managed 오버헤드 최소화 가능

### 3. Gemma 4 모델 현황

- 2026년 4월 2일 Google DeepMind 발표, Apache 2.0 라이선스
- 모델 크기:
  - **E2B** — 모바일/IoT용, 추론 시 ~2B 파라미터 활성
  - **E4B** — 모바일/엣지용, 추론 시 ~4B 활성
  - **26B MoE** (A4B) — 총 26B, 추론 시 3.8B만 활성 (Mixture of Experts)
  - **31B Dense** — 순수 Dense 모델
- 아키텍처: Gemini 3 기반, 멀티모달(비전+오디오), 256K 컨텍스트, 140+ 언어
- 생태계 지원: llama.cpp, Ollama, vLLM, LM Studio 등 Day-1 지원

### 4. Vulkan Compute Shader로 LLM 추론 구현 시 필요 연산

| 연산 | Vulkan Compute 구현 가능성 | 난이도 |
|------|:---:|------|
| GEMM (행렬곱) | ✅ | 높음 — cuBLAS 같은 기성 라이브러리 없어 직접 최적화 필요 |
| Softmax | ✅ | 중간 — reduction 연산 구현 필요 |
| LayerNorm / RMSNorm | ✅ | 중간 |
| GeLU / SiLU 활성화 | ✅ | 낮음 — 원소별 연산 |
| RoPE (위치 인코딩) | ✅ | 낮음 |
| Attention (QKV) | ✅ | 높음 — Flash Attention 수준은 매우 어려움 |
| TurboQuant (회전+양자화+QJL) | ✅ | 중간 — 연산 자체는 단순, 메모리 레이아웃 최적화 필요 |
| 토크나이저 | CPU | CPU에서 처리 (SentencePiece/BPE) |

### 5. 핵심 도전 과제

- **GEMM 최적화**: Vulkan에는 cuBLAS 같은 최적화된 행렬곱 라이브러리가 없음. llama.cpp Vulkan 백엔드의 GLSL 셰이더 코드를 참고 가능하나, 직접 타일링·공유 메모리 최적화 구현 필요
- **GGUF/모델 로딩**: Gemma 4 가중치를 C#에서 파싱·로딩하는 코드 필요 (SafeTensors 또는 GGUF 포맷)
- **메모리 관리**: Vulkan 버퍼 할당/해제를 C# GC와 분리해서 수동 관리 필요 (Silk.NET에서 지원)
- **디버깅**: Vulkan Compute Shader 디버깅은 CUDA에 비해 도구가 빈약 (RenderDoc으로 일부 가능)

### 6. 바이브코딩 관점

- TurboQuant 알고리즘은 논문에 **수도코드(Algorithm 1, 2)**가 명확히 제시되어 있어 AI 어시스턴트가 GLSL/C# 코드로 변환하기 적합
- llama.cpp의 Vulkan GLSL 셰이더 소스가 참고 자료로 매우 유용
- Transformer 구조도 잘 문서화된 아키텍처이므로 바이브코딩으로 구현 가능

---

## 평가 지표

| 지표 | 점수 | 근거 |
|------|------|------|
| 기술 성숙도 | 75% | Silk.NET Vulkan 바인딩 안정, Gemma 4 모델 공개, TurboQuant 논문 발표(ICLR 2026 채택). 단, C# + Vulkan LLM 조합의 선례 부재 |
| 통합 호환성 | 70% | Silk.NET → Vulkan Compute → GLSL 셰이더 경로 확립됨. TurboQuant 알고리즘은 Vulkan 연산으로 완전 매핑 가능. Gemma 4 모델 포맷도 C#에서 파싱 가능 |
| 구현 난이도 | 30% | 전체 LLM 추론 엔진 + Vulkan 커널 최적화 + TurboQuant 구현을 from-scratch로 만드는 것은 대규모 프로젝트. GEMM 최적화, Flash Attention, 메모리 관리 등 고성능 구현 필요 |
| 리소스 충족도 | 65% | RTX 4070 등 일반 GPU에서 Vulkan Compute 지원. Gemma 4 E2B/E4B는 VRAM 내 적재 가능. TurboQuant KV 캐시 압축으로 컨텍스트 확장 가능 |
| 생태계 지원 | 40% | Vulkan Compute GEMM 참고 자료: llama.cpp GLSL 셰이더 있음. C# LLM 엔진 생태계 자체가 거의 부재, 커뮤니티 도움 기대 어려움 |
| **실현 가능성** | **55%** | **조건부 가능** — 알고리즘적으로는 모두 구현 가능하나, 단일 개발자의 바이브코딩으로 프로덕션급 성능에 도달하기까지 상당한 시간·노력 필요. 기능 동작까지는 충분히 가능 |

---

## 결론

**조건부 가능**

- **알고리즘 측면**: 완전 가능. TurboQuant은 하드웨어 독립적인 수학 알고리즘이며, LLM Transformer 추론도 잘 정의된 연산의 조합
- **구현 측면**: 기능적으로 동작하는 엔진은 바이브코딩으로 충분히 만들 수 있음. 다만 llama.cpp 수준의 최적화된 성능에 도달하려면 GEMM 커널 튜닝 등 깊은 GPU 프로그래밍 지식 필요
- **핵심 변수**: GEMM(행렬곱) 성능 — 전체 추론 속도의 80%+를 결정

---

## 제약 사항 및 블로커

- **하드 블로커 없음** — 모든 구성 요소가 기술적으로 구현 가능
- **소프트 블로커**:
  - Vulkan GEMM 최적화 라이브러리 부재 → 직접 구현 또는 llama.cpp GLSL 참고 필요
  - C# Vulkan LLM 선례 부재 → 문제 발생 시 참고할 커뮤니티/자료 적음
  - Gemma 4 26B/31B 모델은 12GB GPU 단일 카드에 미적재 → E2B/E4B부터 시작 권장
  - Vulkan Compute Shader 디버깅 도구 빈약 (CUDA의 NSight vs Vulkan의 RenderDoc)

---

## 참고 자료 (구현 시 핵심 소스)

| 자료 | 용도 |
|------|------|
| [Silk.NET Vulkan](https://github.com/dotnet/Silk.NET) | C# Vulkan 바인딩 |
| [llama.cpp ggml-vulkan GLSL](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan) | Vulkan GEMM/Attention 셰이더 참고 |
| [TurboQuant 논문 Algorithm 1, 2](https://arxiv.org/html/2504.19874v1) | TurboQuant 수도코드 |
| [Gemma 4 모델](https://huggingface.co/google/gemma-4-e4b) | 모델 가중치 및 구조 |
| [llama.cpp Feature Matrix](https://github.com/ggml-org/llama.cpp/wiki/Feature-matrix) | Vulkan 백엔드 지원 현황 참고 |
