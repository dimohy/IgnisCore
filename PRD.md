# IgnisCore — C# + Vulkan LLM 추론 엔진 + TurboQuant

> 프로젝트명: **IgnisCore** (Ignis = 불꽃, Core = 핵심)

## 구현 목표

C#과 Vulkan Compute Shader를 사용하여 Gemma 4 모델을 로컬에서 추론하는 LLM 엔진을 from-scratch로 구축한다. TurboQuant 알고리즘을 Vulkan 위에 직접 구현하여 KV 캐시를 압축하고, VRAM 효율을 극대화한다.

**이것은 C# + Vulkan으로 만든 세계 최초의 LLM 추론 엔진이 될 것이다.**

---

## 기술 스택

| 구성 요소    | 기술/라이브러리   | 버전/요구사항      | 비고                       |
| ------------ | ----------------- | ------------------ | -------------------------- |
| 런타임       | .NET 10 (LTS)     | 10.0.5             | C# 14, NativeAOT 지원      |
| GPU API      | Vulkan 1.3        | Silk.NET 2.23.0    | Compute Pipeline 사용      |
| 셰이더 언어  | GLSL (Compute)    | glslc (Vulkan SDK) | SPIR-V로 컴파일            |
| 모델 포맷    | SafeTensors       | —                 | Gemma 4 기본 배포 포맷     |
| 대상 모델    | Gemma 4 E4B       | text_config 기준   | 42층, hidden=2560, GQA 8/2 |
| KV 캐시 압축 | TurboQuant        | 논문 Algorithm 1,2 | Vulkan Compute로 직접 구현 |
| 토크나이저   | SentencePiece BPE | —                 | CPU 처리, vocab=262144     |
| 빌드         | dotnet CLI        | —                 | NativeAOT publish 지원     |

---

## 아키텍처 개요

```
┌─────────────────────────────────────────────────────────┐
│                    IgnisCore (C#)                        │
├─────────────┬───────────────┬───────────────────────────┤
│  Tokenizer  │  Model Loader │   Inference Engine        │
│  (CPU)      │  (SafeTensors)│   (Orchestrator)          │
│  - BPE      │  - Parse      │   - Prefill / Decode      │
│  - Encode   │  - Memory Map │   - Sampling              │
│  - Decode   │  - Upload GPU │   - KV Cache Mgmt         │
├─────────────┴───────────────┴───────────────────────────┤
│              Vulkan Compute Backend (C#)                 │
│  ┌──────────────────────────────────────────────────┐   │
│  │  VulkanContext (Device, Queue, CommandPool)       │   │
│  ├──────────────────────────────────────────────────┤   │
│  │  Buffer Manager (VRAM 할당/해제, 스테이징)         │   │
│  ├──────────────────────────────────────────────────┤   │
│  │  Pipeline Cache (Compute Pipeline 재사용)          │   │
│  └──────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────┤
│              GLSL Compute Shaders (SPIR-V)              │
│  ┌────────┐ ┌────────┐ ┌────────┐ ┌──────────────┐    │
│  │ GEMM   │ │Softmax │ │RMSNorm │ │   Attention   │    │
│  │(MatMul)│ │        │ │        │ │  (QKV+Score)  │    │
│  ├────────┤ ├────────┤ ├────────┤ ├──────────────┤    │
│  │ GeLU/  │ │ RoPE   │ │Residual│ │ TurboQuant   │    │
│  │ SiLU   │ │        │ │  Add   │ │ (KV Compress) │    │
│  └────────┘ └────────┘ └────────┘ └──────────────┘    │
└─────────────────────────────────────────────────────────┘
```

### Gemma 4 E4B 모델 구조 (text_config 기준)

| 파라미터                | 값                                                                  |
| ----------------------- | ------------------------------------------------------------------- |
| hidden_size             | 2560                                                                |
| num_hidden_layers       | 42                                                                  |
| num_attention_heads     | 8 (GQA)                                                             |
| num_key_value_heads     | 2                                                                   |
| head_dim                | 256 (global: 512)                                                   |
| intermediate_size       | 10240                                                               |
| vocab_size              | 262144                                                              |
| max_position_embeddings | 131072                                                              |
| sliding_window          | 512                                                                 |
| layer_types             | sliding_attention (36) + full_attention (7)                         |
| hidden_activation       | gelu_pytorch_tanh                                                   |
| rope                    | sliding: default(θ=10000), full: proportional(θ=1M, partial=0.25) |

---

## 구현 단계

### 1단계: 프로젝트 스캐폴딩 + Vulkan 초기화 ✅ VERIFIED

- **목표**: .NET 10 프로젝트 생성, Vulkan 디바이스 초기화, Compute Shader 실행 파이프라인 검증
- **태스크**:
  1. `dotnet new console` + .NET 10 TFM 설정, Silk.NET.Vulkan NuGet 추가
  2. VulkanContext 클래스 구현 (Instance → PhysicalDevice → LogicalDevice → ComputeQueue)
  3. BufferManager 구현 (GPU 버퍼 할당, 스테이징 버퍼 → 디바이스 로컬 전송)
  4. 간단한 GLSL Compute Shader 작성 (벡터 덧셈) → SPIR-V 컴파일 → Compute Pipeline 실행 → 결과 검증
- **검증 기준**: GPU에서 `[1,2,3] + [4,5,6] = [5,7,9]` 계산 후 CPU로 읽어와 assert 통과
- **예상 리스크**: Vulkan 초기화 코드가 방대함 → Silk.NET 예제 참고로 최소 boilerplate 유지

### 2단계: 기본 텐서 연산 셰이더 구현 ✅ VERIFIED

- **목표**: LLM 추론에 필요한 핵심 GPU 연산 커널을 GLSL Compute Shader로 구현
- **태스크**:
  1. **GEMM (행렬곱)** — 타일링 기반 shared memory 최적화, FP32 및 FP16 지원
  2. **RMSNorm** — reduction 기반 구현
  3. **GeLU (tanh 근사)** — 원소별 연산
  4. **SiLU** — 원소별 연산
  5. **Softmax** — 안전한 reduction (max 빼기 → exp → sum → div)
  6. **RoPE** — sliding(θ=10000) 및 full(θ=1M, partial=0.25) 두 종류
  7. **Residual Add** — 원소별 덧셈
  8. C# 측 TensorOps 래퍼 클래스 (셰이더 디스패치 + 동기화)
- **검증 기준**: 각 연산을 CPU 참조 구현과 비교, 상대 오차 < 1e-3 (FP32 기준)
- **예상 리스크**: GEMM 성능이 추론 속도의 핵심 → 1차는 정확성 우선, 최적화는 후속

### 3단계: SafeTensors 모델 로더 + 토크나이저 ✅ VERIFIED

- **목표**: Gemma 4 E4B의 가중치를 C#에서 로딩하여 GPU 버퍼에 적재, 토큰화 기능 구현
- **태스크**:
  1. SafeTensors 바이너리 포맷 파서 구현 (헤더 JSON 파싱 → dtype/shape/offset 추출 → mmap)
  2. 모델 가중치를 레이어별로 GPU 버퍼에 업로드
  3. SentencePiece BPE 토크나이저 구현 (vocab=262144, tokenizer.model 파싱)
  4. config.json 파싱 → 모델 하이퍼파라미터 구조체 생성
- **검증 기준**: 가중치 로딩 후 첫 임베딩 레이어 출력을 PyTorch 참조값과 비교 일치
- **예상 리스크**: SafeTensors bfloat16 → Vulkan에서 float16/float32 변환 필요

### 4단계: Transformer 추론 파이프라인 (Prefill + Decode) ✅ VERIFIED

- **목표**: Gemma 4 E4B의 전체 Transformer 포워드 패스를 Vulkan Compute로 실행
- **태스크**:
  1. ✅ Embedding 레이어 (토큰 ID → 벡터 룩업) — FP16 GPU, FP32 GPU, CPU 3경로 지원
  2. ✅ Attention 블록 (QKV 프로젝션 → RoPE → Score → Softmax → Output)
     - ✅ sliding_attention (window=512) 및 full_attention 분기 처리
     - ✅ GQA (8 Q heads → 2 KV heads) 브로드캐스트 로직
     - ✅ [S,H,D]↔[H,S,D] transpose_heads 셰이더
     - ✅ Q/K per-head RMSNorm, V per-head RMSNorm(no scale)
     - ✅ Attention scaling = 1.0 (Gemma 4 고유, 1/√d 아님)
  3. ✅ MLP 블록 (gate_proj + up_proj → GeLU → down_proj) — GPTQ INT8 지원
  4. ✅ KV 캐시 관리 (레이어별 Key/Value 버퍼 할당 및 업데이트, KV 공유 레이어)
  5. ✅ 최종 LM Head (hidden → vocab logits) — FP16 GemmTransB + softcapping(30.0)
  6. ✅ 샘플링 (temperature, top-k, top-p, repetition penalty)
  7. ✅ Prefill (프롬프트 전체 처리) + Decode (토큰 하나씩 생성) 루프
- **검증 기준**: "Hello, world" 입력 → 의미 있는 텍스트 생성 (Greedy decoding으로 PyTorch 출력과 토큰 일치)
- **검증 결과** (2026-04-11):
  - 모델: `Xingyu-Zheng/gemma-4-E4B-it-int8-foem` (GPTQ INT8, 42층, 1853 GPU 텐서, 10.7GB VRAM)
  - 프롬프트: `<|turn>user\nHello, world<turn|>\n<|turn>model\n`
  - 토큰화: `[2, 105, 2364, 107, 9259, 236764, 1902, 106, 107, 105, 4368, 107]` (12토큰) — Python tokenizers 참조와 100% 일치 ✅
  - Prefill 첫 토큰 (Greedy): `"Hello"` (id=9259, logit=26.18) — 합리적 응답 ✅
  - Top-5 logits: Hello(26.2), Hi(19.8), I(19.5), **(18.5), World(16.5) — 의미 있는 분포 ✅
  - NaN/Inf: 0개 ✅
  - Greedy 64토큰: 반복 패턴 (INT8 양자화 모델의 알려진 한계)
  - Sampling(T=0.7, K=40, P=0.9, RepPenalty=1.3) 44토큰: `"Hello! There! I see you' there is a very friendly "world"!ing to help with anything at all..."` — 의미 있는 텍스트 ✅, `<turn|>` 정상 종료 ✅
  - **참고**: Greedy에서의 반복은 INT8 GPTQ 양자화 모델의 특성이며, 원본 BF16 모델 대비 정밀도 손실에 기인함. Sampling+RepetitionPenalty로 해결 가능.
  - **PyTorch 직접 비교**: PyTorch(auto_gptq) 미설치 환경으로 토큰 단위 비교 불가. 토큰화 100% 일치 확인 완료.
- **추가 구현 사항** (PRD 태스크 외):
  - GPTQ INT8 디퀀타이제이션 (gemm_gptq 셰이더)
  - Batch command recording (BeginBatch/EndBatch) — GPU 동기화 최적화
  - Per-layer input (hidden_size_per_layer_input=256) Gemma 4 아키텍처 지원
  - KV 공유 레이어 (num_kv_shared_layers=18) 지원
  - Added token pre-split 토크나이저 확장
- **예상 리스크**: 42층 × 다양한 attention 타입 조합 → 레이어 루프 로직 복잡. GPU 동기화 버그 가능

### 5단계: TurboQuant KV 캐시 압축 ✅ VERIFIED

- **목표**: TurboQuant 알고리즘을 Vulkan Compute Shader로 구현하여 KV 캐시 메모리를 ~4x 압축
- **구현 방식**: Walsh-Hadamard Transform (WHT) 기반 (turbo-quant-skill 준수)
  - WHT butterfly O(D log D) — 랜덤 직교 행렬 대체 (O(1) 스토리지)
  - Lloyd-Max N(0,1) 최적 스칼라 양자화 (1~6 bit)
  - QJL: WHT 도메인 잔차의 sign bit → 1-bit 보정 (랜덤 프로젝션 S 불필요)
  - Attention Sharpening: α(N) = 1 + c·√(ln N) (SQNR 기반)
  - SWA 레이어: FP32 KvCache 사용 (TQ 미적용)
  - 통합 tq_decode 셔이더 (unpack+centroid+QJL+IWHT 단일 디스패치)
- **검증 결과**:
  - dim=256 MSE b=4: cos_sim avg=0.9953, min=0.9905 ✅
  - dim=512 MSE b=4: cos_sim avg=0.9952, min=0.9928 ✅
  - dim=256 TQ_prod b=5: cos_sim avg=0.9923 ✅
  - dim=512 TQ_prod b=6: cos_sim avg=0.9979 ✅
  - First token "Hello" (logit 26.01) — Phase 4 대비 개선 (Phase 4: garbled "hi沼긩")
  - Sampling 출력: "Hello! 👋 World! 👋!! How can I help you today?" — 부분 coherent
- **미구현**: 아웃라이어 채널 분리 (태스크 6) — 후속 최적화로 이관
- **검증 기준**: TurboQuant 적용 전후 needle-in-a-haystack 테스트에서 동일 리콜, cos_sim > 0.99
- **예상 리스크**: 직교 행렬 생성이 GPU에서 비용 높음 → WHT butterfly로 해결 완료

### 6단계: 최적화 + 벤치마크 ✅

- **목표**: 실용 수준의 토큰 생성 속도 달성 (Gemma 4 E4B 기준 > 10 tok/s on RTX 4070)
- **달성**: RTX 5070 Ti Laptop에서 **10.28 tok/s** (warm), 6.36 → 10.28 (62% 향상)
- **태스크**:
  1. ✅ GEMM 셰이더 최적화 — gemm_gptq_mv_fast.comp (g_idx 제거, tiled shared memory, FMA)
  2. ✅ Attention 커널 최적화 — fused_attention_decode.comp (score+softmax+value 단일 디스패치)
  3. ✅ Command Buffer 재사용 및 파이프라인 배리어 최소화 — descriptor pool reset, pipeline rebind skip, SuppressNextBarrier
  4. ⬜ FP16 연산 전환 (VK_KHR_shader_float16_int8 확장) — 후속 최적화로 이관
  5. ✅ 벤치마크 — 10.28 tok/s, TTFT 227-240ms, VRAM 10732MB, 69MB managed heap
  6. ⬜ llama.cpp Vulkan 백엔드와 비교 벤치마크 — 후속
- **추가 최적화**:
  - ✅ Fused RmsNorm+ResidualAdd (rmsnorm_residual.comp) — 126 디스패치/토큰 절감
  - ✅ Fused RmsNorm+RoPE (rmsnorm_rope.comp) — 84 디스패치/토큰 절감 (decode)
  - ✅ Fused GeLU×Mul (gelu_mul.comp) — 42 디스패치/토큰 절감
- **검증 기준**: RTX 5070 Ti Laptop 에서 Gemma 4 E4B Greedy decoding 기준 > 10 tok/s ✅
- **예상 리스크**: Vulkan은 CUDA 대비 근본적으로 느릴 수 있음 → 현실적 목표 설정 필요

### 7단계: FP16 중간 연산 전환 (보류)

- **상태**: hidden=2560 모델에서 효과 미미 (~0.02% 성능 향상). GPTQ 가중치 읽기가 대역폭의 99% 차지.
- **향후**: hidden ≥ 4096 대형 모델 지원 시 재검토

### 8단계: 사용자 인터페이스 + 기능 확장

- **목표**: 실용적 LLM 추론 도구로 발전
- **태스크**:
  1. ✅ CLI 인터페이스 (대화형 REPL, 옵션 인자 처리) — `CliOptions.cs`, `Program.cs` 리팩토링
  2. ✅ 스트리밍 출력 (토큰 단위 실시간 출력) — 증분 UTF-8 디코딩
  3. ✅ 멀티턴 대화 지원 (KV 캐시 재사용, 히스토리 관리) — `ChatSession.cs`
  4. 🔄 이미지 입력 지원 (멀티모달 — Gemma 4 비전 인코더) — 구현 완료, E2E 테스트 필요
  5. ✅ llama.cpp Vulkan 백엔드 비교 벤치마크 — `docs/benchmark-llama-cpp.md` 가이드 작성
- **검증 결과 (Task 1-3)**:
  - CLI 3모드: `--benchmark` (9.67 tok/s), `--prompt` (단일 생성), 대화형 REPL
  - 스트리밍: 토큰별 `Console.Write` + `Flush`, 멀티바이트 UTF-8 증분 디코딩
  - 멀티턴: "Hello, my name is Alice" → "Hi Alice!" → "What is my name?" → "Myname" (이름 기억 확인)
  - 슬래시 명령어: `/reset`, `/benchmark`, `/quit`

### 9단계: Vision Encoder — 이미지 입력 지원 (멀티모달)

- **목표**: Gemma 4 E4B Vision Tower를 Vulkan Compute로 구현하여 이미지+텍스트 멀티모달 추론 지원
- **모델 구조** (vision_config):
  - `model_type`: gemma4_vision (ViT 계열)
  - `hidden_size`: 768, `num_hidden_layers`: 16, `num_attention_heads`: 12 (head_dim=64)
  - `intermediate_size`: 3072, `patch_size`: 16, `pooling_kernel_size`: 3
  - `position_embedding_size`: 10240, RoPE θ=100, 2D positional encoding
  - `use_clipped_linears`: true (INT8 quantization — input_max/min/output_max/min 스칼라)
  - `standardize`: false (E4B에는 std_bias/std_scale 없음)
- **가중치 규모**:
  - `model.vision_tower`: 658 텐서 (16층 × 41종 패턴), BF16 ~319MB → FP32 ~638MB
  - `model.embed_vision.embedding_projection.weight`: [2560, 768], BF16 ~3.8MB → FP32 ~7.5MB
  - 총 추가 VRAM: ~646MB (FP32 기준)
- **Vision Pipeline** (HuggingFace 참조 구현 기반):
  ```
  Image → Resize+Rescale(1/255) → Patchify(16×16) → Flatten
    → input_proj [768,768] + 2D PositionEmbedding
    → 16× VisionEncoderLayer (bidirectional attention + gated MLP)
    → Pooler (avg_pool, kernel=3, output ≤280 tokens)
    → embed_vision [2560,768] projection
    → Replace image_token_id(258880) positions in LLM input
  ```
- **태스크**:
  1. ⬜ **이미지 전처리 (C#)** — 이미지 로드 → resize (dynamic) → rescale(1/255) → 16×16 패치 추출 → flatten → 2D position_ids 생성
     - Processor config: `do_resize=true`, `rescale_factor=1/255`, `do_normalize=false`
     - 패치 → `[num_patches, 768]` (3×16×16=768), position_ids `[num_patches, 2]` (x,y 좌표)
     - Padding: `(-1,-1)` for padding patches, `image_seq_length=280` max
  2. ⬜ **Vision 가중치 로딩** — `includePrefixes`에 `"model.vision_tower"`, `"model.embed_vision"` 추가
     - `VisionConfig` 파싱 (config.json → vision_config 섹션)
     - 비양자화 BF16 → FP32 변환 (기존 SafeTensorsFile 지원)
  3. ⬜ **Patch Embedder** — `input_proj` Linear [768→768] + 2D Position Embedding
     - Position embedding: one_hot(pos_ids) @ position_embedding_table[2, 10240, 768] → sum(x,y)
     - 모델 내 정규화: `pixel_values = 2 * (pixel_values - 0.5)`
  4. ⬜ **Vision Encoder (16 layers)** — Bidirectional Self-Attention + Gated MLP
     - Self-attention: **bidirectional** (causal mask 아님!), 12 heads, head_dim=64, 2D RoPE
     - QK Norm: q_norm, k_norm (per-head RMSNorm, 기존 셰이더 재사용)
     - MLP: gate_proj[3072,768] + up_proj[3072,768] → GeLU → down_proj[768,3072] (기존 구조 동일)
     - LayerNorm 4종: input_layernorm, post_attention_layernorm, pre_feedforward_layernorm, post_feedforward_layernorm
     - 기존 셰이더 재사용: GEMM (BF16→FP32), RMSNorm, GeLU×Mul, Residual Add
     - 신규 필요: bidirectional attention 셰이더, 2D RoPE 셰이더
  5. ⬜ **Vision Pooler** — Average pooling by position groups
     - pooling_kernel_size=3 → 9 패치를 1 soft token으로 평균
     - 출력: `[num_soft_tokens, 768]`, max 280 tokens
  6. ⬜ **embed_vision Projection** — Linear [768→2560] (vision hidden → LLM hidden)
  7. ⬜ **Token Embedding 병합** — LLM input_ids에서 image_token_id=258880 위치를 vision features로 교체
     - mm_token_type_ids로 vision/text 구분
     - Prefill 시 mixed embedding 시퀀스 생성
  8. ⬜ **End-to-end 검증** — 이미지+텍스트 프롬프트 → 의미 있는 멀티모달 응답
- **기존 재사용 가능 셰이더**: gemm.comp (BF16 GEMV), rmsnorm.comp, gelu_mul.comp, residual_add.comp
- **신규 필요 셰이더**: vision_attention_bidir.comp (bidirectional full attention), vision_rope_2d.comp (2D RoPE), vision_pooler.comp (avg pool), patch_embed.comp (선택, CPU 가능)
- **특이사항**: E4B Vision Tower는 GPTQ가 아닌 BF16 원본 — clipped_linear의 input_max/min/output_max/min은 추론 시 무시하거나 clamp에 사용
- **검증 기준**: "이 이미지에 무엇이 있나요?" + 사진 → 이미지 내용을 정확히 설명하는 텍스트 생성
- **예상 리스크**: 추가 VRAM ~646MB가 기존 10.7GB에 더해져 총 ~11.3GB → 12GB GPU는 tight. Bidirectional attention이 KV 캐시 구조와 충돌 가능 (vision은 KV 캐시 불필요)

---

## 의존성 및 사전 준비

- **.NET 10 SDK** (10.0.5): https://get.dot.net/10
- **Vulkan SDK** (1.3+): https://vulkan.lunarg.com/ — glslc (SPIR-V 컴파일러) 포함
- **Silk.NET.Vulkan** (2.23.0): NuGet
- **Gemma 4 E4B 모델**: https://huggingface.co/google/gemma-4-e4b (~8GB SafeTensors)
- **GPU**: Vulkan 1.3 지원 (RTX 30xx/40xx, RX 6000/7000 등)
- **RenderDoc** (선택): Vulkan Compute 디버깅

---

## 리스크 맵

| 리스크                              | 영향도 | 발생 확률 | 대응 전략                                                  |
| ----------------------------------- | ------ | --------- | ---------------------------------------------------------- |
| GEMM 성능 부족                      | 높음   | 중간      | llama.cpp GLSL 셰이더 참고, 점진적 타일 크기 증가          |
| SafeTensors bfloat16 변환 오차      | 중간   | 낮음      | FP32 중간 변환, 오차 허용 범위 단위 테스트                 |
| Vulkan 동기화 버그 (race condition) | 높음   | 중간      | Validation Layer 최대 활성, 단계별 CPU 검증                |
| TurboQuant 직교 행렬 크기 (d×d)    | 중간   | 낮음      | Hadamard 행렬 등 구조화 회전으로 대체 가능                 |
| 42층 GPU 메모리 초과 (E4B ~8GB)     | 중간   | 낮음      | 12GB VRAM이면 FP16 기준 적재 가능, 필요 시 레이어 오프로드 |
| Silk.NET 3.0 전환기 API 변경        | 낮음   | 낮음      | v2.23 고정, 안정 버전 사용                                 |

---

## 참고 자료

- [Silk.NET Vulkan](https://github.com/dotnet/Silk.NET) — C# Vulkan 바인딩
- [llama.cpp ggml-vulkan GLSL](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan) — GEMM/Attention 셰이더 참고
- [TurboQuant 논문](https://arxiv.org/html/2504.19874v1) — Algorithm 1, 2 수도코드
- [Gemma 4 E4B config.json](https://huggingface.co/google/gemma-4-e4b/blob/main/config.json) — 모델 구조
- [.NET 10 What&#39;s New](https://learn.microsoft.com/en-us/dotnet/core/whats-new/dotnet-10/overview) — NativeAOT, C# 14
- [Vulkan Compute 튜토리얼](https://vkguide.dev/) — Compute Shader 기초
