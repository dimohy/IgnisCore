# llama.cpp vs IgnisCore 벤치마크 비교 가이드

## 개요

IgnisCore(C# + Vulkan, 직접 GPTQ INT8 추론)와 llama.cpp(Vulkan 백엔드, GGUF Q8_0)의 성능을 비교한다.

| 항목 | IgnisCore | llama.cpp |
|------|-----------|-----------|
| 언어 | C# 14 / .NET 10 | C++ |
| GPU API | Vulkan Compute (Silk.NET) | Vulkan Compute (ggml-vulkan) |
| 모델 포맷 | GPTQ INT8 SafeTensors 직접 | GGUF (GPTQ → dequant → Q8_0) |
| 양자화 | GPTQ 8-bit (group_size=128, sym=True) | GGML Q8_0 (block quantization) |
| TurboQuant KV 압축 | MSE 4-bit (7 full_attention layers) | 없음 |

## llama.cpp Gemma 4 지원 현황

- **아키텍처**: `LLM_ARCH_GEMMA4` — `Gemma4ForConditionalGeneration` 등록
- **토크나이저**: `gemma4` 전용 타입 지원
- **GPTQ 변환**: `convert_hf_to_gguf.py`에서 GPTQ 가중치 디콴타이제이션 후 GGUF 재양자화
- **Gemma 4 특수 기능**: per_layer_token_embd, altup, laurel 텐서 매핑 포함
- **norm_shift = 0.0**: Gemma 4는 Gemma 3n과 동일하게 RMSNorm에 +1.0 오프셋 없음

## 사전 준비

### 1. llama.cpp 빌드 (Vulkan 백엔드)

```powershell
# llama.cpp 클론
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# Vulkan 백엔드로 빌드 (CMake)
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j

# 실행 파일 확인
.\build\bin\Release\llama-cli.exe --help
.\build\bin\Release\llama-bench.exe --help
```

### 2. 모델 변환 (GPTQ SafeTensors → GGUF)

```powershell
# Python 환경 준비
pip install torch safetensors sentencepiece gguf

# GPTQ INT8 모델을 GGUF Q8_0으로 변환
python convert_hf_to_gguf.py \
    P:\MyWorks\IgnisCore\models\gemma-4-e4b-int8 \
    --outfile gemma-4-e4b-int8-q8_0.gguf \
    --outtype q8_0

# 또는 FP16 GGUF로 변환 후 별도 양자화
python convert_hf_to_gguf.py \
    P:\MyWorks\IgnisCore\models\gemma-4-e4b-int8 \
    --outfile gemma-4-e4b-int8-f16.gguf \
    --outtype f16

.\build\bin\Release\llama-quantize.exe gemma-4-e4b-int8-f16.gguf gemma-4-e4b-int8-q8_0.gguf Q8_0
```

> **참고**: convert_hf_to_gguf.py는 GPTQ 가중치를 자동으로 디콴타이즈(float로 복원)한 후 GGUF 포맷으로 재양자화한다.  
> 따라서 GPTQ INT8 → dequant → float → Q8_0 과정이 수행된다.

### 3. (대안) FP16 원본 모델 사용

공정한 비교를 위해 GPTQ가 아닌 FP16 원본 모델도 사용 가능:

```powershell
python convert_hf_to_gguf.py \
    P:\MyWorks\IgnisCore\models\gemma-4-e4b \
    --outfile gemma-4-e4b-f16.gguf \
    --outtype f16

.\build\bin\Release\llama-quantize.exe gemma-4-e4b-f16.gguf gemma-4-e4b-q8_0.gguf Q8_0
```

## 벤치마크 실행

### IgnisCore 벤치마크

```powershell
cd P:\MyWorks\IgnisCore\src
dotnet run -- --benchmark --max-tokens 128
```

측정 항목:
- TTFT (Time To First Token)
- Decode throughput (tok/s)
- VRAM usage

### llama.cpp 벤치마크

```powershell
# llama-bench: 자동 벤치마크
.\build\bin\Release\llama-bench.exe \
    -m gemma-4-e4b-int8-q8_0.gguf \
    -ngl 99 \
    -t 1 \
    -p 32 \
    -n 128 \
    -r 3

# llama-cli: 프롬프트 기반 벤치마크
.\build\bin\Release\llama-cli.exe \
    -m gemma-4-e4b-int8-q8_0.gguf \
    -ngl 99 \
    -p "Hello, how are you?" \
    -n 128 \
    --no-display-prompt
```

`-ngl 99`: 모든 레이어를 GPU에 오프로드  
`-t 1`: CPU 스레드 1개  
`-p 32`: 프롬프트 토큰 수  
`-n 128`: 생성 토큰 수  

### 비교 기준

| 메트릭 | 설명 | IgnisCore 기준값 |
|--------|------|------------------|
| TTFT | 첫 토큰 생성 시간 | ~240ms |
| Decode throughput | 토큰/초 (warm) | ~10.28 tok/s |
| VRAM | GPU 메모리 사용량 | ~10,732 MB |
| Model load | 모델 로딩 시간 | ~106s |
| Managed heap | CPU 메모리 사용량 | ~69 MB |

## 예상 차이점

### IgnisCore 장점
- **직접 GPTQ 디콴타이제이션**: GPU 셰이더에서 직접 INT8→FP32 변환 (메모리 절약)
- **TurboQuant KV 캐시 압축**: 7개 full_attention 레이어에서 4-bit WHT 양자화
- **단일 바이너리**: .NET NativeAOT 배포 가능

### llama.cpp 장점
- **성숙한 Vulkan 셰이더**: 다양한 GPU에서 최적화된 GEMM 커널
- **Flash Attention**: Vulkan 백엔드에서 memory-efficient attention 지원
- **광범위한 양자화**: Q4_K_M, Q5_K_M, Q6_K 등 다양한 양자화 옵션
- **KV 캐시 양자화**: 내장 Q8_0/Q4_0 KV 캐시 양자화

## 벤치마크 결과

### 2026-04-14 (Session 34 — Shader Tuning Final)

**환경**:
- GPU: NVIDIA GeForce RTX 5070 Ti Laptop (12GB GDDR7, SM 120 Blackwell)
- Driver: 595.97
- OS: Windows 11
- Model: gemma-4-e4b-it BF16 (14 GiB, 7.52B params, 42 layers)

**3-Way Comparison** (back-to-back, same power state):

| 엔진 | Prefill (tok/s) | Decode tg128 (tok/s) | 비고 |
|------|----------------|---------------------|------|
| llama.cpp CUDA | 553.01 | 51.29 | pp32, r1 |
| llama.cpp Vulkan | 1204.53 | 49.52 | pp32, r1, NV_coopmat2 |
| **IgnisCore Vulkan** | **136.94** | **44.93** | ~12tok prefill |

**IgnisCore vs llama.cpp**:
- Decode: llama.cpp CUDA의 **87.6%**, Vulkan의 **90.7%**
- Prefill: llama.cpp CUDA의 24.8%, Vulkan의 11.4% ← 주요 개선 대상

**IgnisCore 프로파일** (Decode):
```
CPU record: 1.18 ms/tok, GPU execute: 21.26 ms/tok
Download: 0.00 ms/tok, PerLayer: 0.10 ms/tok
Cleanup: 0.04 ms/tok, Other: 0.01 ms/tok
Dispatches/tok: 827, Barriers/tok: 645
```

**최적화 히스토리**:
| 최적화 | Decode (tok/s) | 개선 |
|--------|---------------|------|
| Baseline (세션 33 초기) | ~30.21 | — |
| + Staging buffer | ~25.41 | Download 74%↓ |
| + Memory barriers | — | 드라이버 최적화 |
| + GPU-side argmax | ~35-37 | Download 제거 |
| + RmsNorm+GEMV fusion | 40.95 | Dispatch/Barrier −84 |
| + subgroupAdd + vec4 | **44.93** | GPU −8.2% |
| + Prefill NormTransposeRoPE (correctness fix) | 44 (decode) / 137 (prefill) | Prefill Q/K/V norm 추가 |
| + Flash Attention prefill | **~43** / **~137** | 909 dispatches, 727 barriers |

**Prefill 프로파일** (Flash Attention + NormTransposeRoPE):
```
CPU record: 1.84 ms, GPU execute: 83.93 ms
Download: 1.15 ms, Cleanup: 0.04 ms
Dispatches: 909, Barriers: 727
```

**주요 개선사항 (Session 34)**:
- **Prefill 정규화 버그 수정**: Q/K/V에 RmsNorm, RoPE, Transpose가 누락되어 있었음
- **NormTransposeRoPE**: Norm + Transpose [S*H,D]→[H,S,D] + RoPE를 1개 dispatch로 퓨전
- **Flash Attention**: Online softmax 기반 Score+Softmax+Value를 1개 dispatch로 퓨전
- **역전치 제거**: FlashAttn이 [S,H,D]를 직접 출력하여 TransposeInPlace 불필요

**유효 대역폭**: 7.5 GB/tok ÷ 21.26 ms = ~353 GB/s (이론 504 GB/s 대비 70%)
