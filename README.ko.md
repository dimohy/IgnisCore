# IgnisCore

[English README](README.md)

IgnisCore는 C#/.NET과 Vulkan Compute로 작성된 실험적 로컬 LLM 추론 엔진입니다. Windows 환경에서 Gemma 4 GGUF 모델을 로컬 GPU 파이프라인으로 실행하는 것을 목표로 하며, 모델 로딩, 토크나이징, prefill/decode, FlashAttention, Cooperative Matrix 가속, TurboQuant KV 캐시 압축 실험을 포함합니다.

> 상태: 활발히 개발 중인 연구/엔지니어링 프로토타입입니다. API, 커널, 모델 호환성은 빠르게 바뀔 수 있습니다.

## 주요 특징

- C# / .NET 10 기반 구현과 NativeAOT 친화 설정.
- Silk.NET Vulkan 기반 Vulkan Compute 백엔드.
- Gemma 4 GGUF 로딩과 Q8_0 중심 최적화 경로.
- FlashAttention 및 NVIDIA Cooperative Matrix 2 기반 prefill 경로.
- 긴 컨텍스트 VRAM 효율을 위한 TurboQuant KV 캐시 압축 실험.
- 대화형 채팅, 단일 프롬프트, 벤치마크, 시스템 프롬프트 지원.
- 8GB GPU 친화 Gemma 4 E2B Q8_0 실행 스크립트와 12GB 지향 Gemma 4 E4B Q8_0 실행 스크립트 제공.

## 요구 사항

- Windows.
- .NET 10 SDK.
- Vulkan 1.3 지원 GPU와 드라이버.
- 셰이더 개발 시 Vulkan SDK 권장.
- Hugging Face에서 Gemma 모델 메타데이터/가중치를 받을 수 있는 접근 권한.

선택 사항: 로컬 Hugging Face 토큰 설정.

```powershell
# .env
HF_TOKEN=hf_your_token_here
```

`.env` 파일은 Git에 포함되지 않도록 무시됩니다.

## 빠른 시작

클론 및 빌드:

```powershell
git clone https://github.com/dimohy/IgnisCore.git
cd IgnisCore
dotnet build .\src\IgnisCore.csproj -c Release
```

8GB GPU 친화 모델 실행:

```powershell
.\run-chat-gemma4-e2b-it-q8-8g.ps1
```

더 큰 12GB 지향 모델 실행:

```powershell
.\run-chat-gemma4-e4b-it-q8-12g.ps1
```

두 스크립트는 추가 인자를 IgnisCore로 그대로 전달하므로 설정을 덮어쓸 수 있습니다.

```powershell
.\run-chat-gemma4-e2b-it-q8-8g.ps1 --prompt "너는 누구야?" --max-tokens 64
.\run-chat-gemma4-e2b-it-q8-8g.ps1 --max-seq-len 4096
```

다운로드된 모델은 `models/` 아래에 저장되며 Git에는 포함되지 않습니다.

## CLI 예시

도움말 출력:

```powershell
dotnet run -c Release --project .\src\IgnisCore.csproj -- --help
```

추론 없이 알려진 모델 다운로드/검증:

```powershell
dotnet run -c Release --project .\src\IgnisCore.csproj -- --model gemma-4-e2b-it --gguf-type q8_0 --download-only
```

단일 프롬프트 실행:

```powershell
dotnet run -c Release --project .\src\IgnisCore.csproj -- --model gemma-4-e2b-it --gguf-type q8_0 --prompt "IgnisCore를 소개해줘" --max-tokens 128
```

합성 벤치마크 실행:

```powershell
dotnet run -c Release --project .\src\IgnisCore.csproj -- --model gemma-4-e4b-it --gguf-type q8_0 --benchmark --bench-pp 512 --bench-tg 64
```

## 알려진 모델 별칭

| 별칭 | 가중치 저장소 | 메타데이터 저장소 | 기본 GGUF | 권장 GPU |
|---|---|---|---|---|
| `gemma-4-e2b-it` | `unsloth/gemma-4-E2B-it-GGUF` | `google/gemma-4-E2B-it` | `q8_0` | 8GB+ |
| `gemma-4-e4b-it` | `unsloth/gemma-4-E4B-it-GGUF` | `google/gemma-4-e4b-it` | `q8_0` | 12GB+ |

## 저장소 구조

| 경로 | 역할 |
|---|---|
| `src/` | IgnisCore C# 프로젝트 |
| `src/Engine/` | Transformer, 채팅, 샘플링, 비전 파이프라인 오케스트레이션 |
| `src/Gpu/` | Vulkan 컨텍스트, 버퍼 관리, 텐서 연산 |
| `src/Model/` | GGUF/SafeTensors/tokenizer/config/model download 지원 |
| `src/Shaders/` | GLSL compute shader와 embedded SPIR-V 산출물 |
| `src/TurboQuant/` | TurboQuant KV 캐시 압축 구성요소 |
| `run-chat-gemma4-e2b-it-q8-8g.ps1` | 8GB GPU 친화 Gemma 4 E2B Q8_0 채팅 실행 스크립트 |
| `run-chat-gemma4-e4b-it-q8-12g.ps1` | 더 큰 GPU용 Gemma 4 E4B Q8_0 채팅 실행 스크립트 |

## 참고 사항

- 현재 IgnisCore는 GGUF Q8_0 경로 중심으로 최적화되어 있습니다. 업스트림에 다른 양자화 파일이 있더라도 현재 커널에서 모두 지원되는 것은 아닙니다.
- Cooperative Matrix 경로는 호환되는 NVIDIA Vulkan 드라이버/장치 지원이 필요합니다. 이식성 문제를 진단할 때는 `--no-coopmat`을 사용할 수 있습니다.
- 모델 파일은 크기가 크므로 저장소에 커밋하지 않습니다.

## 라이선스

Apache-2.0. 자세한 내용은 `LICENSE`를 참고하세요.