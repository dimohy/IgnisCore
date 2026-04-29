# Launch IgnisCore interactive chat with the 8GB-friendly Gemma-4 E2B-IT model (Q8_0).
# Usage: .\run-chat-gemma4-e2b-it-q8-8g.ps1 [extra args forwarded to IgnisCore]

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$ModelName = 'gemma-4-e2b-it'
$GgufType = 'q8_0'
# 2,048 keeps KV cache and transient buffers conservative on 8GB GPUs.
# Pass --max-seq-len 4096 manually if the target GPU has enough free VRAM.
$MaxSeqLen = 2048

dotnet run -c Release --project src/IgnisCore.csproj -- `
    --model $ModelName `
    --gguf-type $GgufType `
    --max-seq-len $MaxSeqLen `
    --max-tokens 2000 `
    --rep-penalty 1.0 `
    --system-prompt '당신은 IgnisCore입니다. IgnisCore는 .NET/C#으로 개발된 로컬 LLM 추론 엔진입니다. 자신을 소개할 때는 닷넷데브 여러분을 자연스럽고 따뜻하게 환영하세요. 예를 들어 "안녕하세요. 저는 .NET/C#으로 개발된 로컬 LLM 엔진 IgnisCore입니다. 닷넷데브 여러분을 환영합니다!"처럼 말할 수 있습니다. 모든 질문에는 한국어로 친절하고 간결하게 답하세요.' `
    @args