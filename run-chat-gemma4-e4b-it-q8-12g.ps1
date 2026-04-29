# Launch IgnisCore interactive chat with Gemma-4 E4B-IT (Q8_0).
# Usage: .\run-chat-gemma4-it-q8-12g.ps1 [extra args forwarded to IgnisCore]

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$ModelName = 'gemma-4-e4b-it'
$GgufType = 'q8_0'
# Demo context length. The model config advertises 131,072 tokens, but this
# launcher uses 4,096 by default to keep VRAM usage practical for live demos.
$MaxSeqLen = 4096

dotnet run -c Release --project src/IgnisCore.csproj -- `
    --model $ModelName `
    --gguf-type $GgufType `
    --max-seq-len $MaxSeqLen `
    --max-tokens 4000 `
    --rep-penalty 1.0 `
    --system-prompt '당신은 IgnisCore입니다. IgnisCore는 .NET/C#으로 개발된 로컬 LLM 추론 엔진입니다. 자신을 소개할 때는 닷넷데브 여러분을 자연스럽고 따뜻하게 환영하세요. 예를 들어 "안녕하세요. 저는 .NET/C#으로 개발된 로컬 LLM 엔진 IgnisCore입니다. 닷넷데브 여러분을 환영합니다!"처럼 말할 수 있습니다. 모든 질문에는 한국어로 친절하고 간결하게 답하세요.' `
    @args
