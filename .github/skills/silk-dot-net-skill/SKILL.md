---
name: "Vulkan & Platform Native Implementation"
description: "Vulkan P/Invoke 바인딩과 Windows 플랫폼 네이티브 구현 (GLFW/Silk.NET 완전 대체)"
version: "1.0"
owner: "team"
---

# 목적

- Silk.NET 의존성 완전 제거 및 Vulkan/GLFW 기능을 **순수 P/Invoke** 또는 **Windows Native API**로 직접 구현한다.
- Windowing, 입력 처리(Input), Vulkan 렌더링을 **Windows 전용 Native 구현**으로 대체한다.
- NativeAOT 친화적인 최신 C# 문법을 표준으로 사용한다.

# 적용 시점

- Silk.NET 패키지 참조 제거 작업 시
- Vulkan API 호출 구현 (인스턴스/디바이스/스왑체인/렌더패스/커맨드버퍼 등)
- 윈도우 생성, 입력 처리(키보드/마우스/포인터) 구현 시
- 플랫폼 추상화 계층(IPlatformBackend) 재설계 시

# 핵심 원칙

1. **Vulkan 다이렉트 P/Invoke**
   - Silk.NET.Vulkan 소스를 참고하되, 직접 P/Invoke 바인딩을 구현한다.
   - `LibraryImport` (C# 11+, NativeAOT 친화) 기반 호출 규약 사용
   - 필수 확장(EXT/KHR)을 포함하여 정의한다.

2. **Windows 플랫폼 (Win32 + Direct Input)**
   - 윈도우 생성/메시지 루프는 **Win32 API** 기반
   - 입력(키보드/마우스/포인터)은 **DirectInput** 또는 **Raw Input** 사용
   - Surface 생성은 Win32 HWND 기반
   - IME 지원은 Windows Native 방식 (입력기)

3. **추상화 인터페이스 유지**
   - `IPlatformBackend` 유지하되, Windows 전용 구현으로 명시
   - 향후 크로스플랫폼 확장 시를 대비한 설계 (Linux/macOS는 별도 구현)

4. **NativeAOT 준수**
   - 리플렉션/동적 호출 금지
   - 모든 P/Invoke는 명시적 마샬링 지정
   - COM/DirectInput 사용 시 정적 타입 기반 구현

# 주요 구현 항목

## 1) Vulkan P/Invoke 계층 (Duxel.Core/Duxel.Vulkan)

**역할**: Vulkan API를 .NET 타입 안전하게 래핑

```
src/
├── Duxel.Vulkan/
│   ├── Vulkan/
│   │   ├── VulkanLibrary.cs          # LibraryImport 기반 P/Invoke 선언
│   │   ├── VulkanTypes.cs            # Vulkan 구조체/핸들 정의
│   │   ├── VulkanExtensions.cs       # EXT/KHR 확장 바인딩
│   │   ├── VulkanConstants.cs        # 상수 정의
│   │   └── VulkanHelpers.cs          # 유틸리티 함수
│   ├── Renderer/
│   │   ├── VulkanRenderer.cs         # 렌더러 구현
│   │   ├── VulkanSwapchain.cs        # 스왑체인 재생성 로직
│   │   └── ... (기존 구조 유지)
```

**P/Invoke 규칙**:
- `LibraryImport("vulkan-1.dll")` 사용
- `UnmanagedCallConv.Winapi` 명시
- `StringMarshalling = StringMarshalling.Utf8` 기본 (Vulkan은 UTF-8)
- 구조체는 `StructLayout(LayoutKind.Sequential)`로 정확히 정의

## 2) Windows 플랫폼 계층 (Duxel.Platform.Windows)

**역할**: 윈도우 생성, 입력 처리, Surface 제공

```
src/
├── Duxel.Platform.Windows/
│   ├── Win32/
│   │   ├── Win32Interop.cs           # Win32 API P/Invoke (GetMessage/CreateWindow/etc)
│   │   ├── Win32Types.cs             # HWND, MSG, 구조체 정의
│   │   ├── DirectInputInterop.cs     # DirectInput 8 COM 바인딩
│   │   ├── DirectInputTypes.cs       # IDirectInput8, IDirectInputDevice8 등
│   │   └── Win32Constants.cs         # 상수
│   ├── Platform/
│   │   ├── WindowsPlatformBackend.cs # IPlatformBackend 구현
│   │   ├── Win32Window.cs            # 윈도우 생성/이벤트 루프
│   │   ├── DirectInputHandler.cs     # 입력 처리 (DirectInput)
│   │   └── Win32Surface.cs           # Vulkan Surface 생성
```

**구현 원칙**:
- 메시지 루프: `GetMessage` → `TranslateMessage` → `DispatchMessage` 패턴
- 오류(-1) 처리 반드시 포함
- `DefWindowProc` 필수 호출
- 입력은 DirectInput 또는 Raw Input으로 통합 수집

## 3) 제거할 Silk.NET 패키지 및 참고 방법

| 패키지 | 이유 | 대체 | 참고 자료 |
|--------|------|-----|---------|
| `Silk.NET.Vulkan` | 직접 P/Invoke로 구현 | `VulkanLibrary.cs` + `VulkanTypes.cs` | `.github/skills/silk-dot-net-skill/Silk.NET/src/Vulkan` |
| `Silk.NET.Vulkan.Extensions.EXT/KHR` | 직접 정의 | `VulkanExtensions.cs` | `.github/skills/silk-dot-net-skill/Silk.NET/src/Vulkan/Extensions` |
| `Silk.NET.GLFW` | 제거(GLFW 미사용) | Win32 API | (GLFW 제거, 참고 불필요) |
| `Silk.NET.Windowing` | Win32 네이티브 구현 | `Win32Window.cs` | `.github/skills/silk-dot-net-skill/Silk.NET/src/Windowing` (참고용만) |
| `Silk.NET.Input` | DirectInput 구현 | `DirectInputHandler.cs` | `.github/skills/silk-dot-net-skill/Silk.NET/src/Input` (참고용만) |
| `Silk.NET.Maths` | System.Numerics 사용 | `Vector2/Vector3/Matrix4x4` | System.Numerics 사용 |
| `Silk.NET.OpenAL` | 완전 제거 | (오디오 미지원 또는 다른 구현) | 제거 |

**Silk.NET 소스 참고 정책**:
- `.github/skills/silk-dot-net-skill/Silk.NET/` 폴더는 참고 자료로만 사용
- 구현 시 **Silk.NET 소스를 분석하고 이해**한 후 **독립적인 P/Invoke로 직접 재구현**
- Vulkan 타입/상수/함수 시그니처는 **Vulkan 공식 명세** 기준으로 정확히 작성
- 기존 코드의 논리/패턴은 참고하되, **순수 C# + P/Invoke** 방식으로 통일

# 마이그레이션 전략

## Phase 1: Vulkan P/Invoke 기초 구축
1. Silk.NET 소스에서 Vulkan 바인딩 참조
2. `VulkanLibrary.cs`에 핵심 함수 정의 (`vkCreateInstance`, `vkCreateDevice` 등)
3. `VulkanTypes.cs`에 필수 구조체/핸들 정의
4. 기존 `VulkanRenderer`를 새 바인딩으로 포팅

## Phase 2: Windows 플랫폼 구현
1. `Win32Window.cs`에 윈도우 생성/메시지 루프 구현
2. `DirectInputHandler.cs`에 입력 처리 추가
3. `WindowsPlatformBackend` → `IPlatformBackend` 구현
4. `Win32Surface` → Vulkan Surface 생성

## Phase 3: 통합 및 테스트
1. 샘플 앱 포팅 (Duxel.Sample → Duxel.Sample.Windows)
2. NativeAOT 컴파일 검증
3. Silk.NET 패키지 참조 제거

# 참고 문서(공식)

## Vulkan
- Vulkan Guide: https://docs.vulkan.org/guide/latest/
- Vulkan Spec: https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html
- Vulkan Samples: https://github.com/KhronosGroup/Vulkan-Samples
- Win32 Surface Creation: https://docs.vulkan.org/spec/latest/chapters/extensions/vk_khr_win32_surface.html

## Windows Platform
- About Messages and Message Queues: https://learn.microsoft.com/windows/win32/winmsg/about-messages-and-message-queues
- CreateWindowEx: https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-createwindowexa
- GetMessage: https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-getmessagea
- DirectInput 8: https://learn.microsoft.com/previous-versions/windows/desktop/ee416842(v=vs.85)
- Raw Input: https://learn.microsoft.com/windows/win32/inputdev/raw-input

## P/Invoke & NativeAOT
- P/Invoke Source Generation (LibraryImport): https://learn.microsoft.com/dotnet/standard/native-interop/pinvoke-source-generation
- Native Interop Best Practices: https://learn.microsoft.com/dotnet/standard/native-interop/best-practices
- NativeAOT Deployment: https://learn.microsoft.com/dotnet/core/deploying/native-aot/

## Silk.NET 소스(참고용)
- Vulkan bindings: https://github.com/dotnet/Silk.NET/tree/main/src/Vulkan
- GLFW bindings: https://github.com/dotnet/Silk.NET/tree/main/src/Windowing/Silk.NET.Windowing.Glfw
- DirectInput: https://github.com/dotnet/Silk.NET/tree/main/src/Input

# 시각적 활성 표시

- 스킬이 적용되는 응답에는 명확한 표시를 포함한다.
- 예: "🟢 Skill Active: Vulkan & Platform Native Implementation" 응답 상단 표기
