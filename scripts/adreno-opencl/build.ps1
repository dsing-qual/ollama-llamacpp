param(
    [Parameter(Mandatory = $true)]
    [string]$Go,
    [Parameter(Mandatory = $true)]
    [string]$MingwRoot,
    [Parameter(Mandatory = $true)]
    [string]$ClangRoot,
    [Parameter(Mandatory = $true)]
    [string]$OpenCLRoot,
    [string]$VcVars = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat',
    [string]$BaselineSource,
    [switch]$SkipNative
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Package = Join-Path $RepoRoot 'build\adreno-opencl'
$NativeBuild = Join-Path $RepoRoot 'build\adreno-opencl-native'
$Go = (Resolve-Path $Go).Path
$MingwRoot = (Resolve-Path $MingwRoot).Path
$ClangRoot = (Resolve-Path $ClangRoot).Path
$OpenCLRoot = (Resolve-Path $OpenCLRoot).Path
New-Item -ItemType Directory -Force $Package | Out-Null

function Invoke-Logged {
    param([string]$Command, [string[]]$Arguments, [string]$Log)
    $SavedPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Command @Arguments 2>&1 | Tee-Object -FilePath $Log -Append
        $ExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $SavedPreference
    }
    if ($ExitCode -ne 0) {
        throw "$Command failed with exit code $ExitCode; see $Log"
    }
}

Push-Location $RepoRoot
try {
    if (-not $SkipNative) {
        $VcVars = (Resolve-Path $VcVars).Path
        $VcEnvironment = & cmd.exe /d /s /c "`"$VcVars`" amd64_arm64 >nul && set"
        if ($LASTEXITCODE -ne 0) { throw 'MSVC ARM64 environment initialization failed' }
        foreach ($Entry in $VcEnvironment) {
            if ($Entry -match '^([^=]+)=(.*)$') {
                [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
            }
        }
        $VsRoot = Split-Path (Split-Path (Split-Path (Split-Path $VcVars -Parent) -Parent) -Parent) -Parent
        $NinjaBin = Join-Path $VsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
        $env:PATH = "$ClangRoot\bin;$NinjaBin;$env:PATH"
        Remove-Item Env:OLLAMA_LLAMA_CPP_SOURCE -ErrorAction SilentlyContinue
        $Configure = @(
            '-S', (Join-Path $RepoRoot 'llama\server'), '-B', $NativeBuild, '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release',
            "-DCMAKE_TOOLCHAIN_FILE=$RepoRoot\cmake\windows-arm64-opencl-msvc.cmake",
            '-DBUILD_SHARED_LIBS=ON', '-DGGML_BACKEND_DL=ON', '-DGGML_OPENCL=ON',
            '-DGGML_OPENMP=OFF', '-DGGML_NATIVE=OFF', '-DGGML_CPU_ALL_VARIANTS=OFF',
            '-DGGML_OPENCL_USE_ADRENO_KERNELS=ON',
            "-DOpenCL_INCLUDE_DIR=$OpenCLRoot\include", "-DOpenCL_LIBRARY=$OpenCLRoot\lib\OpenCL.lib"
        )
        Invoke-Logged -Command 'cmake' -Arguments $Configure -Log "$Package\native-configure.log"
        Invoke-Logged -Command 'cmake' -Arguments @(
            '--build', $NativeBuild, '--target', 'llama-server', 'llama-quantize', '--parallel', '8'
        ) -Log "$Package\native-build.log"
    }
    if (-not (Test-Path "$NativeBuild\bin\ggml-opencl.dll")) {
        throw 'No OpenCL native payload exists in this checkout; run without -SkipNative first'
    }
    $NativeDestination = Join-Path $Package 'lib\ollama'
    New-Item -ItemType Directory -Force $NativeDestination | Out-Null
    Copy-Item "$NativeBuild\bin\*.dll" $NativeDestination
    Copy-Item "$NativeBuild\bin\*.exe" $NativeDestination
    Copy-Item "$MingwRoot\aarch64-w64-mingw32\bin\*.dll" $Package

    $env:PATH = "$MingwRoot\bin;$MingwRoot\aarch64-w64-mingw32\bin;$env:PATH"
    $env:CC = "$MingwRoot\bin\aarch64-w64-mingw32-gcc.exe"
    $env:CXX = "$MingwRoot\bin\aarch64-w64-mingw32-g++.exe"
    $env:GOOS = 'windows'
    $env:GOARCH = 'arm64'
    $env:CGO_ENABLED = '1'
    $env:CGO_CFLAGS = '-D_WIN32_WINNT=0x0A00'
    $env:GOTOOLCHAIN = 'auto'
    $env:GOMAXPROCS = '6'

    if ($BaselineSource) {
        $BaselineSource = (Resolve-Path $BaselineSource).Path
        $BaselineCommit = & git -C $BaselineSource rev-parse HEAD
        $BaselineChanges = & git -C $BaselineSource status --porcelain
        if ($LASTEXITCODE -ne 0 -or $BaselineChanges -or $BaselineCommit -ne '924cc286cc592f49c481fa84e15fa60dbc75989e') {
            throw 'BaselineSource must be the clean original pinned mainline commit'
        }
        Push-Location $BaselineSource
        try {
            Invoke-Logged -Command $Go -Arguments @(
                'build', '-buildvcs=true', '-o', "$Package\ollama-upstream.exe", '.'
            ) -Log "$Package\baseline-build.log"
        } finally {
            Pop-Location
        }
    }
    Invoke-Logged -Command $Go -Arguments @(
        'test', './discover', './llm', '-count=1'
    ) -Log "$Package\package-tests.log"
    Invoke-Logged -Command $Go -Arguments @(
        'build', '-buildvcs=true', '-o', "$Package\ollama-opencl.exe", '.'
    ) -Log "$Package\go-build.log"

    $Commit = & git rev-parse HEAD
    $Branch = & git branch --show-current
    $SourceChanges = & git status --porcelain --untracked-files=no
    $NativeCommit = & git -C "$NativeBuild\_deps\llama_cpp-src" rev-parse HEAD
    if ($LASTEXITCODE -ne 0) { throw 'Cannot establish pinned native source provenance' }
    $Binaries = @{}
    foreach ($Binary in @('ollama-opencl.exe', 'ollama-upstream.exe')) {
        if (Test-Path "$Package\$Binary") {
            $Binaries[$Binary] = @{
                sha256 = (Get-FileHash "$Package\$Binary" -Algorithm SHA256).Hash.ToLowerInvariant()
                go_build_info = @(& $Go version -m "$Package\$Binary")
            }
        }
    }
    $Metadata = @{
        built_at = (Get-Date).ToString('o')
        source = @{ path = $RepoRoot; commit = $Commit; branch = $Branch; modified = [bool]$SourceChanges }
        native = @{ path = $NativeBuild; commit = $NativeCommit; ref = (Get-Content "$RepoRoot\LLAMA_CPP_VERSION" -Raw).Trim() }
        tools = @{ go = $Go; mingw = $MingwRoot; clang = $ClangRoot; opencl_sdk = $OpenCLRoot }
        binaries = $Binaries
    }
    $Metadata | ConvertTo-Json -Depth 8 | Set-Content "$Package\build-info.json" -Encoding UTF8
    Write-Output "PASS: branch ARM64 build and package tests; output: $Package"
} finally {
    Pop-Location
}
