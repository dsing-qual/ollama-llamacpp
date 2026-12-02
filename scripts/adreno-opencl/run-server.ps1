param([ValidateRange(1024, 65535)][int]$Port = 11440)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Package = Join-Path $RepoRoot 'build\adreno-opencl'
$env:OLLAMA_HOST = "127.0.0.1:$Port"
$env:OLLAMA_MODELS = Join-Path $Package 'models'
$env:OLLAMA_DEBUG = '1'
$env:OLLAMA_CONTEXT_LENGTH = '2048'
$env:OLLAMA_FLASH_ATTENTION = 'false'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_NO_CLOUD = 'true'
$env:OLLAMA_NOPRUNE = 'true'
Remove-Item Env:OLLAMA_LLM_LIBRARY -ErrorAction SilentlyContinue
& (Join-Path $Package 'ollama-opencl.exe') serve
if ($LASTEXITCODE -ne 0) { throw "Ollama exited with code $LASTEXITCODE" }
