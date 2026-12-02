param(
    [ValidateRange(1024, 65535)][int]$Port = 11440,
    [switch]$FixedOnly,
    [string]$Prompt
)

$ErrorActionPreference = 'Stop'
$Arguments = @((Join-Path $PSScriptRoot 'demo.py'), '--port', "$Port")
if ($FixedOnly) { $Arguments += '--fixed-only' }
if ($Prompt) { $Arguments += @('--prompt', $Prompt) }
& python @Arguments
if ($LASTEXITCODE -ne 0) { throw "OpenCL demo failed with code $LASTEXITCODE; inspect its report" }
