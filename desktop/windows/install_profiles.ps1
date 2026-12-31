param(
    [string]$ProfileDir = "",
    [string]$BinaryPath = "",
    [switch]$SkipPlugin
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
if ([string]::IsNullOrWhiteSpace($ProfileDir)) {
    $ProfileDir = Join-Path $RepoRoot "out\desktop_profiles"
}

if (-not (Test-Path $ProfileDir)) {
    Write-Error "Profile directory not found: $ProfileDir`nRun first: rawstock-desktop export-profiles --out-dir out\desktop_profiles --cameras gfx100ii"
    exit 1
}

$LrcDcpDst = Join-Path $env:APPDATA "Adobe\CameraRaw\CameraProfiles\Rawstock"
$LrcXmpDst = Join-Path $env:APPDATA "Adobe\CameraRaw\Settings\Rawstock"
$LrcPluginDst = Join-Path $env:APPDATA "Adobe\Lightroom\Modules\RawstockFilmFX.lrplugin"

New-Item -ItemType Directory -Force -Path $LrcDcpDst, $LrcXmpDst | Out-Null

$SrcDcpDir = Join-Path $ProfileDir "LightroomClassic\CameraProfiles"
$SrcXmpDir = Join-Path $ProfileDir "LightroomClassic\Settings"

Write-Host "Installing Lightroom Classic Linear DCP base profiles -> $LrcDcpDst"
Get-ChildItem -Path $LrcDcpDst -Filter "*.dcp" -ErrorAction SilentlyContinue | Remove-Item -Force
Copy-Item -Path (Join-Path $SrcDcpDir "*.dcp") -Destination $LrcDcpDst -Force

Write-Host "Installing Lightroom Classic Enhanced Profiles (.xmp) -> $LrcXmpDst"
Get-ChildItem -Path $LrcXmpDst -Recurse -Filter "*.xmp" -ErrorAction SilentlyContinue | Remove-Item -Force
Copy-Item -Path (Join-Path $SrcXmpDir "*") -Destination $LrcXmpDst -Recurse -Force

if (-not $SkipPlugin) {
    $SrcPlugin = Join-Path $RepoRoot "desktop\RawstockFilmFX.lrplugin"
    if (Test-Path $SrcPlugin) {
        Write-Host "Installing RawstockFilmFX.lrplugin -> $LrcPluginDst"
        New-Item -ItemType Directory -Force -Path $LrcPluginDst | Out-Null
        Copy-Item -Path (Join-Path $SrcPlugin "*") -Destination $LrcPluginDst -Recurse -Force

        if ([string]::IsNullOrWhiteSpace($BinaryPath)) {
            $Candidate = Join-Path $env:USERPROFILE ".cargo\bin\rawstock-desktop.exe"
            if (Test-Path $Candidate) { $BinaryPath = $Candidate }
        }
        if (-not [string]::IsNullOrWhiteSpace($BinaryPath) -and (Test-Path $BinaryPath)) {
            $BinDst = Join-Path $LrcPluginDst "bin"
            New-Item -ItemType Directory -Force -Path $BinDst | Out-Null
            Copy-Item -Path $BinaryPath -Destination (Join-Path $BinDst "rawstock-desktop.exe") -Force
            Write-Host "Bundled rawstock-desktop.exe inside plugin -> $BinDst"
        }
    }
}

Write-Host "Done. Restart Lightroom Classic to load Rawstock profiles and Rawstock Film FX plugin."
