$ErrorActionPreference = 'Stop'
$DemoDir = Join-Path $PSScriptRoot 'godot_3d_demo'
$GodotExe = $env:GODOT_EXE
if (-not $GodotExe -or -not (Test-Path $GodotExe)) {
    $cmd = Get-Command Godot_v4*win64.exe, godot4, godot -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) {
        $GodotExe = $cmd.Source
    } else {
        throw 'Godot 4 executable not found on PATH. Install Godot 4 or set $env:GODOT_EXE.'
    }
}
Write-Host "Launching Godot 4 Real 3D Water Tank & Volumetric Cloud Demo ($GodotExe)..."
& $GodotExe --path $DemoDir
