# Hornet observation-resolution ablation (M2 charms): the three DER runs, one after another (they share the game).
# Stops at the first run that fails or is stopped with Ctrl+C; `uv run hkrl resume <name>` continues that one.
Set-Location $PSScriptRoot

foreach ($res in '160x90', '256x160', '352x224') {
    Write-Host "=== der_hornet_${res}_charms ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))"
    uv run hkrl train --config "experiments/hk_der_hornet_$res.yaml" --name "der_hornet_${res}_charms"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "=== der_hornet_${res}_charms exited with code $LASTEXITCODE; stopping"
        exit $LASTEXITCODE
    }
}
Write-Host "=== all three done ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))"
