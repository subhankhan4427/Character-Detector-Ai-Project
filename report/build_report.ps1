# Build the IEEE report using the local Windows Times New Roman fonts.
$projectRoot = Split-Path -Parent $PSScriptRoot
$fontDirectory = Join-Path $PSScriptRoot 'fonts'
New-Item -ItemType Directory -Force -Path $fontDirectory | Out-Null
foreach ($name in @('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf')) {
    Copy-Item -LiteralPath (Join-Path 'C:\Windows\Fonts' $name) -Destination $fontDirectory
}
Push-Location $projectRoot
try {
    tectonic --outdir report report/main.tex
} finally {
    Pop-Location
}
