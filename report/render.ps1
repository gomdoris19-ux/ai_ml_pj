param([string]$pptx, [string]$outdir)
New-Item -ItemType Directory -Force $outdir | Out-Null
Get-ChildItem $outdir -Filter *.png | Remove-Item -Force
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open($pptx, $true, $false, $false)
$i = 1; foreach ($s in $pres.Slides) { $s.Export((Join-Path $outdir ("s{0:D2}.png" -f $i)), "PNG", 1600, 900); $i++ }
$pres.Close(); $app.Quit()
