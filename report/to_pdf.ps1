# PowerPoint 로 pptx → pdf (제출용). 사용: powershell -ExecutionPolicy Bypass -File report\to_pdf.ps1 report\Final_Report_draft.pptx report\Final_Report_draft.pdf
param([string]$pptx, [string]$pdf)
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open((Resolve-Path $pptx).Path, $true, $false, $false)
$pres.SaveAs([System.IO.Path]::GetFullPath($pdf), 32)   # 32 = ppSaveAsPDF
$pres.Close(); $app.Quit()
