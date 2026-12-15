$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$source = Join-Path $project 'REPORT_V62.md'
$html = (ConvertFrom-Markdown -InputObject ([System.IO.File]::ReadAllText($source))).Html
$html = $html.Replace('<table>','<div class="scroll" tabindex="0"><table>').Replace('</table>','</table></div>')
$panel = [System.IO.File]::ReadAllText((Join-Path $PSScriptRoot 'panel.html'))
$data = [System.IO.File]::ReadAllText((Join-Path $project 'results/v62/explore.json'))
$anchor = '<!--interactive-->'
if (-not $html.Contains($anchor)) { throw 'Missing report insertion point' }
$html = $html.Replace($anchor, $panel.Replace('__RESULTS__', $data))
$head = @"
<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V6.2 · 强变化基因为什么掉出前 50 名？</title>
<style>
:root{--ink:#142f45;--quiet:#496578;--accent:#026d66;--line:#d9e4e5}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);font:17px/1.88 system-ui,"Microsoft YaHei",sans-serif;background:#f6f8fa}
main,nav{max-width:1100px;margin:auto;padding:0 6%}
nav{padding-block:20px;display:flex;gap:1.2rem;flex-wrap:wrap;font-size:.85rem;align-items:center}
nav a{font-weight:600;text-decoration:none}nav span{margin-right:auto;letter-spacing:.1em;font-weight:700}
main{background:#fff;box-shadow:0 1px 22px #18314908;padding-top:44px;padding-bottom:50px;margin-bottom:48px;border-top:5px solid var(--accent)}
h1,h2,h3{line-height:1.4;text-wrap:balance}
h1{font-size:clamp(1.7rem,4vw,2.45rem);margin:0 0 .45em;letter-spacing:-.02em}
h1+p{font-size:.95rem;color:var(--quiet);margin:0 0 2em}
h1+p+p{padding:1.1em 1.35em;background:#e8f5f0;border-left:4px solid var(--accent)}
h2{margin:2.2em 0 .75em;border-top:1px solid var(--line);padding-top:1.25em;font-size:1.55rem}
h3{font-size:1.1rem;margin-top:1.7em}p,li{overflow-wrap:anywhere}
a{color:var(--accent);text-underline-offset:.22em;text-decoration-thickness:1px}
a:hover{color:#b24e31}strong{font-weight:700}img{display:block;width:100%;height:auto;margin:1.5em auto;border:1px solid var(--line)}
blockquote{margin:1.6em 0;padding:.2em 1.4em;background:#f2f6fa;font-weight:500}
li{margin-bottom:.6em}ol,ul{padding-left:1.35em}
.scroll{margin:1.4em 0;overflow:auto}table{border-collapse:collapse;width:100%;font-size:.905rem;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:10px 14px;border-bottom:1px solid var(--line);text-align:right}td:first-child,th:first-child{text-align:left}
th{background:#163950;color:#fff;font-weight:550}tr:nth-child(even){background:#f2f7fa}
tbody tr:hover{background:#e8f5f0}
@media(max-width:660px){main{padding:28px 5%}body{font-size:16px}nav span{width:100%}nav{gap:.8rem}h2{font-size:1.27rem}td,th{padding:9px}}
@media print{body{background:white;font-size:10.5pt}main{max-width:none;box-shadow:none;padding:10pt 0;border:0;margin:0}nav{display:none}h1,h2,h3{break-after:avoid}img,tr,blockquote{break-inside:avoid}.scroll{overflow:visible}table{font-size:9pt;white-space:normal}th,td{color:var(--ink);padding:4pt}a{text-decoration:none}}
</style></head><body>
<nav><span>AIVC　/　V6.2</span><a href="REPORT_V61.html">上一轮实验</a><a href="v62/PLAN.md">比较约定</a><a href="v62/README.md">复现步骤</a><a href="results/v62/contrasts.csv">结果表</a></nav>
<main>
"@
$output = Join-Path $project 'REPORT_V62.html'
[System.IO.File]::WriteAllText($output, $head + $html + '</main></body></html>', [System.Text.UTF8Encoding]::new($false))
Write-Output $output