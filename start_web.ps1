param(
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Py = "$Root\.venv-amt\Scripts\python.exe"

# 自动清理同端口残留的旧版后台进程，确保最新代码与静态路由生效
Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
    Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
}

Write-Host "正在启动吉他自动扒谱网页端: http://127.0.0.1:$Port" -ForegroundColor Green
Start-Process "http://127.0.0.1:$Port"
& $Py -m uvicorn web.server:app --host 127.0.0.1 --port $Port --app-dir $Root
