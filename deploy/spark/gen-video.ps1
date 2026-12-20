# 用本机 MiniMax H3 生成一段视频（ComfyUI 需在 127.0.0.1:8188 运行：计划任务 ComfyH3Headless）
# 例：powershell -File gen-video.ps1 -Prompt "……" -Seconds 5 -Ratio "9:16 竖屏" -Resolution "0.4 MP"
#     参考图：先放进 ComfyUI\input，再加 -Images a.png,b.png
param(
  [Parameter(Mandatory=$true)][string]$Prompt,
  [double]$Seconds = 5,
  [string]$Ratio = "9:16 竖屏",
  [string]$Resolution = "0.4 MP",
  [int]$Steps = 8,
  [string[]]$Images = @()
)
$ErrorActionPreference = "Stop"
$api = "http://127.0.0.1:8188"
$out = "$env:USERPROFILE\Desktop\comfyui\ComfyUI-aki-v3.2\ComfyUI\output"
try { Invoke-RestMethod "$api/system_stats" -TimeoutSec 3 | Out-Null } catch { schtasks /Run /TN ComfyH3Headless | Out-Null; Start-Sleep 40 }
# 视频模型约占 40 GB 统一内存，先让 Ollama 释放 27B（下次对话会自动重新加载）
try { Invoke-RestMethod -Method Post http://127.0.0.1:11434/api/generate -Body '{"model":"qwen3.8:27b","keep_alive":0}' -ContentType 'application/json' | Out-Null } catch {}
$media = @{ images = @($Images); videos = @(); audios = @() } | ConvertTo-Json -Compress
$body = @{ client_id = "gen-video"; prompt = @{ "1" = @{ class_type = "H3Simple"; inputs = @{
  prompt = $Prompt; seconds = $Seconds; resolution = $Resolution; ratio = $Ratio; steps = $Steps; media = $media } } } } | ConvertTo-Json -Depth 6
$id = (Invoke-RestMethod -Method Post "$api/prompt" -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))).prompt_id
$t0 = Get-Date; Write-Host "已提交 $id，生成中…"
while ($true) {
  Start-Sleep 10
  $h = (Invoke-RestMethod "$api/history/$id").$id
  if ($h) { break }
}
if ($h.status.status_str -ne "success") { $h.status.messages | ConvertTo-Json -Depth 6; exit 1 }
$f = Get-ChildItem "$out\H3_Simple" -Recurse -Filter *.mp4 | Where-Object { $_.LastWriteTime -ge $t0 } | Sort-Object LastWriteTime
$file = ($f | Where-Object Name -like "*-audio.mp4" | Select-Object -Last 1).FullName
if (-not $file) { $file = ($f | Select-Object -Last 1).FullName }
# 生成完把视频模型从内存里卸掉，给本地对话模型腾地方
try { Invoke-RestMethod -Method Post "$api/free" -ContentType "application/json" -Body '{"unload_models":true,"free_memory":true}' | Out-Null } catch {}
# 把 27B 重新加载回来，免得下一次语音对话要等 30 秒冷启动
try { Invoke-RestMethod -Method Post http://127.0.0.1:11434/api/generate -Body '{"model":"qwen3.8:27b","keep_alive":"24h"}' -ContentType "application/json" -TimeoutSec 120 | Out-Null } catch {}
Write-Host ("完成，用时 {0:N0} 秒" -f ((Get-Date) - $t0).TotalSeconds)
$file
