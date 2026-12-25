# PXA for OpenCode: one-line installer for Windows (PowerShell 5.1 or newer, Windows 10 or newer).
#   irm https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.ps1 | iex
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.ps1))) -Url http://192.168.1.20:7777
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.ps1))) -Remove
# It downloads pxa-opencode.tar.gz from this same folder, checks its sha256 against pxa-opencode.tar.gz.sha256,
# unpacks it with the tar that comes with Windows into a new folder under your temp folder, and runs the installer inside it.
# That installer changes nothing but <opencode config>\plugins\pxa. Nothing is deleted.
param(
  [string]$Url = "",
  [string]$Dir = "",
  [switch]$Remove
)
Set-StrictMode -Version 2
$ErrorActionPreference = "Stop"

function Say([string]$text) { Write-Host $text }
function Fail([string]$text) { throw ("PXAFAIL:" + $text) }

try {
  $base = $env:PXA_OC_BASE
  if (-not $base) { $base = "https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode" }
  $base = $base.TrimEnd('/')
  try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch {}

  $tar = Get-Command tar.exe -ErrorAction SilentlyContinue
  if (-not $tar) { Fail "I need tar.exe, which comes with Windows 10 and newer. Nothing was installed." }

  $tmp = Join-Path ([IO.Path]::GetTempPath()) ("pxa-opencode-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
  New-Item -ItemType Directory -Path $tmp | Out-Null
  $arc = Join-Path $tmp "pxa-opencode.tar.gz"
  $sumFile = Join-Path $tmp "pxa-opencode.tar.gz.sha256"

  Say "Downloading PXA for OpenCode from $base"
  Invoke-WebRequest -UseBasicParsing -Uri "$base/pxa-opencode.tar.gz" -OutFile $arc
  Invoke-WebRequest -UseBasicParsing -Uri "$base/pxa-opencode.tar.gz.sha256" -OutFile $sumFile

  $want = ((Get-Content -LiteralPath $sumFile -TotalCount 1) -split '\s+')[0].ToLower()
  if ($want -notmatch '^[0-9a-f]{64}$') { Fail "The checksum file does not look right. Nothing was installed." }
  $have = (Get-FileHash -Algorithm SHA256 -LiteralPath $arc).Hash.ToLower()
  if ($want -ne $have) { Fail "The download does not match its checksum, so I did not use it. Nothing was installed. Try again in a few minutes." }
  Say "Checksum ok ($have)."

  $names = & $tar.Source -tzf $arc
  foreach ($n in $names) {
    if ($n -match '^/' -or $n -match '^[A-Za-z]:' -or $n -match '(^|[/\\])\.\.([/\\]|$)') { Fail "The archive has paths I do not trust. Nothing was installed." }
  }
  & $tar.Source -xzf $arc -C $tmp
  if ($LASTEXITCODE -ne 0) { Fail "Could not unpack the download. Nothing was installed." }
  $inner = Join-Path $tmp "pxa-opencode\install\install.ps1"
  if (-not (Test-Path -LiteralPath $inner -PathType Leaf)) { Fail "The download is missing its installer. Nothing was installed." }

  $args2 = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $inner)
  if ($Url -ne "") { $args2 += @("-Url", $Url) }
  if ($Dir -ne "") { $args2 += @("-Dir", $Dir) }
  if ($Remove) { $args2 += "-Remove" }
  $ps = (Get-Process -Id $PID).Path
  & $ps @args2
  $rc = $LASTEXITCODE
  Say "The downloaded copy is in $tmp (you can delete that folder)."
  if ($rc -ne 0) { $global:LASTEXITCODE = $rc }
} catch {
  $m = $_.Exception.Message
  if ($m.StartsWith("PXAFAIL:")) { [Console]::Error.WriteLine($m.Substring(8)) }
  else { [Console]::Error.WriteLine("Something went wrong: " + $m + " Nothing more was installed.") }
  $global:LASTEXITCODE = 1
}
