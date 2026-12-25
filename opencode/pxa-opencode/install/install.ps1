# Install (or remove) PXA for OpenCode. Windows.
#   powershell -ExecutionPolicy Bypass -File install\install.ps1 [-Url http://host:7777] [-Dir <opencode config folder>] [-Remove]
# It changes nothing but its own folder <opencode config>\plugins\pxa, and says what it did.
# It never touches opencode.json, your logins, or any other plugin. It deletes nothing: old copies are moved aside.
# Built-in PowerShell commands, nothing to download. NOT YET RUN ON WINDOWS: it was checked by reading only.
param(
  [string]$Url = "",
  [string]$Dir = "",
  [switch]$Remove
)
Set-StrictMode -Version 2
$ErrorActionPreference = "Stop"

function Say([string]$text) { Write-Host $text }
function Fail([string]$text) { [Console]::Error.WriteLine($text); exit 1 }

try {
  # the plugin files sit one folder above install\
  $src = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path

  # the OpenCode config folder
  if ([string]::IsNullOrEmpty($Dir)) {
    if ($env:OPENCODE_CONFIG_DIR) { $Dir = $env:OPENCODE_CONFIG_DIR }
    elseif ($env:XDG_CONFIG_HOME) { $Dir = Join-Path $env:XDG_CONFIG_HOME "opencode" }
    elseif ($env:USERPROFILE) { $Dir = Join-Path (Join-Path $env:USERPROFILE ".config") "opencode" }
    else { Fail "I cannot tell where your OpenCode settings are. Run again with -Dir FOLDER." }
  }
  $Dir = $Dir.TrimEnd('\', '/')
  $target = Join-Path (Join-Path $Dir "plugins") "pxa"
  $stage = Join-Path $Dir "pxa-plugin.new"

  # a name that is not taken yet: path, path.2, path.3 ...
  function FreeName([string]$base) {
    $n = $base
    $i = 1
    while (Test-Path -LiteralPath $n) { $i++; $n = "$base.$i" }
    return $n
  }
  # move a folder out of the way (never deleted); returns the new place
  function Aside([string]$path) {
    $to = FreeName (Join-Path $Dir "pxa-plugin.old")
    Move-Item -LiteralPath $path -Destination $to
    return $to
  }

  # a folder named plugins\pxa that is not this plugin is never touched
  if (Test-Path -LiteralPath $target) {
    $own = $false
    $tomlPath = Join-Path $target "plugin.toml"
    if (Test-Path -LiteralPath $tomlPath) {
      $own = [bool](Select-String -LiteralPath $tomlPath -Pattern '^\s*id\s*=\s*"pxa"\s*$' -Quiet)
    }
    if (-not $own) { Fail "plugins\pxa belongs to something else, not touched. Nothing was changed." }
  }

  if ($Remove) {
    if (Test-Path -LiteralPath $target) {
      $moved = Aside $target
      Say "PXA for OpenCode is removed. The folder was moved to $moved."
      Say "Your OpenCode settings and logins were not touched. You can delete the moved folder yourself."
    } else {
      Say "PXA for OpenCode is not installed in $Dir. Nothing was changed."
    }
    exit 0
  }

  # the address, if one was given: just a plain http(s) address, never with a password in it
  if ($Url -ne "") {
    if ($Url -notmatch '^https?://') { Fail "The address must start with http:// or https://, like http://192.168.1.20:7777" }
    if ($Url.Contains("@")) { Fail "Put just the address in -Url, with no name or password in it." }
    if ($Url -notmatch '^https?://[A-Za-z0-9._~:/%+=\[\]-]+$') { Fail "That address has characters I cannot use. Use a plain address like http://192.168.1.20:7777" }
  }

  # everything we need must be here
  $missing = @()
  foreach ($f in @("server.js", "rpc.js", "tui.js", "plugin.toml", "package.json", "tui\menu.js", "tui\format.js")) {
    if (-not (Test-Path -LiteralPath (Join-Path $src $f) -PathType Leaf)) { $missing += $f }
  }
  if (-not (Test-Path -LiteralPath (Join-Path $src "lib") -PathType Container)) { $missing += "lib\" }
  if ($missing.Count -gt 0) { Fail ("These plugin files are missing next to the installer: " + ($missing -join " ") + ". Nothing was changed.") }

  Say "Installing PXA for OpenCode."
  Say "OpenCode settings folder: $Dir"

  # build the new copy next to the plugins folder (not inside it, so OpenCode never loads a half copy)
  New-Item -ItemType Directory -Force -Path (Join-Path $Dir "plugins") | Out-Null
  if (Test-Path -LiteralPath $stage) { Aside $stage | Out-Null }
  New-Item -ItemType Directory -Force -Path (Join-Path $stage "lib") | Out-Null
  New-Item -ItemType Directory -Force -Path (Join-Path $stage "tui") | Out-Null
  foreach ($f in @("server.js", "rpc.js", "tui.js", "plugin.toml", "package.json")) {
    Copy-Item -LiteralPath (Join-Path $src $f) -Destination (Join-Path $stage $f)
  }
  foreach ($f in Get-ChildItem -LiteralPath (Join-Path $src "lib") -File) {
    Copy-Item -LiteralPath $f.FullName -Destination (Join-Path (Join-Path $stage "lib") $f.Name)
  }
  foreach ($f in Get-ChildItem -LiteralPath (Join-Path $src "tui") -File) {
    Copy-Item -LiteralPath $f.FullName -Destination (Join-Path (Join-Path $stage "tui") $f.Name)
  }

  # the address: a new one wins, else keep the one of the copy that is being replaced
  $utf8 = New-Object System.Text.UTF8Encoding($false)   # no byte order mark: Node would not read it
  $oldSaved = Join-Path $target "pxa.json"
  if ($Url -ne "") {
    [System.IO.File]::WriteAllText((Join-Path $stage "pxa.json"), ('{"url":"' + $Url + '"}' + "`n"), $utf8)
  }

  # swap
  $moved = ""
  if (Test-Path -LiteralPath $target) {
    if (($Url -eq "") -and (Test-Path -LiteralPath $oldSaved)) {
      Copy-Item -LiteralPath $oldSaved -Destination (Join-Path $stage "pxa.json")
    }
    $moved = Aside $target
  }
  try {
    Move-Item -LiteralPath $stage -Destination $target
  } catch {
    if ($moved -ne "") { Move-Item -LiteralPath $moved -Destination $target }
    Fail "Could not put the new folder in place. The old copy is back."
  }

  Say "Copied the plugin to $target"
  if ($moved -ne "") { Say "The copy that was there before was moved to $moved (you can delete it)." }
  if (Test-Path -LiteralPath (Join-Path $target "pxa.json")) {
    Say "PXA address saved in $(Join-Path $target 'pxa.json') (just the address, no password)."
  } else {
    Say "No address given: it looks for PXA on this computer."
  }
  Say "Nothing else was changed: opencode.json and your logins were not touched."
  Say "To take it out again: run the installer again with -Remove (the README shows the line)."
  Say "PXA for OpenCode is installed. Start OpenCode and pick a PXA model. Type /pxa-help to see the commands."
} catch {
  [Console]::Error.WriteLine("Something went wrong: " + $_.Exception.Message + " Nothing more was changed.")
  exit 1
}
