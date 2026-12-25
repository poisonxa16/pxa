#!/bin/sh
# PXA for OpenCode: one-line installer for Linux and Mac.
#   curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.sh | sh
#   ... | sh -s -- --url http://192.168.1.20:7777     (PXA runs on another computer)
#   ... | sh -s -- --remove                           (take it out again)
# It downloads pxa-opencode.tar.gz from this same folder, checks its sha256 against pxa-opencode.tar.gz.sha256,
# unpacks it into a new folder under your temp folder, and runs the installer inside it with your options.
# That installer changes nothing but <opencode config>/plugins/pxa. Nothing is deleted.
set -eu

say() { printf '%s\n' "$*"; }
die() { printf '%s\n' "$*" >&2; exit 1; }

base=${PXA_OC_BASE:-https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode}
base=${base%/}

fetch() { # fetch URL FILE
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$1" -o "$2"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$2" "$1"
  else
    die "I need curl or wget to download the plugin. Install one of them and run this line again."
  fi
}

sum_of() { # sum_of FILE
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "$1" | sed 's/^.*= *//'
  else
    die "I need sha256sum, shasum or openssl to check the download. Nothing was installed."
  fi
}

command -v tar >/dev/null 2>&1 || die "I need tar to unpack the plugin. Nothing was installed."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/pxa-opencode.XXXXXX") || die "Could not make a temp folder. Nothing was installed."

say "Downloading PXA for OpenCode from $base"
fetch "$base/pxa-opencode.tar.gz" "$tmp/pxa-opencode.tar.gz" || die "The download failed. Nothing was installed."
fetch "$base/pxa-opencode.tar.gz.sha256" "$tmp/pxa-opencode.tar.gz.sha256" || die "The checksum download failed. Nothing was installed."

want=$(cut -d' ' -f1 "$tmp/pxa-opencode.tar.gz.sha256" | head -n 1 | tr 'A-F' 'a-f')
have=$(sum_of "$tmp/pxa-opencode.tar.gz" | tr 'A-F' 'a-f')
case $want in
  *[!0-9a-f]*|"") die "The checksum file does not look right. Nothing was installed." ;;
esac
[ "${#want}" -eq 64 ] || die "The checksum file does not look right. Nothing was installed."
[ "$want" = "$have" ] || die "The download does not match its checksum, so I did not use it. Nothing was installed. Try again in a few minutes."
say "Checksum ok ($have)."

if tar -tzf "$tmp/pxa-opencode.tar.gz" | grep -qE '^/|(^|/)\.\.(/|$)'; then
  die "The archive has paths I do not trust. Nothing was installed."
fi
tar -xzf "$tmp/pxa-opencode.tar.gz" -C "$tmp" || die "Could not unpack the download. Nothing was installed."
[ -f "$tmp/pxa-opencode/install/install.sh" ] || die "The download is missing its installer. Nothing was installed."

rc=0
sh "$tmp/pxa-opencode/install/install.sh" "$@" || rc=$?
say "The downloaded copy is in $tmp (you can delete that folder)."
exit "$rc"
