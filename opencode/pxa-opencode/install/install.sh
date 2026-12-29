#!/bin/sh
# Install (or remove) PXA for OpenCode. Linux and Mac.
#   sh install.sh [--url http://host:7777] [--dir <opencode config folder>] [--remove]
# It changes nothing but its own folder <opencode config>/plugins/pxa, and says what it did.
# It never touches opencode.json, your logins, or any other plugin. It deletes nothing: old copies are moved aside.
# POSIX sh; uses just cp, mkdir, mv, printf and the shell's own commands.
set -eu

say() { printf '%s\n' "$*"; }
die() { printf '%s\n' "$*" >&2; exit 1; }

usage() {
  say "PXA for OpenCode installer"
  say "  sh install.sh                       install on this computer (PXA runs here)"
  say "  sh install.sh --url http://host:7777  PXA runs on another computer"
  say "  sh install.sh --dir FOLDER          use this OpenCode config folder"
  say "  sh install.sh --remove              take it out again"
}

url=""
dir=""
remove=0
while [ $# -gt 0 ]; do
  case $1 in
    --url) [ $# -ge 2 ] || die "--url needs an address, like --url http://192.168.1.20:7777"; url=$2; shift ;;
    --url=*) url=${1#--url=} ;;
    --dir) [ $# -ge 2 ] || die "--dir needs a folder"; dir=$2; shift ;;
    --dir=*) dir=${1#--dir=} ;;
    --remove) remove=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "I do not know '$1'." ;;
  esac
  shift
done

# where this script lives, and so where the plugin files are
case $0 in
  */*) here=${0%/*} ;;
  *) here=. ;;
esac
src=$(cd "$here/.." && pwd) || die "Could not find the plugin files next to this installer."

# the OpenCode config folder
if [ -z "$dir" ]; then
  if [ -n "${OPENCODE_CONFIG_DIR:-}" ]; then
    dir=$OPENCODE_CONFIG_DIR
  elif [ -n "${XDG_CONFIG_HOME:-}" ]; then
    dir=$XDG_CONFIG_HOME/opencode
  elif [ -n "${HOME:-}" ]; then
    dir=$HOME/.config/opencode
  else
    die "I cannot tell where your OpenCode settings are. Run again with --dir FOLDER."
  fi
fi
dir=${dir%/}
target=$dir/plugins/pxa
stage=$dir/pxa-plugin.new

# a name that is not taken yet: path, path.2, path.3 ...
free_name() {
  n=$1
  i=1
  while [ -e "$n" ] || [ -L "$n" ]; do
    i=$((i + 1))
    n=$1.$i
  done
  printf '%s' "$n"
}

# move a folder out of the way (never deleted); the new place is printed
aside() {
  to=$(free_name "$dir/pxa-plugin.old")
  mv "$1" "$to" || die "Could not move $1 aside. Nothing more was changed."
  printf '%s' "$to"
}

# a folder named plugins/pxa that is not this plugin is never touched
if [ -d "$target" ] || [ -L "$target" ]; then
  grep -q '^[[:space:]]*id[[:space:]]*=[[:space:]]*"pxa"[[:space:]]*$' "$target/plugin.toml" 2>/dev/null ||
    die "plugins/pxa belongs to something else, not touched. Nothing was changed."
fi

if [ "$remove" -eq 1 ]; then
  if [ -d "$target" ] || [ -L "$target" ]; then
    moved=$(aside "$target")
    say "PXA for OpenCode is removed. The folder was moved to $moved."
    say "Your OpenCode settings and logins were not touched. You can delete the moved folder yourself."
  else
    say "PXA for OpenCode is not installed in $dir. Nothing was changed."
  fi
  exit 0
fi

# the address, if one was given: just a plain http(s) address, never with a password in it
if [ -n "$url" ]; then
  case $url in
    http://*|https://*) ;;
    *) die "The address must start with http:// or https://, like http://192.168.1.20:7777" ;;
  esac
  case $url in
    *@*) die "Put just the address in --url, with no name or password in it." ;;
    *[!]A-Za-z0-9._~:/%+=[-]*) die "That address has characters I cannot use. Use a plain address like http://192.168.1.20:7777" ;;
  esac
fi

# everything we need must be here
missing=""
for f in server.js rpc.js tui.js plugin.toml package.json; do
  [ -f "$src/$f" ] || missing="$missing $f"
done
[ -d "$src/lib" ] || missing="$missing lib/"
[ -f "$src/tui/menu.js" ] || missing="$missing tui/menu.js"
[ -f "$src/tui/format.js" ] || missing="$missing tui/format.js"
[ -z "$missing" ] || die "These plugin files are missing next to the installer:$missing. Nothing was changed."

say "Installing PXA for OpenCode."
say "OpenCode settings folder: $dir"

# build the new copy next to the plugins folder (not inside it, so OpenCode never loads a half copy)
mkdir -p "$dir/plugins" || die "Could not make $dir/plugins. Nothing was changed."
if [ -e "$stage" ] || [ -L "$stage" ]; then
  aside "$stage" >/dev/null
fi
mkdir -p "$stage/lib" "$stage/tui" || die "Could not make the new folder. Nothing was changed."
for f in server.js rpc.js tui.js plugin.toml package.json; do
  cp "$src/$f" "$stage/$f" || die "Could not copy $f. Nothing was changed."
done
for f in "$src"/lib/*; do
  [ -f "$f" ] || continue
  cp "$f" "$stage/lib/" || die "Could not copy $f. Nothing was changed."
done
for f in "$src"/tui/*; do
  [ -f "$f" ] || continue
  cp "$f" "$stage/tui/" || die "Could not copy $f. Nothing was changed."
done

# the address: a new one wins, else keep the one of the copy that is being replaced
old_saved=""
[ -f "$target/pxa.json" ] && old_saved=$target/pxa.json
if [ -n "$url" ]; then
  printf '{"url":"%s"}\n' "$url" > "$stage/pxa.json" || die "Could not write the address. Nothing was changed."
fi

# swap
moved=""
if [ -d "$target" ] || [ -L "$target" ]; then
  if [ -z "$url" ] && [ -n "$old_saved" ]; then
    cp "$old_saved" "$stage/pxa.json" || die "Could not keep the saved address. Nothing was changed."
  fi
  moved=$(aside "$target")
fi
if ! mv "$stage" "$target"; then
  if [ -n "$moved" ]; then mv "$moved" "$target" || true; fi
  die "Could not put the new folder in place. The old copy is back."
fi

say "Copied the plugin to $target"
[ -z "$moved" ] || say "The copy that was there before was moved to $moved (you can delete it)."
if [ -f "$target/pxa.json" ]; then
  say "PXA address saved in $target/pxa.json (just the address, no password)."
else
  say "No address given: it looks for PXA on this computer."
fi
say "Nothing else was changed: opencode.json and your logins were not touched."
say "To take it out again: run the installer again with --remove (the README shows the line)."
say "PXA for OpenCode is installed. Start OpenCode and pick a PXA model. Type /pxa-help to see the commands."
