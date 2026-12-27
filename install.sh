#!/usr/bin/env bash
# PXA one-command installer (Pascal 6.0/6.1 and Volta 7.0 GPUs; Turing, Ampere and Ada as best effort; Linux x86_64).
#   curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/install.sh | bash
#   ... | bash -s -- --docker          pull the container image instead
#   ... | bash -s -- --dir /opt/pxa    install somewhere else (default ~/.local/share/pxa)
#   ... | bash -s -- --version v6.0.1
# As root on a systemd host the Mem Boost service is installed too (not in a container); undo it with <dir>/current/pxa-memboostd uninstall.
set -euo pipefail

REPO=poisonxa16/pxa
DIR="${HOME}/.local/share/pxa"
MODE=tarball
VERSION=latest
while [ $# -gt 0 ]; do
  case "$1" in
    --docker) MODE=docker ;;
    --dir) DIR="${2:?--dir needs a path}"; shift ;;
    --version) VERSION="${2:?--version needs a tag}"; shift ;;
    -h|--help) sed -n '2,6p' "$0" 2>/dev/null | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

die() { echo "$*" >&2; exit 1; }

# --- pxa-memboost-service begin (the test extracts this block) ---
# The Mem Boost service (pxa-memboostd): as root on a systemd host that is not a container, run the release's own
# `pxa-memboostd install --uid <user>` once; every other case prints the exact command and goes on. It never fails the install,
# and cards stay at stock until Mem Boost is selected in PXA Control. Undo: <path>/pxa-memboostd uninstall (see docs/OPS.md).
# LXC ONLY when /run/systemd/container reads exactly "lxc", or `systemd-detect-virt --container` prints exactly "lxc"
# (fixed argv, 2 s, a missing program or an error is no answer). Never a substring of anything; /proc/*/environ is never read.
svc_first_line() { local l=""; [ -r "$1" ] && IFS= read -r l < "$1" 2>/dev/null || true; printf '%s' "$l"; }
svc_container() {   # prints docker|lxc, or nothing for no container
  local r="$1" prog="${2:-}" line cg
  { [ -e "$r/.dockerenv" ] || [ -e "$r/run/.containerenv" ]; } && { echo docker; return; }
  [ "$(svc_first_line "$r/run/systemd/container")" = lxc ] && { echo lxc; return; }
  if [ -z "$prog" ] && [ -z "$r" ]; then
    for prog in /usr/bin/systemd-detect-virt /bin/systemd-detect-virt; do [ -x "$prog" ] && break; prog=""; done
  fi
  if [ -n "$prog" ] && [ -x "$prog" ]; then
    line=$(timeout 2 env -i "$prog" --container 2>/dev/null </dev/null) || line=""
    [ "$line" = lxc ] && { echo lxc; return; }
  fi
  if [ -r "$r/proc/1/cgroup" ]; then
    cg=$(head -c 4096 "$r/proc/1/cgroup" 2>/dev/null || true)
    case "$cg" in *docker*|*containerd*|*kubepods*|*libpod*) echo docker; return ;; esac
  fi
}
svc_user() {   # $1 install dir, $2 root prefix; prints the uid, or nothing when unknown. Never defaults to 0.
  local d="$1" r="$2" u cfg co io
  for u in "${SUDO_UID:-}" "${PKEXEC_UID:-}"; do
    case "$u" in ''|*[!0-9]*|0) ;; *) echo "$u"; return ;; esac
  done
  if [ -n "${XDG_CONFIG_HOME:-}" ]; then cfg="$r$XDG_CONFIG_HOME/pxa"
  elif [ -n "${HOME:-}" ]; then cfg="$r$HOME/.config/pxa"
  else return 0; fi
  co=$(stat -c %u "$cfg" 2>/dev/null || { [ -n "${HOME:-}" ] && stat -c %u "$r$HOME" 2>/dev/null; } || true)
  io=$(stat -c %u "$r$d" 2>/dev/null || true)
  if [ "$co" = 0 ] && [ "$io" = 0 ]; then echo 0; return; fi   # PXA lives under root: the explicit --uid 0
  case "$co" in ''|*[!0-9]*|0) ;; *) echo "$co" ;; esac
}
memboost_service() {   # $1 install dir; $2 root prefix (tests only); $3 systemd-detect-virt program (tests only)
  local d="$1" r="${2:-}" bin="$1/current/pxa-memboostd" ck u
  [ -x "$r$bin" ] || return 0                        # a release without the service
  [ -d "$r/run/systemd/system" ] || return 0         # no systemd: the engine starts the helper itself
  # already installed with these very files: nothing to do (a second run changes nothing)
  if [ -e "$r/etc/systemd/system/pxa-memboost.service" ] && cmp -s "$r/usr/local/libexec/pxa/pxa-memboostd" "$r$bin" 2>/dev/null; then
    echo "Mem Boost service: already installed"; return 0
  fi
  ck=$(svc_container "$r" "${3:-}")
  if [ -n "$ck" ]; then
    echo "Mem Boost service: not installed here (this is a container; run PXA on the machine that owns the cards, then: sudo '$bin' install)"
    return 0
  fi
  if [ "$(id -u)" != 0 ]; then
    echo "Mem Boost service: not installed. Run once: sudo '$bin' install"
    # ONE optional question, only when this runs in a terminal (stdout and stderr are a tty and /dev/tty opens); No otherwise.
    if [ -z "$r" ] && [ -t 1 ] && [ -t 2 ] && command -v sudo >/dev/null 2>&1 && { : </dev/tty; } 2>/dev/null; then
      local ans=""
      printf 'Set up Mem Boost now? (asks for your admin password once) [y/N] ' >/dev/tty
      IFS= read -r ans </dev/tty || ans=""
      case "$ans" in
        y|Y|yes|YES|Yes)
          sudo "$bin" install || echo "Mem Boost service: the install did not finish. Run once: sudo '$bin' install" ;;
      esac
    fi
    return 0
  fi
  u=$(svc_user "$d" "$r")
  if [ -z "$u" ]; then
    echo "Mem Boost service: could not tell which user runs PXA. Run once: '$bin' install --uid <the user who runs PXA>"
    return 0
  fi
  "$r$bin" install --uid "$u" || echo "Mem Boost service: the install did not finish. Run once: '$bin' install --uid $u"
  return 0
}
# --- pxa-memboost-service end ---

# 1. platform checks
[ "$(uname -m)" = x86_64 ] || die "PXA ships Linux x86_64 binaries only."
command -v curl >/dev/null || die "curl is required."
# tar and sha256sum are needed to check and unpack the engine. Stop here, before any download.
if [ "$MODE" = tarball ]; then
  command -v tar >/dev/null || die "tar is required."
  command -v sha256sum >/dev/null || die "sha256sum is required."
fi

glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null || true); glibc=${glibc##* }   # no awk: a bare openSUSE has none
gl_major=${glibc%%.*}; gl_minor=${glibc#*.}; gl_minor=${gl_minor%%.*}
glibc_at_least() { [ "${gl_major:-0}" -gt "$1" ] || { [ "${gl_major:-0}" -eq "$1" ] && [ "${gl_minor:-0}" -ge "$2" ]; }; }
if [ "$MODE" = tarball ]; then
  glibc_at_least 2 35 || die "PXA needs glibc 2.35 or newer (Ubuntu 22.04+, Debian 12+, Fedora 36+, RHEL 10+); this PC has ${glibc:-unknown}. On an older system, RHEL, Rocky and Alma Linux 9 too, use the Docker image: https://github.com/poisonxa16/pxa/blob/main/docs/INSTALL.md"
fi

# 2. GPU check: the release builds carry native code for compute capability 6.0, 6.1, 7.0, 7.5, 8.0, 8.6
#    and 8.9 (P100, GTX 10xx/P40, V100; T4/RTX 20xx/GTX 16xx, A100/RTX 30xx and RTX 40xx as best effort)
if ! command -v nvidia-smi >/dev/null; then
  if [ "$MODE" = docker ]; then
    echo "install.sh: warning: nvidia-smi was not found on this computer. The Docker image will still be pulled. The container needs the NVIDIA driver." >&2
  else
    die "nvidia-smi not found: install the NVIDIA driver first."
  fi
else
  # Read whatever nvidia-smi printed, even when it ends with an error (one card failed, driver mismatch).
  caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '[:blank:]' | sort -u | paste -sd' ' || true)
  [ -n "$caps" ] || die "nvidia-smi reported no GPUs."
  newer=0
  for c in $caps; do
    case "$c" in
      6.0|6.1|7.0) ;;
      7.5|8.6|8.9) echo "install.sh: note: compute capability $c runs as best effort (native code is in the build; PXA is tuned and measured on P100 and V100). On an RTX 20, 30 or 40 card, a usual GGUF of Qwen4 35B can use the RTX engine (see docs/RTX.md); GTX 16 cards are unchanged." >&2 ;;
      8.0) echo "install.sh: note: compute capability $c runs as best effort (native code is in the build; PXA is tuned and measured on P100 and V100)." >&2 ;;
      *) echo "install.sh: warning: PXA has native code for compute capability 6.0, 6.1, 7.0, 7.5, 8.0, 8.6 and 8.9; this host also has compute capability $c." >&2
         echo "install.sh: installing anyway. Point PXA at the supported cards (pxa --gpus, or CUDA_VISIBLE_DEVICES=<their numbers>)." >&2
         newer=1 ;;
    esac
  done
  [ "$newer" = 0 ] || printf '%s\n' "$caps" | grep -qE '6\.0|6\.1|7\.0|7\.5|8\.0|8\.6|8\.9' || die "PXA has native code for compute capability 6.0, 6.1, 7.0, 7.5, 8.0, 8.6 and 8.9; this host reports only: $caps"
fi

# 3. resolve the release
if [ "$VERSION" = latest ]; then api="https://api.github.com/repos/$REPO/releases/latest"
else api="https://api.github.com/repos/$REPO/releases/tags/$VERSION"; fi
rel=$(curl -fsSL "$api") || die "Could not read the PXA release ($VERSION)."
tag=$(printf '%s\n' "$rel" | grep '"tag_name"' | cut -d'"' -f4 | sed -n 1p)
[ -n "$tag" ] || die "Could not resolve the PXA release tag."

if [ "$MODE" = docker ]; then
  command -v docker >/dev/null || die "docker not found."
  docker pull "ghcr.io/$REPO:$tag"
  echo "Pulled ghcr.io/$REPO:$tag"
  echo "Start it (PXA Control, then open http://localhost:7777):"
  echo "  docker run -d --name pxa-6 --cap-add SYS_NICE --gpus '\"device=0\"' --shm-size=1g -p 127.0.0.1:7777:7777 -p 8080:8080 -v /path/to/models:/models -v pxa-data:/pxa-data -v pxa-encode:/work/.local/share/pxa ghcr.io/$REPO:$tag gui"
  echo "Updating a container you already have? First read: https://github.com/$REPO/blob/main/docs/INSTALL.md"
  exit 0
fi

# 4. pick the engine tarball (never the libggml-pxqn-* library assets)
urls=$(printf '%s\n' "$rel" | grep '"browser_download_url"' | cut -d'"' -f4 \
  | grep -E '/pxa-v[^/]*linux-x86_64[^/]*\.tar\.gz$' || true)
[ -n "$urls" ] || die "No engine tarball (pxa-v*-linux-x86_64*.tar.gz) in release $tag."
u22=$(printf '%s\n' "$urls" | grep -- '-ubuntu22\.04\.tar\.gz$' | sed -n 1p || true)
u24=$(printf '%s\n' "$urls" | grep -v -- '-ubuntu22\.04\.tar\.gz$' | sed -n 1p || true)
# The main tarball is built on Ubuntu 22.04 (glibc 2.35 hosts and newer, checked in step 1). A release
# that also carries a -ubuntu22.04 tarball gets that one on hosts below glibc 2.38.
if glibc_at_least 2 38; then url=${u24:-$u22}; else url=${u22:-$u24}; fi
[ -n "${url:-}" ] || die "No engine tarball for this host in release $tag."

# 5. download, verify, unpack
mkdir -p "$DIR" && cd "$DIR"
tgz=$(basename "$url")
curl -fL --retry 3 -o "$tgz" "$url" || { rm -f "$tgz"; die "The download stopped. Nothing was switched. Run this again."; }
curl -fL --retry 3 -o "$tgz.sha256" "$url.sha256" || { rm -f "$tgz" "$tgz.sha256"; die "The checksum download stopped. Nothing was switched."; }
sha256sum -c "$tgz.sha256" || die "Checksum mismatch for $tgz; not installing."
top=$(tar tzf "$tgz" | sed -n 1p | cut -d/ -f1)
tar xzf "$tgz" || die "The package could not be unpacked (is the disk full?). Nothing was switched."
[ -e "$top/pxa" ] || die "The package has no pxa program. Nothing was switched."
# A real folder named current is not a link. ln -sfn would put the new tree inside it.
if [ -d current ] && [ ! -L current ]; then
  aside="current.old-$(date +%Y%m%d-%H%M%S)"
  mv current "$aside"
  echo "Moved the old folder '$DIR/current' aside to '$DIR/$aside'."
fi
ln -sfn "$top" current
if [ ! -e "$DIR/current/pxa" ]; then die "'$DIR/current/pxa' is not there. PXA was not installed."; fi
echo "PXA $top installed in '$DIR'"
echo "Start PXA Control (pick cards + model, press Start): '$DIR/current/pxa'"
memboost_service "$DIR" || true
echo "Serve a GGUF with: '$DIR/current/run-server.sh' -m /path/to/model.gguf -ngl 99 -c 8192"
