#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ORC_CODE=backup
export LD_LIBRARY_PATH="$PWD/build:/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Backend adapters are selected independently by each exec'ed model worker.
unset LD_PRELOAD
if [[ ! -x cpp_app/build/all_cpp ]]; then
  echo 'Build first: ./build_cpp.sh' >&2
  exit 2
fi

# SSH does not inherit the board desktop's display and authentication settings.
# Reuse an accessible display, or discover this user's local X server. Never
# copy another user's cookie or change the X server's access control.
prepare_display() {
  local desktop_uid desktop_pid candidate_display candidate_auth index
  local -a server_args display_probe
  desktop_uid=$(id -u)
  if [[ -z ${XDG_RUNTIME_DIR:-} && -O /run/user/$desktop_uid ]]; then
    export XDG_RUNTIME_DIR="/run/user/$desktop_uid"
  fi
  if command -v xset >/dev/null 2>&1; then
    display_probe=(xset q)
  elif command -v xdpyinfo >/dev/null 2>&1; then
    display_probe=(xdpyinfo)
  else
    echo 'DISPLAY_SETUP: xset or xdpyinfo is required to check desktop access.' >&2
    return 1
  fi

  candidate_display=${DISPLAY:-}
  candidate_auth=${XAUTHORITY:-$HOME/.Xauthority}
  if [[ -n $candidate_display ]] &&
      DISPLAY="$candidate_display" XAUTHORITY="$candidate_auth" \
        timeout 3s "${display_probe[@]}" >/dev/null 2>&1; then
    export XAUTHORITY="$candidate_auth" QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
    return 0
  fi

  while IFS= read -r desktop_pid; do
    [[ -r /proc/$desktop_pid/cmdline ]] || continue
    mapfile -d '' -t server_args < "/proc/$desktop_pid/cmdline" || continue
    candidate_display=
    candidate_auth=$HOME/.Xauthority
    for ((index=1; index<${#server_args[@]}; index++)); do
      if [[ ${server_args[index]} =~ ^:[0-9]+(\.[0-9]+)?$ ]]; then
        candidate_display=${server_args[index]}
      elif [[ ${server_args[index]} == -auth ]] && ((index+1<${#server_args[@]})); then
        candidate_auth=${server_args[index+1]}
      fi
    done
    [[ -n $candidate_display ]] || continue
    if DISPLAY="$candidate_display" XAUTHORITY="$candidate_auth" \
        timeout 3s "${display_probe[@]}" >/dev/null 2>&1; then
      export DISPLAY="$candidate_display" XAUTHORITY="$candidate_auth"
      export QT_QPA_PLATFORM=xcb
      echo "DISPLAY_SETUP: using board desktop $DISPLAY (uid=$desktop_uid)." >&2
      return 0
    fi
  done < <(pgrep -u "$desktop_uid" -x 'Xwayland|Xorg' || true)

  # Let the C++ configuration check reject display-enabled runs before any
  # workers start. A config with display.enabled=false can still run normally.
  unset DISPLAY XAUTHORITY WAYLAND_DISPLAY
  echo "DISPLAY_SETUP: no accessible desktop for $(id -un). Log in on the board first; use --no-display for inference without windows." >&2
  return 1
}

needs_display=true
for argument in "$@"; do
  case "$argument" in
    --no-display|--help) needs_display=false ;;
  esac
done
if $needs_display; then
  prepare_display || true
fi
exec cpp_app/build/all_cpp "$@"
