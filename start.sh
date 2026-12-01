#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

usage() {
  cat <<'USAGE'
Usage: ./start.sh [--duration SECONDS] [--no-display]
First run builds the C++ runtime when needed, then starts the six-camera/model workers.
USAGE
}

if [[ $# -gt 0 ]] && [[ "$1" == "--help" || "$1" == "-h" ]]; then
  usage
  exit 0
fi

if [[ "$(uname -m)" != "riscv64" ]]; then
  echo "ERROR: this build targets the K3 riscv64 board." >&2
  exit 2
fi

revision=$(git rev-parse --verify HEAD 2>/dev/null || echo source-archive)
stamp=cpp_app/build/.customer-build-revision
built_revision=
if [[ -r "$stamp" ]]; then
  IFS= read -r built_revision < "$stamp" || true
fi

needs_build=0
for artifact in cpp_app/build/all_cpp build/liball_camera.so build/liball_yolo.so build/libhand_ort.so; do
  if [[ ! -s "$artifact" ]]; then
    needs_build=1
  fi
done
if [[ "$built_revision" != "$revision" ]]; then
  needs_build=1
fi

if [[ "$needs_build" -eq 1 ]]; then
  for command in cmake g++ pkg-config ldconfig; do
    if ! command -v "$command" >/dev/null 2>&1; then
      echo "ERROR: missing build tool: $command" >&2
      exit 2
    fi
  done
  if ! pkg-config --exists opencv4 gstreamer-1.0 gstreamer-video-1.0 gstreamer-app-1.0; then
    echo "ERROR: install the K3 OpenCV and GStreamer development packages before building." >&2
    exit 2
  fi
  for header in /usr/include/onnxruntime_cxx_api.h /usr/include/CL/cl.h; do
    if [[ ! -r "$header" ]]; then
      echo "ERROR: missing $header; install the matching K3 EP/OpenCL development package." >&2
      exit 2
    fi
  done
  runtime_libraries=$(ldconfig -p 2>/dev/null || true)
  for library in libonnxruntime.so libspacemit_ep.so libspert.so libOpenCL.so; do
    if ! grep -Fq "$library" <<< "$runtime_libraries"; then
      echo "ERROR: missing $library; install the matching K3 runtime package." >&2
      exit 2
    fi
  done
  echo "Building the K3 runtime for revision $revision..."
  ./build_cpp.sh
  mkdir -p cpp_app/build
  printf '%s\n' "$revision" > "$stamp"
fi

exec ./run_cpp.sh --config config.json "$@"
