#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -f build/liball_camera.so || ! -f build/liball_yolo.so || ! -f build/libhand_ort.so ]]; then
  ./build.sh
fi
cmake -S cpp_app -B cpp_app/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_app/build -j2
ctest --test-dir cpp_app/build --output-on-failure
