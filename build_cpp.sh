#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
needs_native_build=false
for library in build/liball_camera.so build/liball_yolo.so build/libhand_ort.so; do
  if [[ ! -f "$library" || build.sh -nt "$library" ]] ||
      find src/native -type f -newer "$library" -print -quit 2>/dev/null | grep -q .; then
    needs_native_build=true
    break
  fi
done
if "$needs_native_build"; then
  ./build.sh
fi
cmake -S cpp_app -B cpp_app/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_app/build -j2
ctest --test-dir cpp_app/build --output-on-failure
