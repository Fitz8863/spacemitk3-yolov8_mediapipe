#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
experiment_root=$PWD
source_root=$(cd ../.. && pwd)

link_asset() {
  local target=$1 destination=$2
  if [[ -L $destination && $(readlink -- "$destination") == "$target" ]]; then
    return
  fi
  if [[ -e $destination || -L $destination ]]; then
    printf 'Existing asset differs; preserve it and inspect: %s\n' "$destination" >&2
    return 2
  fi
  ln -s -- "$target" "$destination"
}

mkdir -p build models/hand cpp_app/build
for library in libhand_ort.so liball_yolo.so liball_camera.so; do
  link_asset "$source_root/build/$library" "build/$library"
done
link_asset "$source_root/models/yolo" models/yolo
link_asset "$source_root/models/hand/hand_detector.onnx" models/hand/hand_detector.onnx
link_asset hand_landmarks_detector.c32.onnx models/hand/hand_landmarks_detector.onnx
link_asset hand_landmarks_detector_batch2.c32.onnx models/hand/hand_landmarks_detector_batch2.onnx
link_asset "$source_root/testdata" testdata
if [[ ! -e config.json ]]; then
  cp -- "$source_root/config.json" config.json
fi

# Compile the existing C++ application only. Never rebuild the validated native
# YOLO/camera libraries, install packages, or replace the default executable.
cmake -S "$source_root/cpp_app" -B "$experiment_root/cpp_app/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$experiment_root/cpp_app/build" --target all_cpp hand_probe runtime_tests control_tests -j2
