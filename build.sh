#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p build
common=(-O3 -std=c++17 -shared -fPIC -I/usr/include -L/usr/lib -Wl,-rpath,/usr/lib -Wl,--disable-new-dtags)
g++ "${common[@]}" src/native/vendor_hand/ort_bridge.cpp src/native/vendor_hand/ep_affinity_adapter.cpp src/native/vendor_hand/ep_wait_adapter.cpp src/native/vendor_hand/preprocess.cpp $(pkg-config --cflags --libs opencv4) -lonnxruntime -lspacemit_ep -lspert -ldl -o build/libhand_ort.so.new
mv build/libhand_ort.so.new build/libhand_ort.so
g++ "${common[@]}" -ffast-math -Isrc/native/vendor_yolo src/native/yolo_bridge.cpp src/native/vendor_yolo/yolov8_detector.cpp src/native/vendor_yolo/ep_affinity_adapter.cpp src/native/vendor_yolo/ep_wait_adapter.cpp -lonnxruntime -lspacemit_ep -lspert -ldl -o build/liball_yolo.so.new
mv build/liball_yolo.so.new build/liball_yolo.so
g++ "${common[@]}" -Isrc/native/vendor_yolo src/native/camera_bridge.cpp src/native/file_bridge.cpp src/native/vendor_yolo/opencl_preprocess.cpp $(pkg-config --cflags --libs opencv4 gstreamer-1.0 gstreamer-video-1.0 gstreamer-app-1.0) -lOpenCL -lpthread -o build/liball_camera.so.new
mv build/liball_camera.so.new build/liball_camera.so
