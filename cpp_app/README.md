# C++ runtime internals

The supervisor starts two input workers and six model workers. Each model process loads exactly one native bridge. SpaceMIT's process-local affinity adapter therefore remains independent for each configured core group. Models warm up before either source starts, and active `/proc/<pid>/task` CPU times verify all six groups.

Each source owns a V4L2 camera or an independent H.264 MP4 reader. The default readers loop the bundled clip. Each reader checks the configured dimensions and FPS against the file before publishing frames. A three-slot POSIX shared frame pool contains NV12, BGR, preview and the shared YOLO tensor. The producer reserves a slot that is neither the latest slot nor leased, prepares it in place, then commits the sequence under a process-shared robust mutex. A shared futex generation wakes readers; readers borrow immutable input and release it after synchronous inference. Preview copies and inference results belong to each worker. The UI uses a one-result mailbox and cannot stall inference. Signal/window requests stop all children; exceptions produce nonzero exit codes and bounded shutdown.

MediaPipe uses the existing FP16 ONNX graphs, FP32 I/O and native OpenCV crop. C++ ports palm anchors, weighted NMS, association, tracking and landmark/world decoding. Two persistent X100 callers prepare both hand ROIs in parallel; each worker's EP stays on 11 or 15. The port preserves NumPy float32 rounding at crop/tracking boundaries. Diagnostic tensor/output capture exists only in `hand_probe` when observers are set, not in normal inference.

Build with `./build_cpp.sh` from the project root. `run_cpp.sh` never invokes Python. Python differential and lifecycle scripts in tests are development tools only. The original `run.sh` remains a separate fallback.

C++ entry options: `--config`, `--duration`, `--no-display`. Internal `--role`, `--control`, `--pool1`, `--pool2` options are supervisor/worker protocol, not standalone user interfaces.

Normal execution creates no output directory, CSV, JSON report, screenshots or periodic benchmark output. A tiny POSIX shared-memory control object replaces the old ready/start/stop files. The HUD and terminal table use the same shared sample: completed inference/display counts over the latest roughly one-second interval. The HUD shows `--` until the first sample is available; all displayed frames still come from completed model results. Per-stage timing is disabled in the live MediaPipe path. Explicitly invoked developer probes can still produce diagnostic artifacts; the Python fallback and historical audit tools are separate entry points.

After both inputs and all six models are ready, the supervisor samples completed frame sequences once a second. A stage with no progress for eight seconds is reported as `STALL` with its route and last sequence. Capture is checked first; inference and display are checked only if a newer upstream result is available. A frame with zero detections still counts. Headless runs skip the display check. A stall exits the group with a nonzero status; the launcher does not restart automatically.

For a K3 fault-injection build, use `cmake --build cpp_app/build --target fault_check`. On the board desktop, run that binary with the same display and library environment as `run_cpp.sh` and set `P0_TEST_STALL=capture`, `inference` or `display`. The selected thread stops advancing after the first 50 source sequences. The production binary does not contain this hook.

Vendored nlohmann/json 3.11.3 is used under its MIT license in `third_party/nlohmann/`. All OpenCV/GStreamer/OpenCL/ORT/EP/SpeRT libraries remain dynamically linked on K3.
