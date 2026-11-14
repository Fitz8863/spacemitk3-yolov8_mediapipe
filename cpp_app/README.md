# C++ runtime internals

The supervisor execs eight workers: two camera sources and six model workers. Each model process loads exactly one native bridge. SpaceMIT's process-local affinity adapter therefore remains independent for each configured core group. Models warm up before either source starts, and active `/proc/<pid>/task` CPU times verify all six groups.

Each source owns one camera and VPU decoder. A three-slot POSIX shared frame pool contains NV12, BGR, preview and the shared YOLO tensor. The producer reserves a slot that is neither the latest slot nor leased, prepares it in place, then commits the sequence under a process-shared robust mutex. A shared futex generation wakes readers; readers borrow immutable input and release it after synchronous inference. Preview copies and inference results belong to each worker. The UI uses a one-result mailbox and cannot stall inference. Signal/window requests stop all children; exceptions produce nonzero exit codes and bounded shutdown.

MediaPipe uses the existing FP16 ONNX graphs, FP32 I/O and native OpenCV crop. C++ ports palm anchors, weighted NMS, association, tracking and landmark/world decoding. Two persistent X100 callers prepare both hand ROIs in parallel; each worker's EP stays on 11 or 15. The port preserves NumPy float32 rounding at crop/tracking boundaries. Diagnostic tensor/output capture exists only in `hand_probe` when observers are set, not in normal inference.

Build with `./build_cpp.sh` from the project root. `run_cpp.sh` never invokes Python. Python differential and lifecycle scripts in tests are development tools only. The original `run.sh` remains a separate fallback.

C++ entry options: `--config`, `--duration`, `--no-display`. Internal `--role`, `--control`, `--pool1`, `--pool2` options are supervisor/worker protocol, not standalone user interfaces.

Normal execution creates no output directory, CSV, JSON report, screenshots or periodic benchmark output. A tiny POSIX shared-memory control object replaces the old ready/start/stop files. The six windows retain actual inference/display counters for their FPS overlay; all displayed frames still come from completed model results. Per-stage timing is disabled in the live MediaPipe path. Explicitly invoked developer probes can still produce diagnostic artifacts; the Python fallback and historical audit tools are separate entry points.

Vendored nlohmann/json 3.11.3 is used under its MIT license in `third_party/nlohmann/`. All OpenCV/GStreamer/OpenCL/ORT/EP/SpeRT libraries remain dynamically linked on K3.
