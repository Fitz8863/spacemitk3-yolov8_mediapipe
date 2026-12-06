# SpaceMIT K3 双路六模型演示

K3 C++ 程序从两路独立输入读取画面，每路运行 YOLOv8n、YOLOv8s 和 MediaPipe Hands。默认使用项目附带的 H.264 MP4 视频循环演示，也可切换为摄像头。

## 快速开始

首次在新设备从源码构建前，请先在运行 Bianbu 的 SpaceMIT K3 上安装构建依赖及配套运行环境。程序不会自动安装或替换系统组件。

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config \
  libopencv-dev \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-plugins-bad gstreamer1.0-tools \
  ocl-icd-opencl-dev opencl-headers \
  mpp spacemit-onnxruntime spacemit-runtime
```

依赖安装完成后再克隆、编译和运行项目。

`mpp` 提供 SpacemiT Media Process Platform 运行环境，GStreamer 的 `spacemitdec` 解码器依赖该运行库。`gstreamer1.0-tools` 提供 `gst-inspect-1.0`，可用于检查解码器插件是否已加载。

```bash
git clone https://github.com/Fitz8863/spacemitk3-yolov8_mediapipe.git
cd spacemitk3-yolov8_mediapipe
./build_cpp.sh
./run_cpp.sh
```

`build_cpp.sh` 构建原生库和 C++ 程序，并运行 CTest。修改 `config.json` 后无需重新编译。

```bash
./run_cpp.sh --config config.json --duration 80
./run_cpp.sh --config config.json --no-display
```

显示模式需要登录板端桌面。按 Ctrl+C、Q、Esc 或关闭任一窗口可退出。终端 FPS 表和窗口 HUD 使用同一组最近约一秒的完成帧样本。HUD 中 I 表示推理帧率，D 表示显示提交帧率。无显示运行会跳过窗口检查。

## 输入配置

根目录 `config.json` 是标准配置文件。`streams` 中每路可设为 `file` 或 `camera`，并填写实际的宽、高、帧率和解码器。视频路径支持相对配置文件目录、相对项目目录或绝对路径。

默认两路都循环播放 `demo/customer-demo.mp4`，视频为 1280×720、30 FPS、H.264。每路独立解码，按视频时间戳播放，不保证两路帧级同步。改用视频时，`source`、`width`、`height`、`fps` 应与媒体信息一致。MP4 输入支持 H.264 视频轨。

切换为两路摄像头时，在 `config.json` 的 `streams` 中使用类似配置，并按板端实际设备节点修改 `source`。

```json
[
  {"name":"camera", "type":"camera", "source":"/dev/video1", "width":1280, "height":720, "fps":30, "decoder":"vpu"},
  {"name":"camera2", "type":"camera", "source":"/dev/video3", "width":1920, "height":1080, "fps":30, "decoder":"vpu"}
]
```

`decoder` 可设为 `vpu`、`cpu` 或 `auto`。文件输入默认循环播放，设为 `"loop": false` 后，视频播完会正常结束整组演示。两路也可分别选择摄像头或视频。

## 模型路由与 EP 核绑定

每个输入各运行三种模型。程序启动时会检查实际 EP 工作线程的 CPU 活动。

| 输入 | 模型 | EP 核 |
|---|---|---:|
| `camera` | YOLOv8n | 8 |
| `camera` | YOLOv8s | 9、10 |
| `camera` | MediaPipe Hands | 11 |
| `camera2` | YOLOv8n | 12 |
| `camera2` | YOLOv8s | 13、14 |
| `camera2` | MediaPipe Hands | 15 |

调整输入设备或类型时，保留 `name` 和 `routes` 可继续使用上述模型路由。模型路径、置信度阈值、预览尺寸和窗口位置也在 `config.json` 中设置。MediaPipe 双手识别保持启用。

## 构建和目录

目标环境为 SpaceMIT K3 RISC-V 64 位系统。运行依赖板端的 OpenCV、GStreamer/VPU、OpenCL 和匹配的 SpaceMIT EP 运行库，不能直接复制到 x86 或缺少这些运行库的系统。

- `cpp_app/include`、`cpp_app/src` 和 `cpp_app/tests` 分别存放 C++ 接口、运行实现和 C++ 测试。
- `src` 存放 Python fallback 及原生桥接源码。`./run.sh` 是可选的 Python 运行入口，与 C++ 程序不能同时占用相机。
- `models` 存放运行模型及其来源和哈希清单。`demo` 存放默认演示视频。
- `./build_cpp.sh` 自动构建所需运行库、编译 C++ 程序并运行测试。测试也可单独运行 `ctest --test-dir cpp_app/build --output-on-failure`。

部署时需包含 `config.json`、`demo/`、`models/`、`build/*.so` 和 `cpp_app/build/all_cpp`，并在板端安装配套运行环境。

2026-12-01 的 K3 双摄六窗口测试中，MediaPipe 两路约为 18.43 FPS 和 17.62 FPS。实测结果会随输入画面和系统负载变化，六路并发未全部达到 20 FPS。
