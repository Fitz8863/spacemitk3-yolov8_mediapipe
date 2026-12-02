# SpaceMIT K3 双路六模型识别

SpaceMIT K3 默认从两路独立输入循环播放随项目交付的一分钟视频，接上摄像头也可切换为现场演示。每路运行 person/face YOLOv8n、YOLOv8s 和 MediaPipe 手部识别，共六个窗口。

## 快速开始

先在板端安装配套的 SpaceMIT EP/ORT/SpeRT 软件包（由项目方单独提供）。首次编译还需要板端 GCC、CMake、OpenCV、GStreamer 和 OpenCL 开发环境。程序不会自动安装或替换系统组件。

在 K3 的桌面终端克隆仓库：

    git clone https://github.com/Fitz8863/spacemitk3-yolov8_mediapipe.git
    cd spacemitk3-yolov8_mediapipe

### 1. 编译

    ./build_cpp.sh

首次编译会构建运行所需的原生库和 C++ 程序，并运行 C++ 测试。更新源码后重新编译；只修改 config.json 不需要重新编译。

### 2. 运行

    ./run_cpp.sh

此命令读取仓库根目录的 `config.json`。两路各自打开 `demo/customer-demo.mp4`，可直接在无摄像头的 K3 上演示。终端每秒更新六路 FPS 表。窗口 HUD 的 I、D 分别对应同一轮表格的 INFER FPS、DISPLAY FPS。首个样本生成前 HUD 显示 --。按 Ctrl+C、Q、Esc 或关闭任一窗口即可退出。

限时或无桌面运行：

    ./run_cpp.sh --config config.json --duration 80
    ./run_cpp.sh --config config.json --no-display

显示模式需要先登录板端桌面。通过 SSH 启动时，使用已登录桌面用户并分配终端。程序运行不需要 Python，也不写 CSV 或性能报告。

如果编译或启动提示缺少 EP 或开发依赖，请先安装项目方提供的适配板端系统的软件包。若摄像头被占用，请先退出正在使用它的程序。

## 修改配置

在 `config.json` 的 `streams` 数组中选择两路输入。保存配置后重新运行即可。

| 配置位置 | 常用参数 | 用途 |
|---|---|---|
| streams | type、source、width、height、fps、decoder | 每路可独立选择 `file` 或 `camera`。填写输入的实际宽、高、帧率。 |
| display | enabled、preview_width、positions | 是否显示窗口、预览宽度和各窗口位置。 |
| yolov8n、yolov8s 及对应 _2 项 | model、conf、classes | YOLO 模型文件、置信度阈值和类别名称；换模型时类别名称要与模型输出对应。 |
| mediapi、mediapi_2 | models、detection_confidence、presence_confidence、tracking、recheck_interval | MediaPipe 模型目录、识别阈值和跟踪/重检设置。 |

**视频演示**支持含一条 H.264 视频轨的 MP4。样片为 1280×720、30 FPS。换片时同时更新 `source`、`width`、`height`、`fps`。相对路径先从配置文件所在目录查找，再从项目根目录查找，也可填绝对路径。文件按原始时间戳播放，两个输入可指向同一个文件，各自选择最新帧。`loop` 默认是 `true`。设为 `false` 时，该路播完会结束整组演示。

**切换回双摄像头**时，把 `streams` 的值换成下面的数组。请按板端实际设备节点填写 `source`。也可以只替换其中一路，组合使用摄像头和文件。

```json
[
  {"name":"camera", "type":"camera", "source":"/dev/video1", "width":1280, "height":720, "fps":30, "decoder":"vpu"},
  {"name":"camera2", "type":"camera", "source":"/dev/video3", "width":1920, "height":1080, "fps":30, "decoder":"vpu"}
]
```

两路摄像头分别使用独立设备。保留 `name` 及 `routes` 即可沿用现有六模型分配。解码可选 `vpu`、`cpu` 或 `auto`，其中 `auto` 在硬件解码启动失败时尝试软件解码。`pipeline.prepare_fps` 需介于 `target_fps` 与两路输入的最低帧率之间。C++ 从 `streams` 读取输入，顶层 `camera` 是历史字段。

## 兼容性与性能说明

程序针对 K3 的 RISC-V 64 位系统构建，依赖板端的 OpenCV、GStreamer/VPU、OpenCL 和匹配的 SpaceMIT EP 运行环境；不能直接复制到 x86 或未安装配套运行库的系统。

2026-12-01 在本项目 K3 板的六窗口双手场景实测，MediaPipe 两路约为 18.43 FPS 和 17.62 FPS。数值会随场景和板端软件栈变化；这组结果不代表六路均稳定达到 20 FPS。

开发说明和详细对照记录见 CPP_RUNTIME.md、CPP_VALIDATION.md 及 experiments/fp16-block32/README.md。
