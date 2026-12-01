# SpaceMIT K3 双摄六模型识别

在 SpaceMIT K3 上运行两路摄像头：每路各运行 person/face YOLOv8n、YOLOv8s 和 MediaPipe 手部识别，共六个实时窗口。

## 快速开始

先在板端安装配套的 SpaceMIT EP/ORT/SpeRT 软件包（由项目方单独提供）。首次启动还需要板端 GCC、CMake、OpenCV、GStreamer 和 OpenCL 开发环境。程序不会自动安装或替换系统组件。

在 K3 的桌面终端执行：

    git clone https://github.com/Fitz8863/spacemitk3-yolov8_mediapipe.git
    cd spacemitk3-yolov8_mediapipe
    ./start.sh

首次运行会检查构建工具并编译项目；后续直接启动。此入口默认使用当前选定的 FP16 双手优化模型。运行时不需要 Python，也不写 CSV 或性能报告。

## 使用

- 正常退出：按 Ctrl+C、Q、Esc，或关闭任一窗口；程序会统一停止六个模型和两路采集。
- 没有桌面窗口时：运行 ./start.sh --no-display。
- 限时运行：运行 ./start.sh --duration 80。
- 摄像头、窗口布局和其他运行参数见 config.json；默认摄像头为 /dev/video1 和 /dev/video3。
- 显示模式需要先登录板端桌面。通过 SSH 启动时，使用已登录桌面用户并分配终端；也可以使用 --no-display。

如果启动提示缺少 EP 或开发依赖，请先安装项目方提供的适配板端系统的软件包，再重新运行。若摄像头被占用，请先退出正在使用它的程序。

## 修改配置

./start.sh 自动读取仓库根目录的 config.json。修改配置前先退出程序；保存后重新运行 ./start.sh，无需重新编译。

| 配置位置 | 常用参数 | 用途 |
|---|---|---|
| streams | source、width、height、fps、decoder | 摄像头设备路径、分辨率、输入帧率和解码器。按实际接线修改 /dev/video1、/dev/video3。 |
| display | enabled、preview_width、positions | 是否显示窗口、预览宽度和各窗口位置。 |
| yolov8n、yolov8s 及对应 _2 项 | model、conf、classes | YOLO 模型文件、置信度阈值和类别名称；换模型时类别名称要与模型输出对应。 |
| mediapi、mediapi_2 | models、detection_confidence、presence_confidence、tracking、recheck_interval | MediaPipe 模型目录、识别阈值和跟踪/重检设置。 |

修改摄像头时请改 streams 数组；顶层 camera 是历史遗留字段，当前 C++ 程序不读取。pipeline.prepare_fps 控制采集准备帧率，需不低于 target_fps 且不高于两路摄像头支持的帧率。routes、ep_affinity 和 intra_threads 是当前 K3 的固定资源分配，请保持默认值；max_hands 固定为 2。编辑 JSON 时保留双引号和逗号格式。

## 兼容性与性能说明

程序针对 K3 的 RISC-V 64 位系统构建，依赖板端的 OpenCV、GStreamer/VPU、OpenCL 和匹配的 SpaceMIT EP 运行环境；不能直接复制到 x86 或未安装配套运行库的系统。

2026-12-01 在本项目 K3 板的六窗口双手场景实测，MediaPipe 两路约为 18.43 FPS 和 17.62 FPS。数值会随场景和板端软件栈变化；这组结果不代表六路均稳定达到 20 FPS。

开发说明和详细对照记录见 CPP_RUNTIME.md、CPP_VALIDATION.md 及 experiments/fp16-block32/README.md。
