# 单摄像头三模型并发

在 K3 桌面终端运行：

```bash
cd ~/projects/kehu_11.9/All
./build.sh
./run.sh
```

程序只打开一次 `config.json` 中的摄像头（默认 C930e `/dev/video1`、1280×720、30 FPS），将同一来源画面分发给 YOLOv8n、YOLOv8s、MediaPipe。三个窗口各自显示已推理的最新结果，不互相等待；窗口显示的帧号可以不同。Q、Esc、关闭任一窗口或 Ctrl+C 会退出全部进程并释放摄像头。

固定 EP 分配：YOLOv8n 核8单线程，YOLOv8s 核9/10双线程，MediaPipe 核11单线程。启动预热时独立检查实际活跃核，不符合配置则停止。CPU采集、显示、调用线程使用X100核0～7。保留双手识别和每3帧补做掌检。

## 配置

只修改根目录 `config.json`，重启生效。模型路径相对本目录，模型和运行源码均在 `All` 内，运行不依赖原 `yolov8_test` 或 `mediapi_hand` 目录。

| 配置 | 含义 |
| --- | --- |
| `camera` | 设备、尺寸、相机FPS，以及解码器 `vpu` / `cpu` / `auto`；实际使用路径写入日志。 |
| `pipeline.prepare_fps` | 共享GPU前处理的最大准备频率；相机保持请求FPS，latest模式允许跳过旧帧。 |
| `pipeline.shared_slots` | 有界共享内存槽位；推理持有租约期间禁止覆盖。 |
| `display` | 三窗口显示、预览宽度和位置，仅影响预览，不改变模型640输入。 |
| 模型配置 | ONNX路径、阈值、类别、双手和跟踪；EP核必须保持固定分配。 |

## 结构与硬件

摄像头一次解码为NV12；OpenCL GPU一次完成YOLO颜色转换、缩放、letterbox及CHW打包，n/s共用该张量。MediaPipe使用同帧BGR和已验证的CPU原生裁剪；此前UMat GPU裁剪实测更慢且数值不一致，因此保留CPU。三个独立推理进程各有一个推理线程与一个桌面显示主线程。共享输入采用租约保护，显示结果采用单槽latest队列，画面与框/骨架来自同一帧。

C930e 的 MJPEG 带 DRI=0，当前 VPU 插件会将其误解为重启编码而返回黑帧。本项目仅在 VPU 输入前移除这个可选零值段，保留量化表、Huffman表、熵编码和时间戳；该处理不重新编码图像。已确认 `/dev/video0` 硬解占用及有效画面。CPU 与 VPU JPEG 输出存在小的解码/色彩差异，未声称逐位一致。首轮未处理 DRI 的黑帧测速已标记无效。

## 记录与验证

每次启动生成 `outputs/YYYYMMDD-HHMMSS-*`，保存实际配置、PID、每帧推理与显示CSV、相机后端、状态及退出码。预热后每60秒统计：`summary.json` 包含每路真实结果FPS、实际活跃EP核、延迟和双手画面分布；未显示的新结果不会重复计数；`.inference.csv` 另记实际推理，推理FPS和显示FPS分开统计。实时画面场景会影响MediaPipe耗时，空场景不能替代双手验收。

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
./run.sh --duration 90          # 有界验证后自动退出
./run.sh --no-display           # 仅测试无窗口吞吐
```

项目使用 `/usr` 配套 SpaceMIT EP 2.0.8 / ORT 1.24.2+spacemit.a2，应用内适配保持系统仲裁及指定核。原两个工程的源代码和配置不受本项目影响。

`models/manifest.json` 记录交付模型的 SHA256。原 YOLO INT8模型权重保持原文件；MediaPipe双手batch模型由原FP16模型仅改batch维度，权重相同且固定输入输出逐位校验通过。输入量化图改写实验因边界输入输出不同已拒绝，未接入运行。

本次验收条件与原始记录见 [VALIDATION.md](VALIDATION.md)。实时双手负载测试尚待现场配合，当前20FPS证据只覆盖已记录的实际相机场景。

现场双手验收使用 `python3 verify.py outputs/本次目录 --require-two-hands`。该模式要求60秒观察窗口内至少90%的显示结果检出双手，且三路显示FPS均达到20及EP核验证通过；默认模式只验证已观察场景，不能替代双手验收。
