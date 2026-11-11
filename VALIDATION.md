# All 单摄像头三模型验证记录（2026-11-11）

`All/run.sh` 读取 `config.json`，仅一个采集进程打开 C930e `/dev/video1`，分发同源最新帧至三模型，并显示三个桌面窗口。原 yolov8_test / mediapi_hand 未修改。当前主程序与四个子进程保留运行，详细PID见本报告引用的 run.json；后续状态需现查。

## 已验证

- 用户选择独立实时显示：模型各自消费最新帧，不等待其他模型。显示框/骨架与其所显示的帧匹配，窗口可显示不同帧号；序号严格增加，未重复计帧。
- 相机请求 1280×720 MJPEG/30，应用以22FPS准备共享帧。VPU一次解码；OpenCL GPU一次完成YOLO色彩转换、缩放、letterbox及CHW张量，n/s共享。BGR、张量槽位由租约保护，推理期间不覆盖。最新帧替换属于用户同意的实时策略。
- 实测只有采集进程持有 `/dev/video1`；同进程也持有 `/dev/video0`（VPU），动态映射记录包含 MPP/Linlon/OpenCL。模型EP线程实际CPU时间增量分别仅在8、9/10、11；不是仅核对配置字符串。
- 图像有效性：已检查真实桌面截图和首帧图像，均为摄像头实际场景；已排除早期VPU黑帧尝试。
- 完整build.sh重建成功；63项Python回归测试通过。JPEG头兼容8项、GPU目标缓冲张量逐位对照、RVV扫描54项及完整后处理逐位对照均通过。

## 60秒桌面显示结果

以下为三路同时运行、含显示的独立结果吞吐。来自 `outputs/20261111-215339-176811/summary.json`，该文件会被后续60秒窗口更新；本报告保留写入时数值。分开记录显示FPS和实际推理FPS，不用视频标称FPS代替。

| 模型 | 实际EP核 | 显示FPS | 推理FPS | 显示帧数 |
| --- | --- | ---: | ---: | ---: |
| yolov8n | 8 | 20.069 | 20.069 | 1206 |
| yolov8s | 9,10 | 20.802 | 20.802 | 1250 |
| mediapi | 11 | 22.000 | 22.000 | 1322 |

摄像头只在采集进程打开：`single_camera_owner_verified=true`。实际硬件/设备/库路径见 summary 的 runtime_evidence。该轮 `all_20fps=true`，v8n余量较小，不能据此承诺任意输入场景均稳定大于20。

## 必须保留的限制

本轮MediaPipe 60秒窗口没有手（0手1321帧），**尚未完成真人双手场景的端到端20FPS验收**。功能配置仍为双手、原FP16权重、同帧batch2、EP11，且保留每3帧补做掌检。已发起现场配合请求，待实际画面出现双手后继续记录，不把空场景FPS当双手负载性能。

`outputs/two-hands-check.json` 是历史相机画面固定图像诊断，实际分布为100帧1手、0帧2手；它只能证明阳性单手路径，不能作为双手验证。此前中间进度文字曾误写该固定图检测到双手，本记录予以纠正。

## 硬件和数值说明

C930e的JPEG带可选DRI=0段。安装的VPU插件在该段存在时返回黑帧；现在只在VPU入口删除这六字节头段，保留原熵流/量化/Huffman和GstBuffer时间元数据。删除前后CPU解码像素一致，CPU/VPU JPEG解码结果有小差异（离线MAE约0.883/255），不声称两种解码逐位一致。证据 `outputs/vpu-jpeg-audit/RESULTS.md`。

MediaPipe裁剪保持CPU原生实现：已测UMat GPU方案更慢且数值不同，未接入。YOLO输入INT8图接口实验存在边界输出差异，也未接入；交付的两个YOLO模型与原文件SHA256一致。GPU直接读入共享目标、后处理工作区复用及RVV寄存器扫描均不改变已测输出。

## 使用和证据

```bash
cd ~/projects/kehu_11.9/All
./run.sh
# 验证一轮结果
python3 verify.py outputs/20261111-215339-176811
```

当前程序已运行，勿重复启动争用相机。Q/Esc/关闭任一窗口/Ctrl+C统一停止。再次启动前等待上次退出；退出码和摄像头释放已在多轮有界运行验证。

- `outputs/20261111-214707-355527/`：完整重建后有界100秒运行，60秒显示FPS为20.065/20.831/21.980，全部子进程正常退出且无残留。
- `outputs/20261111-215339-176811/`：当前保留运行的记录和后续60秒窗口。
- `outputs/ready-for-hands.png`：当前三个实时摄像头窗口截图。
- `outputs/final-build.log`、`final-tests.log`：重建与63项测试。
- `models/manifest.json`：所有交付模型SHA256；`outputs/quant-input/decision.json`：被拒绝的量化输入实验。

目标保持active：工程和当前空场景三路20FPS已验证，真人双手端到端测试仍待现场条件。

## 续测与验收脚本加强（2026-11-11 22:12）

当前运行目录改为 `outputs/20261111-221034-435003`（主PID455219；n455223、s455224、MediaPipe455225、capture455226）。共享准备频率由22降为21FPS，相机请求仍1280×720@30；EP和模型配置不变。该轮约60秒实际显示结果：yolov8n 20.057 FPS、yolov8s 20.788 FPS、mediapi 20.938 FPS。保存静态快照 `outputs/acceptance-observed-scene.json`，避免后续滚动窗口覆盖证据。

绑核检查覆盖新建/复用TID及多核范围掩码，并保存 `thread-window.json`。默认 `verify.py` 输出明确限定 observed camera scene；`--require-two-hands` 额外要求该60秒窗口内至少90%结果检出双手，并仍检查三路20FPS和固定EP核。70项回归测试通过，记录 `outputs/acceptance-tests.log`。

当前严格双手模式正确失败：双手覆盖为0。CPU离线合成截图的多组尝试也未检出双手，见 `outputs/dual-hand-diagnostic/cpu-check.json`，没有接入实际输入，也没有把它作为性能或现场双手证据。真人双手验收仍等待现场配合，目标未标记完成。

2026-11-11 22:16再核验：当前进程455219/455223～455226均存活，只有capture持有相机与VPU。最近窗口20.051/20.784/20.817FPS，所有EP核正确；实时截图为无人的工位，累计5875条MediaPipe结果均0手。连续三轮目标运行仍缺真人双手场景，目标转为等待现场配合（blocked），应用保留运行；没有将空场景测速当作完整验收。状态证据 `outputs/awaiting-live-hands.json`。
