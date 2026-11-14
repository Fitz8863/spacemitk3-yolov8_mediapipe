完整C++入口：`./run_cpp.sh --config config.json`；构建：`./build_cpp.sh`。运行说明见[CPP_RUNTIME.md](CPP_RUNTIME.md)，实测及限制见[CPP_VALIDATION.md](CPP_VALIDATION.md)。Python入口仍保留为回退。

C++入口现为纯采集/推理/显示：不生成CSV、JSON报告、截图或周期日志；FPS仅在窗口中显示。原`metrics`配置仅供历史入口/工具使用。


# K3 双摄像头、六模型并发

板端桌面启动：

```bash
cd ~/projects/kehu_11.9/All
./run.sh
```

每个摄像头各运行 YOLOv8n、YOLOv8s、MediaPipe，共六个推理进程和六个桌面窗口。每路摄像头只打开一次，采集出的帧分发给本路三个模型；各窗口独立处理最新帧，不互相等待，不重复旧结果补帧。

| 摄像头 | YOLOv8n | YOLOv8s | MediaPipe |
| --- | --- | --- | --- |
| C930e `/dev/video1`，1280×720 MJPEG@30 | EP8 | EP9/10 | EP11 |
| Sonix `/dev/video3`，1920×1080 MJPEG@30 | EP12 | EP13/14 | EP15 |

两组均保留双手识别、同帧batch2和每3帧补做掌检。启动预热及60秒统计窗口检查实际活跃EP核，不只核对配置。采集、调用和显示线程使用X100核0～7。

两路MJPEG使用VPU解码，分别共享一份OpenCL GPU准备的640×640 YOLO张量。MediaPipe原生裁剪保留CPU路径。共享输入由租约保护，六个显示消费者各有独立预览副本，画面与本模型的框/骨架来自同一帧。

C930e的DRI=0 JPEG头由原生管线兼容处理，原熵数据保持不变；两摄像头均关闭`exposure_dynamic_framerate`，避免自动曝光降低实际帧率。曝光和场景仍影响成像，首帧及真实桌面画面用于确认输入。

VPU刚启动时可能输出未标记的破碎帧：采集端先读取8个有效样本，丢弃前7个，才发布首帧；运行中拒绝带`CORRUPTED`、`DECODE_ONLY`或`GAP`标志的缓冲。打开相机的总等待上限仍为8秒，`camera*.source.final.json`记录`startup_discarded`和`rejected_frames`。这是应用层规避，底层VPU仍可能报告启动错误。

模型初始化后会为本进程已驻留的私有匿名内存建议使用大页，减少地址转换开销；设备和共享帧映射均排除，不修改全局内核策略。`pipeline.hugepages=false`可关闭此优化；每模型的实际结果记录在`.memory.json`。

修改`config.json`中的`streams`与`routes`后重启。支持`/dev/videoN`和`/dev/v4l/by-id/`稳定设备路径。模型和源码均在All内。Q、Esc、关闭任一窗口或Ctrl+C统一退出并释放两路摄像头。

```bash
./run.sh --duration 80
./run.sh --no-display --duration 80
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 verify.py outputs/本次目录
python3 verify.py outputs/本次目录 --require-two-hands
```

每次生成`outputs/YYYYMMDD-HHMMSS-*`，记录六模型的推理/显示CSV、两路源后端/采集CSV/首帧、PID、设备所有权和实际EP核。预热10秒后每60秒生成`summary.json`，推理FPS与显示FPS分别统计。MediaPipe CSV另外记录掌检、关键点、前后处理耗时。

当前性能目标是六路显示均达到20 FPS并通过固定EP核检查，同时保留双手识别；用户不要求性能统计窗口内持续出现双手。`--require-two-hands`用于额外的双手专项检查，要求两路MediaPipe各有至少90%结果检出双手。历史记录和最新实测边界见`VALIDATION.md`。

本地Git：`main`为单源基线；`dual-input`为此前三模型版本；当前`dual-camera-six-models`为每摄像头三个模型的修正版。切换前正常停止应用，原生源码变化后执行`./build.sh`。全部提交留在本地，不推送远端。`outputs/historical-configs/`内的旧三模型配置仅留作历史参考，当前六模型加载器不会接受旧路由。
