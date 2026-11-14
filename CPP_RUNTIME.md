# K3 完整 C++ 运行版本

独立分支：`cpp-all-runtime`。独立 worktree：`/home/spacemit/projects/kehu_11.9-cpp`。原来的 `dual-camera-six-models` 工作区位于 `/home/spacemit/projects/kehu_11.9/All`，未切换、清理或重置。

## 运行

在 K3 桌面终端：

```bash
cd /home/spacemit/projects/kehu_11.9-cpp
./run_cpp.sh --config config.json
```

通过开发机 SSH 运行并在板端显示（先在板端登录 `spacemit` 桌面）：

```bash
ssh -t spacemit-k3 'cd /home/spacemit/projects/kehu_11.9-cpp && ./run_cpp.sh --config config.json'
```

已经 SSH 登录时，直接运行与板端终端相同的两条命令即可。`run_cpp.sh` 会验证现有显示环境，必要时从同一用户的 Xwayland/Xorg 进程读取显示号和授权文件，选择 X11 后端以保留六窗口位置；不用手工固定 `DISPLAY=:0`。板端仍停在登录界面时会提前提示，显示模式在启动 worker 前退出。脚本不修改桌面登录设置或 X11 访问控制；`--no-display` 不依赖桌面，运行仍不需要 Python。

限时测试和无界面模式：

```bash
./run_cpp.sh --config config.json --duration 80
./run_cpp.sh --config config.json --no-display --duration 80
```

Q、Esc、关闭任意一个窗口或 Ctrl+C 都会停止全部 worker 并释放摄像头。不要同时启动 Python 和 C++ 版本抢占摄像头。`--duration`从两路摄像头初始化完成后开始计时；默认运行到手动停止。

运行不需要 Python。主进程和八个 worker 都是 C++ 程序；仅开发时的数值对照、生命周期与报告校验脚本使用 Python。

## 构建与依赖

```bash
./build_cpp.sh
```

使用板端 GCC/CMake、OpenCV 4.10、GStreamer 1.28、OpenCL、厂商 ORT a2、SpaceMIT EP 2.0.8 和 SpeRT 动态库。没有安装系统包或替换系统 SDK。首次缺少本工程的三个原生库时由原 `build.sh` 构建；后续只编译 C++ 应用和测试，避免反复重建 YOLO/摄像头库。

JSON 解析库 nlohmann/json 3.11.3 已内置，MIT 许可证随附。部署需要项目内的 `build/*.so`、`cpp_app/build/all_cpp`、模型和 `config.json`，以及板端已有动态库；不要只复制一个二进制。

## 与现有版本相同的配置

两摄像头、六窗口、person/face 类别保持现有配置。固定核组如下：

| 摄像头 | YOLO n | YOLO s | MediaPipe |
|---|---|---|---|
| `/dev/video1`，1280×720@30 | 8 | 9;10 | 11 |
| `/dev/video3`，1920×1080@30 | 12 | 13;14 | 15 |

MediaPipe 保留原 FP16 权重/激活、FP32 输入输出、双手 batch2、tracking 和 recheck_interval=3。摄像头/VPU/OpenCL/YOLO 算法复用原 C++ 实现。采集线程在共享槽里准备 NV12、BGR、preview 和 YOLO tensor；消费者持有租约期间不会覆盖输入。每路模型独立消费最新帧；显示结果必须对应其实际推理帧。

实际 EP 工作线程在启动与每个正式统计窗口都会读取 CPU 时间核验；核申请失败或回退到错误核时停止启动，不把配置字符串当验证结果。VPU 的 DRI=0 兼容、启动丢弃前七个样本及标志坏帧过滤保留。

## 统计与测试

输出保存在 `outputs/<日期时间>-cpp-<PID>/`。预热10秒后，每60秒写一次 `summary.json` 和 `summary-history.jsonl`。推理/显示使用分开的逐帧CSV和共同时间窗口；包括相机状态、首帧、图像统计、摄像头所有权、实际EP核、动态库、退出码和阶段耗时。

```bash
ctest --test-dir cpp_app/build --output-on-failure
python3 verify_cpp.py outputs/本次目录
```

完整数值对照（开发用）：

```bash
PYTHON_GOLDEN_ROOT=/home/spacemit/projects/kehu_11.9/All \
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
LD_LIBRARY_PATH=/usr/lib LD_PRELOAD=/home/spacemit/projects/kehu_11.9/All/build/libhand_ort.so \
python3 cpp_app/tests/golden_compare.py
```

对照用的真人双手图位于本机 `testdata/`，未提交到 Git；这是性能/数值夹具，不是部署依赖。独立固定负载 C++ 工具 `cpp_app/build/fixed_probe` 同时运行四个21FPS节奏的YOLO和两条完整MediaPipe流水线，输出scope明确不包含采集、GPU和显示。`cpp_app/tests/lifecycle.py`只用于程序未运行时的Q/Esc/窗口关闭、SIGINT和worker失败检查。

原生输入 tensor 按 float32 逐位核对；跟踪坐标在必要位置显式保留 float32 舍入边界，避免很小的ROI差异在后续插值/模型运行中放大。最新结果以 `CPP_VALIDATION.md` 为准；未检出手的现场FPS不代表双手现场验收。

## 回退

新 worktree 中的 `./run.sh` 仍保留基点提交的 Python 入口。需要本次迁移前已优化的 Python 版本时使用原工作区：

```bash
cd /home/spacemit/projects/kehu_11.9/All
./run.sh --config config.json
```

两个入口均需先停止正在运行的另一个版本。C++ 未设为原分支的默认入口，分支未合并、未推送。
