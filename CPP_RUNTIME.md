# K3 完整 C++ 运行版本

独立分支：`cpp-all-runtime`。独立 worktree：`/home/spacemit/projects/kehu_11.9-cpp`。原来的 `dual-camera-six-models` 工作区位于 `/home/spacemit/projects/kehu_11.9/All`，未切换、清理或重置。

## 编译

在项目根目录单独执行编译：

```bash
./build_cpp.sh
```

首次缺少本工程的三个原生库时会先由 build.sh 构建；之后编译 C++ 程序并运行测试。只修改配置不需要重编译。

使用板端 GCC/CMake、OpenCV 4.10、GStreamer 1.28、OpenCL、厂商 ORT a2、SpaceMIT EP 和 SpeRT 动态库。不会自动安装系统包或替换系统 SDK。JSON 解析库 nlohmann/json 3.11.3 已内置，MIT 许可证随附。

## 运行

编译成功后，再单独启动程序：

```bash
./run_cpp.sh --config config.json
```

通过 SSH 在板端编译，再启动桌面程序（先在板端登录 spacemit 桌面）：

```bash
ssh spacemit-k3 'cd /home/spacemit/projects/kehu_11.9-cpp && ./build_cpp.sh'
ssh -t spacemit-k3 'cd /home/spacemit/projects/kehu_11.9-cpp && ./run_cpp.sh --config config.json'
```

已经 SSH 登录时也分两步执行：先 ./build_cpp.sh 编译，再 ./run_cpp.sh --config config.json 运行。run_cpp.sh 会验证现有显示环境，必要时从同一用户的 Xwayland/Xorg 进程读取显示号和授权文件；不用手工固定 DISPLAY=:0。板端仍停在登录界面时，显示模式会在启动 worker 前退出；--no-display 不依赖桌面。

限时测试和无界面模式：

```bash
./run_cpp.sh --config config.json --duration 80
./run_cpp.sh --config config.json --no-display --duration 80
```

Q、Esc、关闭任一窗口或 Ctrl+C 都会停止全部 worker 并释放输入。`--duration` 从两路输入就绪后开始计时。默认循环演示，使用 `loop: false` 的文件播完时整组正常退出。

运行时不需要 Python。主进程和八个 worker 都是 C++ 程序；仅开发时的数值对照、生命周期与报告校验脚本使用 Python。主进程每秒从共享完成计数器计算六路最近间隔的推理/显示 FPS，并将同一组样本同时提供给终端表格和窗口 HUD；没有显示时表格显示 FPS 标为 --。首个样本生成前 HUD 显示 --。计数只在共享内存中维护，不写日志文件。部署需要项目内的 build/*.so、cpp_app/build/all_cpp、模型和 config.json，以及板端已有动态库；不要只复制一个二进制。

## 输入与模型分配

默认配置的两路输入分别打开 `demo/customer-demo.mp4`，在第一次发布 NV12 帧前核对文件宽、高、帧率。每路独立按视频时间戳播放并循环。部署默认配置时将 `demo/` 随模型和配置一起复制。切换为现场演示时，在 `config.json` 的 `streams` 中选择摄像头设备。输入名及其模型核组如下。

| 输入名（可选摄像头） | YOLO n | YOLO s | MediaPipe |
|---|---|---|---|
| `camera`（`/dev/video1`，1280×720@30） | 8 | 9;10 | 11 |
| `camera2`（`/dev/video3`，1920×1080@30） | 12 | 13;14 | 15 |

MediaPipe 保留原 FP16 权重/激活、FP32 输入输出、双手 batch2、tracking 和 recheck_interval=3。摄像头/VPU/OpenCL/YOLO 算法复用原 C++ 实现。采集线程在共享槽里准备 NV12、BGR、preview 和 YOLO tensor；消费者持有租约期间不会覆盖输入。每路模型独立消费最新帧；显示结果必须对应其实际推理帧。

实际 EP 工作线程在启动时读取 CPU 时间核验；核申请失败或回退到错误核时停止启动，不把配置字符串当验证结果。VPU 的 DRI=0 兼容、启动丢弃前七个样本及标志坏帧过滤保留。

## 运行时开销与开发测试

正常运行只采集、推理和显示：不创建输出目录，不写CSV、JSON报告、首帧截图或周期性能日志，也不再扫描历史记录。窗口和终端的D/I FPS均使用相同的最近约一秒真实完成帧数计算；每个显示画面都对应本模型已经处理的帧。

启动屏障和全局退出标志使用POSIX共享内存，停止时自动释放。Ctrl+C、Q、Esc和关闭任意窗口继续停止全部worker。启动时仍验证实际EP核，普通运行不采集MediaPipe细分阶段耗时。旧配置中的`metrics`段不再由C++入口使用，可省略。必要异常输出到终端，第三方库可能输出启动信息，不另存日志。

开发检查（不会由运行入口自动执行）：

```bash
ctest --test-dir cpp_app/build --output-on-failure
```

`verify_cpp.py`仅用于审核历史版本留下的CSV/JSON；当前入口不生成这些文件。开发用`hand_probe`/`fixed_probe`等工具仍可在显式调用时输出自己的对照数据，不属于六窗口运行路径。

完整数值对照（开发用）：

```bash
PYTHON_GOLDEN_ROOT=/home/spacemit/projects/kehu_11.9/All \
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
LD_LIBRARY_PATH=/usr/lib LD_PRELOAD=/home/spacemit/projects/kehu_11.9/All/build/libhand_ort.so \
python3 cpp_app/tests/golden_compare.py
```

对照用的真人双手图位于本机 `testdata/`，未提交到 Git；这是性能/数值夹具，不是部署依赖。独立固定负载 C++ 工具 `cpp_app/build/fixed_probe` 同时运行四个21FPS节奏的YOLO和两条完整MediaPipe流水线，输出scope明确不包含采集、GPU和显示。`cpp_app/tests/lifecycle.py`只用于程序未运行时的Q/Esc/窗口关闭、SIGINT和worker失败检查，通过共享内存和/proc观察生命周期。

原生输入 tensor 按 float32 逐位核对；跟踪坐标在必要位置显式保留 float32 舍入边界，避免很小的ROI差异在后续插值/模型运行中放大。历史迁移验证见 `CPP_VALIDATION.md`；当前纯运行入口需在重启后另行观察性能。未检出手的现场FPS不代表双手现场验收。

## Python fallback

客户流程分为编译和运行两步：先 ./build_cpp.sh，再 ./run_cpp.sh --config config.json。根目录 config.json 默认选用当前 FP16 双手优化模型。./run.sh 保留作 Python 回退入口；两套入口会争用摄像头，切换前先正常退出当前程序。
