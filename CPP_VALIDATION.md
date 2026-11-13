# 完整 C++ 迁移验证（2026-11-13）

独立分支 `cpp-all-runtime`，工作区 `/home/spacemit/projects/kehu_11.9-cpp`，基点 `33fa7f3`。原分支 `dual-camera-six-models` 保留在原目录，全部已记录文件哈希及未提交状态核对一致。

## 运行与功能

- 主进程、两路采集和六个模型worker均为C++，运行入口不调用Python。执行期间已核对全部八个worker命令与内存映射，没有libpython。
- 摄像头/VPU/OpenCL/YOLO复用原C++库，YOLO和摄像头库SHA256与原工作区一致；全部模型SHA256与清单一致。
- 每个worker单独exec，避免不同EP适配器在同一进程互相影响；实际CPU时间核验8 / 9;10 / 11 / 12 / 13;14 / 15。调用/裁剪/UI线程仅在X100核0..7运行。
- POSIX共享槽、robust mutex、futex通知和RAII租约保留latest-only语义；VPU直接写共享NV12、GPU直接写共享YOLO张量，绘制使用私有副本。推理和窗口事件处理独立，Q/Esc无需等待一轮模型推理。
- CTest通过跨进程映射、不可覆盖租约、latest选择、重复帧拒绝、写入中止、核配置拒绝及线程活动核识别。

## 六窗口现场连续三个60秒窗口

以下各格为显示 / 推理FPS，使用原始计数和未四舍五入的数值判定，采集准备频率仍为21FPS，preview仍为640，核组和模型未改变。

| 模型 | 窗口1 | 窗口2 | 窗口3 |
|---|---:|---:|---:|
| yolov8n | 20.359 / 20.359 | 20.412 / 20.412 | 20.457 / 20.457 |
| yolov8s | 20.176 / 20.176 | 20.162 / 20.162 | 20.174 / 20.174 |
| mediapi | 20.992 / 20.992 | 20.962 / 20.962 | 20.991 / 20.991 |
| yolov8n_2 | 20.409 / 20.409 | 20.412 / 20.412 | 20.441 / 20.441 |
| yolov8s_2 | 20.243 / 20.243 | 20.246 / 20.246 | 20.224 / 20.224 |
| mediapi_2 | 20.959 / 20.959 | 20.962 / 20.962 | 20.991 / 20.991 |

**严格20FPS判定：通过。**

各窗口实际EP核、相机所有权、所有worker存活均检查通过；逐帧CSV与summary计数相符，显示结果能对应到相同序号的实际推理。八个子进程均退出码0，无卡死残留。

**本轮现场没有检出手。现场双手六窗口20FPS仍需实际双手场景验证，不能用固定图结果替代。**

本轮现场数据：`/home/spacemit/projects/kehu_11.9-cpp/outputs/20261113-232707-cpp-569324`。

## 固定真人双手帧六模型并发

四个YOLO保持原核与模型、21FPS调用节奏；两条完整MediaPipe流水线分别运行720p/1080p保存双手图。每轮8秒、重复三次，不含摄像头、GPU和显示。

| MediaPipe路线 | 三轮FPS | 平均FPS | 原优化Python基线 |
|---|---|---:|---:|
| mediapi | 22.076 / 22.166 / 21.939 | 22.060 | 20.992 |
| mediapi_2 | 21.779 / 21.765 / 21.665 | 21.736 | 20.530 |

全部实际EP绑定通过，三轮worker退出码均0；双手覆盖计数保存在`outputs/acceptance/cpp-fixed-dual-*/result.json`。该Python基线来自此前实测，不是同一秒的现场对照，不能把全部差值都归因于语言迁移。

## 数值与故障验证

- 摄像头1：30次模型调用的输入tensor逐位一致；points/world/presence/handedness_score/ROI最大差值均为0；手数、左右手、掌检/关键点次数和顺序一致。
- 摄像头2：29次模型调用的输入tensor逐位一致；points/world/presence/handedness_score/ROI最大差值均为0；手数、左右手、掌检/关键点次数和顺序一致。
- 覆盖无手→单手→双手→丢失→重新检测的26帧序列，每种分辨率各一组。浮点末位变化会导致后续ROI漂移，已通过显式float32中间舍入和NumPy兼容矩阵计算消除；没有改变模型精度或采样规则。
- 五项生命周期检查通过：SIGINT、Q、Esc、关闭窗口均正常返回；注入worker失败正确返回1。所有子进程及共享内存清理，无卡死worker。

## 复现与回退

```bash
cd /home/spacemit/projects/kehu_11.9-cpp
./build_cpp.sh
./run_cpp.sh --config config.json
```

如需回到已有优化Python程序，先停止C++，再在 `/home/spacemit/projects/kehu_11.9/All` 运行 `./run.sh --config config.json`。

完整机器可读结果：`outputs/acceptance/RESULTS.json`；逐帧验证：`verify_cpp.py`。分支只做本地提交，不推送、不合并。产品运行无需Python，Python仅用于开发对照和验收。
