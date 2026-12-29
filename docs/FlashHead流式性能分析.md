# SoulX-FlashHead 流式性能分析

## Pro 有损加速复测

RTX 4090，PyTorch 2.7.1+cu128，512×512，4 步，关闭 torch.compile。每行在上一行基础上增加一项。每组预热一次，再测同一段音频的连续三个完整切片，共 84 帧。计时包含音频特征、视频生成、回传 CPU 和 RGB 序列化，不含 TTS、HTTP 或播放。

| 累计开启的优化 | 平均秒 / 28 帧 | FPS | 相对上一行吞吐增幅 |
| --- | ---: | ---: | ---: |
| PyTorch SDPA 基线 | 3.215 | 8.71 | — |
| SageAttention 1.0.6 | 2.805 | 9.98 | 14.6% |
| 融合 RMSNorm 和 RoPE | 2.260 | 12.39 | 24.1% |
| Wan VAE 通道布局与卷积填充调整 | 2.100 | 13.34 | 7.7% |
| VAE 解码卷积 FP16 累加 | 1.937 | 14.45 | 8.3% |
| 300 个线性层使用本地 FP8 实现 | 1.736 | 16.13 | 11.6% |

逐片记录在 `outputs/benchmarks/flashhead-pro-acceleration/pro.json`。最终每片约 0.80 秒去噪、0.83 秒解码、0.09 秒编码运动帧。25 FPS 要求每片用时不超过 1.12 秒，仍需减少约 35% 的耗时，且需给同卡 TTS 留出余量。首次 Triton 自动调优时单次解码约 60 秒，启动时需要预热。

[上游说明](https://github.com/Soul-AILab/SoulX-FlashHead)中的 30.6 FPS 和 20.2 FPS 分别是 RTX 5090 开启和关闭有损优化的数据。此处沿用上游注意力、融合算子及 VAE 内核。Windows 环境无 vLLM，FP8 改用按张量动态缩放的 Triton E4M3 量化和 PyTorch `_scaled_mm`，与上游按 token 量化不同。最终三片相对 SDPA 的 RGB 平均绝对误差分别为 5.81、6.24、5.33（量程 255）。该指标无法判断主观画质、身份稳定性或口型同步。

在独立进程中通过 worker 的 fp8 配置复测 5.55 秒音频，预热后五片合计 8.687 秒，旧 MP4 路径 8.834 秒。首片含再次调优为 19.77 秒。结果见 `outputs/benchmarks/flashhead-pro-acceleration/worker.json`。该复测直接调用渲染器，未启动 WebRTC 或 TTS。

### 启用与回退

本机已将依赖安装在项目的 `outputs/benchmarks/flashhead-pro-acceleration/deps`，未改动共享环境。新机器或清理 outputs 后，在项目根目录用 FlashHead 环境执行下列安装命令。此配置针对 Windows、PyTorch 2.7 和 RTX 4090 验证。

```powershell
& .\local_models\envs\flashhead\python.exe -m pip install --only-binary=:all: --no-deps --target outputs/benchmarks/flashhead-pro-acceleration/deps triton-windows==3.3.1.post21 sageattention==1.0.6
```

在同一个 PowerShell 窗口设置环境变量，再启动新的实验台或 E2E-20 进程。已运行的 worker 需要重启。默认配置保持不变。可选值 `layout`、`vae`、`fp8` 对应表格最后三行。请勿同时设置上游 `FLASHHEAD_LOSSY_ACCEL=1`。

```powershell
$env:CIVAL_FLASHHEAD_PRO_PROFILE = "fp8"
.\start_experiment.ps1 -Preset E2E-20
```

回退时将变量设为 `default`，再重启服务。独立运行 worker 也可传 `--pro-profile fp8`。通过 `/health` 的 settings 核对 pro_profile 和 torch_fp8_layers。

逐项对照和完整音频基准分别使用以下命令。

```powershell
& .\local_models\envs\flashhead\python.exe -B eval/tools/bench_flashhead_pro.py
& .\local_models\envs\flashhead\python.exe -B eval/tools/bench_flashhead_stream.py --model pro --pro-profile fp8 --runs 1 --output outputs/benchmarks/flashhead-pro-acceleration/worker.json
```

## 未启用有损加速时的本机测量

RTX 4090 24 GB，Windows，512×512，25 FPS，4 步推理，关闭编译，未启用有损加速。使用同一段 5.55 秒的本地语音。模型单独运行，未计入 LLM、TTS、WebRTC 和网络耗时。下表取预热后一次运行，样本量有限。

| 指标 | Lite | Pro |
| --- | ---: | ---: |
| 原生切片 | 24 帧 / 0.96 秒 | 28 帧 / 1.12 秒 |
| 切片生成耗时 | 0.45–0.51 秒 | 3.14–3.17 秒 |
| 按原生切片折算吞吐 | 约 50 FPS | 约 9 FPS |
| 所有切片耗时 | 2.91 秒 | 15.75 秒 |
| 旧 MP4 路径整段耗时 | 3.16 秒 | 15.91 秒 |
| 模型加载与初始化 | 100.5 秒 | 138.6 秒 |

结果见 `outputs/benchmarks/flashhead-profiling/lite.json` 和 `pro.json`。切片耗时包含音频特征、生成和拷回 CPU。整段最后一片有填充，吞吐按完整原生切片计算。加载时间受磁盘、缓存和机器负载影响。

Pro 日志中每步去噪约 0.47 秒，4 步约 1.88 秒，VAE 解码约 1.10 秒，运动帧编码约 0.10 秒。仅模型计算就超过切片对应的播放时长。Lite 的主要开销也是去噪，预热后具备单独运行时的实时余量。当前环境缺少匹配的 Triton、FlashAttention，使用 PyTorch 注意力回退。官方公布的 Pro 实时数据使用 RTX 5090 和有损加速，不能直接套用到本机。[上游说明](https://github.com/Soul-AILab/SoulX-FlashHead)

改动后，Lite + CosyVoice3 的 E2E-19 直读短题完成 1/1 次。预热后客户端首回复视频 4.046 秒，首个非静音音频 4.203 秒，服务端首音 2.912 秒，首音到视频入队 0.783 秒。接收帧率约 25 FPS。结果见 `local_models/results/e2e/E2E-19/echo-20261224-145542-209742/`。该测试没有调用 LLM，也未覆盖长对话或打断。接收帧率包含播放时钟，不能单独证明持续生成能力。

## 链路调整

原接入按句末或最大片长收集语音，等待整段推理、MP4 编码、HTTP 返回和本地解码。现在 Lite、Pro 在凑齐一个原生切片后提交，使用 `/frames` 传递 RGB 帧，保留同一语音段内的运动状态和音频历史。句末尾片补齐推理后裁掉多余帧。旧 `/render` 接口继续可用。旧 worker 未声明支持时沿用旧路径。

本机原生切片分别对应约 0.96 和 1.12 秒音频。这个长度是音频积累量，实际墙钟等待取决于 TTS 产出速度。原始 RGB 传输每片约 18 / 21 MiB，适用于本机回环，跨机器部署需要重新评估带宽和编码方案。各 TTS 语音段仍独立初始化运动状态，句间可能出现姿态变化。打断会丢弃旧播放队列，已提交的 GPU 切片仍需计算完成，因此 Pro 的恢复延迟可能较长。

MuseTalk 路径可用较小的嘴部推理批次，配合音频队列和独立播放时钟。FlashHead 每次生成整个原生视频窗口。切片提前提交改善首画面等待，Pro 持续生成速度仍不足 25 FPS。长对话中若保持完整视频与音频同步，缓冲会逐渐耗尽。建议实时对话优先使用 Lite 或 MuseTalk，Pro 用于允许等待的生成任务。更快的 GPU、上游有损加速和注意力后端需要单独做画质与性能验证。

## 复测

在项目根目录运行，输出路径由脚本解析到启动目录。

```powershell
& .\local_models\envs\flashhead\python.exe -B eval/tools/bench_flashhead_stream.py --model lite --no-compile --runs 1 --output outputs/benchmarks/flashhead-profiling/lite.json
& .\local_models\envs\flashhead\python.exe -B eval/tools/bench_flashhead_stream.py --model pro --no-compile --runs 1 --output outputs/benchmarks/flashhead-profiling/pro.json
```

首轮作为预热，后续轮次可通过 `--runs` 增加。若启用编译或加速，请记录配置、单独检查画质，并在 CosyVoice 同卡运行时复测首声、首视频、卡顿和打断恢复。GPU 争用会降低上述吞吐。
