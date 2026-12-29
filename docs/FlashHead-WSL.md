# WSL 2 中运行 SoulX-FlashHead Pro

## 本机验证结果

Ubuntu 22.04，RTX 4090，Python 3.10.22，PyTorch 2.7.1+cu128，Triton 3.3.1，FlashAttention 2.8.0.post2，SageAttention 1.0.6，vLLM 0.10.1.1。每组 3 片，表中耗时是单片平均值，单位为秒。

| 配置 | 4 步去噪 | VAE 解码 | 整片 | FPS | RGB MAE | PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SDPA | 1.718 | 1.138 | 2.983 | 9.39 | 0 | — |
| FlashAttention | 1.703 | 1.130 | 2.962 | 9.45 | 1.63 | 40.48 |
| SageAttention | 1.539 | 1.135 | 2.802 | 9.99 | 5.46 | 28.92 |
| FlashAttention + 上游有损 | 1.260 | 0.834 | 2.208 | 12.68 | 5.34 | 30.10 |
| SageAttention + 上游有损 | 1.086 | 0.828 | 2.028 | 13.81 | 5.76 | 28.76 |

两组有损配置均检测到 300 个 vLLM FP8 线性层和 30 个使用 FP16 累加的 VAE 层。最快路径生成 1.12 秒视频需要 2.03 秒。首次运行有损路径的 VAE 自动调优会显著增加预热时间，本次首次解码约 49 秒。此前 Windows 的按张量 FP8 实现测得 16.13 FPS，两个环境的 FP8 算法不同，无法从这个差值单独推断 WSL 的开销。

本次使用项目默认油画人像。第二片中间帧里，SDPA 和 FlashAttention 的嘴部张开，SageAttention 组更闭合，SageAttention 加有损时尤其明显。不能仅据此认定哪一组口型更准。候选配置需要用目标角色和对应音频进一步验证。数据与样帧保存在 outputs/benchmarks/flashhead-pro-wsl/bench。

## HTTP 切片复测

WSL 内回环请求使用 SageAttention 和上游有损优化。初次联调的两个 /frames 请求在服务端分别耗时 3.12、2.94 秒，其中运动帧编码均约 0.68 秒。将预热和后续推理放到同一常驻线程后，四个连续请求均返回了完整的 28 帧，服务端用时分别为 2.065、2.024、2.037、2.031 秒，均值约 2.04 秒。详见 outputs/benchmarks/flashhead-pro-wsl/http.json。该时间不含响应体发送、Windows 接收及 WebRTC 播放。

## 本机环境分工

| 位置 | 用途 |
| --- | --- |
| Ubuntu 22.04 的 ~/miniconda3/envs/soulx-pro | Linux Python 3.10、PyTorch CUDA、Triton、FlashAttention、SageAttention 和 vLLM |
| Ubuntu 的 ~/.cache/soulx-pro | Linux 安装包和编译缓存，避免频繁跨文件系统读写 |
| E 盘项目的 local_models/models/avatar_animation | Windows 与 WSL 共用的 Pro 和 wav2vec2 权重 |
| E 盘项目的 local_models/repos/avatar_animation/SoulX-FlashHead | 共用模型源码 |
| E 盘项目的 outputs/benchmarks/flashhead-pro-wsl/bench | 每组独立日志、逐片计时和样帧 |

WSL 默认发行版是 docker-desktop。在项目根目录打开 PowerShell，执行以下命令进入 Ubuntu。若终端默认目录不同，进入 /mnt/e/AI/digital-life-migration-upload 再运行脚本。脚本直接选择专用环境，无需手动激活。原有 cosyvoice2、lorasd 和 Windows 环境分开维护。

仅 soulx-pro 设置了 PYTHONNOUSERSITE=1，避免加载用户目录的旧版 torch。环境本身约 11 GiB。已将 Pro 主权重约 5.7 GiB 缓存在 ~/.cache/soulx-pro，并核对了 SHA-256。安装包、内核及模型缓存合计约 11 GiB。挂载盘首次加载超过 3 分钟，后续使用缓存加载约 11–13 秒，两次的系统缓存状态也有差异。更换权重后可执行 `bash integrations/flashhead/wsl.sh cache` 刷新。VAE 与 wav2vec2 继续使用 E 盘文件。

```powershell
wsl.exe -d Ubuntu
```

## 验证与使用

以下命令在 Ubuntu 中运行。新机器首次部署时先运行 `bash integrations/flashhead/wsl.sh setup`，需要已有 Miniconda、gcc、curl、GPU 支持和项目的源码、权重、测试素材。若 Miniconda 安装在其他位置，设置 SOULX_CONDA_ROOT。

```bash
cd /mnt/e/AI/digital-life-migration-upload
bash integrations/flashhead/wsl.sh check
bash integrations/flashhead/wsl.sh bench
```

单独启动 Pro 视频服务时，以下命令默认启用上游有损优化，绑定 Ubuntu 回环端口 9874。避免同时运行占用该端口的 Windows worker。使用 Ctrl+C 停止。服务端 /health 返回 upstream_lossy 和 compiled。Windows 实验台原来的自动启动流程仍会启动 Windows 模型。

```bash
bash integrations/flashhead/wsl.sh worker
```

可加 `--attention flash` 或 `--attention sage` 显式选择后端。使用 `--portrait /mnt/e/路径/照片.png` 指定实际图片，默认使用 test_assets/video/portrait.png。

如需关闭上游 FP8、融合 RMSNorm/RoPE 和 VAE 优化，可用 `FLASHHEAD_LOSSY_ACCEL=0 bash integrations/flashhead/wsl.sh worker`。此时上游仍会优先选择已安装的 SageAttention。只有基准脚本会显式强制选择 SDPA 或 FlashAttention。Windows 的 CIVAL_FLASHHEAD_PRO_PROFILE 仅用于之前的替代实现，WSL 启动脚本会取消该变量。

## 如何读结果

脚本固定 512×512、4 步推理、种子 42、同一张人像和同一份 16 kHz 音频。每组先预热，再生成三个连续切片，每片 28 帧，播放时长 1.12 秒。为隔离算子差异，关闭 torch.compile，保留 Triton 自身的内核编译及自动调优。每片耗时取渲染器调用的墙钟时间，包含音频特征、生成和 RGB 回传。去噪与解码耗时取模型同步日志。没有包含 TTS、HTTP、WebRTC 和排队时间。

- sdpa 使用 PyTorch 注意力。
- flash 强制启用 FlashAttention 2。
- sage 使用 SageAttention。
- lossy 使用 SageAttention 加上游 FLASHHEAD_LOSSY_ACCEL=1。与 sage 的差值是组合收益。
- flash-lossy 使用 FlashAttention 2 加上游 FLASHHEAD_LOSSY_ACCEL=1。
- MAE 和 PSNR 使用同序号 SDPA 输出作为参照，衡量像素变化。运动轨迹改变会影响这些指标。检查对应的 PNG 时应同时比较五官、纹理、嘴型和背景。单帧无法判断整段音画同步。

参考 [SoulX-FlashHead 上游代码](https://github.com/Soul-AILab/SoulX-FlashHead) 和 [FlashAttention 2.8.0.post2 发布包](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.0.post2)。

## RTX 4090 上的 Pro 组合测试

在 Ubuntu 项目根目录运行 `bash integrations/flashhead/wsl.sh worker --attention sage2 --compile-dit`。本机单独安装的 SageAttention 2.2.0 位于 `~/.cache/soulx-pro/sage2`，常规 setup 不包含此目录。保留默认的 SageAttention 1.0.6。健康检查中 compile_dit 表示单独编译 DiT，compiled 表示上游编译开关。

固定 512×512、4 步、每片 28 帧，开启上游有损优化，预热后连续测三片。用 `bash integrations/flashhead/wsl.sh bench --profile NAME` 复测，先运行 sdpa 和 lossy 生成参照。

| NAME | FPS | 相对 lossy | 备注 |
|---|---:|---:|---|
| lossy | 13.65 | 基准 | Sage 1 |
| graph | 13.72 | +0.5% | |
| compile | 14.65 | +7.3% | 首次预热 137 秒 |
| compile-graph | 14.81 | +8.5% | |
| sage2 | 14.04 | +2.9% | |
| sage2-compile | 15.08 | +10.5% | 复用编译缓存，预热约 28 秒 |
| sage2-graph | 16.06 | 无效 | 噪声 |
| sage2-compile-graph | 16.16 | 无效 | 噪声 |

worker 阻止 Sage 2 与 CUDA Graph 同开。基准保留诊断入口，固定素材相对 lossy 的 RGB MAE 超过 25 时报告异常。此阈值仅用于筛查严重损坏。最佳组合在 /frames 三次返回的服务端渲染耗时为 1.908、1.876、1.866 秒，未计入网络、语音合成与播放。

## Pro 解码器和跨片实验

推荐在 Ubuntu 项目根目录运行以下命令，原有启动默认值不变。

```bash
bash integrations/flashhead/wsl.sh worker --attention sage2 --compile-dit --compile-decoder
```

只编译 Wan VAE decoder.forward，保留运动编码与原来的尾帧反馈。RTX 4090 上首次预热约 113 秒，已有缓存时约 21 秒。连续发送 9 个 28 帧请求，输入为同一段 3 片语音重复三遍，服务端 17.54 FPS，含本机 HTTP 往返 17.36 FPS。未包含 TTS、视频编码和客户端播放。

在同一台机器上复测时，先生成 ref，再运行其他组。每组使用新的 Python 进程。结果在 outputs/benchmarks/flashhead-pro-wsl/bench/sage2-compile-*.json。

```bash
export TORCHINDUCTOR_COMPILE_THREADS=2
for mode in ref inductor parallel inductor-parallel; do
  VAE_BENCH="$mode" bash integrations/flashhead/wsl.sh bench --profile sage2-compile
done
```

| 模式 | 28 帧耗时 | 解码 | FPS | 相对 ref 的 RGB MAE | 平均分片 PSNR |
|---|---:|---:|---:|---:|---:|
| ref | 1.860 s | 803 ms | 15.06 | 0 | — |
| inductor | 1.601 s | 539 ms | 17.49 | 3.08 | 35.32 dB |
| 同配置基准复跑，含输入记录 | 约 1.863 s | 804 ms | 15.03 | 3.17 | 35.10 dB |

每组预热后连续测 3 片。ref_mae 和 ref_psnr 以本轮 ref 为参照，mae 和 psnr_db 仍以早先的 SDPA 为参照。不同进程即使同配置也有像素差异。短样本无法证明长时间口型稳定。

parallel 和 inductor-parallel 的顶层 fps 仍是串行录制速度。replay 保存下一片的真实 DiT 输入，交替进行 4 对串行和双流回放，只测四步模型前向和上一片解码。普通解码由 1743 ms 到 1737 ms，编译解码由 1508 ms 到 1499 ms。真实反馈依赖上一片解码、校色和重新编码，回放不能直接替代实时流程。

shortcut 实验用潜变量尾部替代上述反馈，使用预先计算的音频特征，包含 3 片流水线启动和收尾。普通解码串行和并行各为 15.97、15.96 FPS，编译解码分别为 18.69、17.04 FPS。两种调度在各自配置下输出完全相同，但接续方法在第三片产生网格纹和嘴型偏差，不用于 worker。

TensorRT FP16 的复测命令为 `VAE_BENCH=trt bash integrations/flashhead/wsl.sh bench --profile sage2-compile`。本机在 ~/.cache/soulx-pro/trt 隔离安装 onnx 1.17.0、tensorrt-cu12-bindings 和 tensorrt-cu12-libs 10.9.0.34。每次重新导出固定尺寸的三个缓存状态并构建引擎，含构建预热 209.9 秒。解码器导出使用标准卷积、固定 2 倍 nearest 上采样及 FP16 输入输出，保留前置 conv2 和尾帧编码。平均解码 604 ms、每片 1.660 秒、16.87 FPS、RGB MAE 3.07、分片平均 PSNR 35.32 dB。此配置仅供 benchmark。

## Pro 双步与首批出帧实验

使用 man.png 上方正方形区域，512×512、seed 42、2 步、Sage 2、DiT 和解码器编译。复现时先在项目根目录执行以下命令。基准脚本只修改自己的进程，worker 的接口和默认值不变。

```bash
mkdir -p outputs/benchmarks/flashhead-pro-wsl/man-steps
ffmpeg -loglevel error -n -i test_assets/video/man_and_woman/man.png -vf crop=iw:iw:0:0 outputs/benchmarks/flashhead-pro-wsl/man-steps/input.png
export PATH="$HOME/miniconda3/envs/soulx-pro/bin:$PATH"
export TRITON_CACHE_DIR=~/.cache/soulx-pro/triton TORCHINDUCTOR_CACHE_DIR=~/.cache/soulx-pro/inductor
export HF_HOME=~/.cache/soulx-pro/hf HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=2
python -Bu eval/tools/bench_pro_latency.py
python -Bu eval/tools/bench_pro_latency.py --stream
python -Bu eval/tools/bench_pro_latency.py --stream --copy
```

短测按顺序累加修改。基准 24.88 FPS，编译运动编码器后 24.83，去掉 generate 内计时同步后 25.03，复用解码输出显存后 25.01，再捕获解码器 CUDA Graph 得到 25.02。最后一组测 9 片，其中 3 片超过 1.12 秒。编译运动编码器后前三片相对基准平均 RGB MAE 为 1.38，收益不明显，长测保留原编码器。

长测将测试语音前三片重复九遍，连续保持运动状态。decode_stream 跳过 5 帧条件帧，每次返回 4 帧。先对小批次校色并复制到 CPU，再走原整片输出流程逐像素校验，故有重复开销。首批时延从整片 PCM 已备齐后开始。同步复制记录 CPU 时钟，异步复制按 CUDA Event 估算页锁定内存就绪时间。两者都不表示客户端已经收到数据。算子报告针对关闭预览的复用缓冲区方案，父子事件耗时不可相加。
