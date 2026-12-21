# LiveTalking + CosyVoice + FasterLivePortrait/JoyVASA

本地 LivePortrait-adapter 的提交已合并到总整合分支，保留原适配器、worker 和时间轴逻辑。`integrations.liveportrait.launcher` 现在可以注册本仓库的 CosyVoice 插件，并与 eval 的 E2E-05 入口共用。

这是单会话、单张人像的分段生成后端：收集 16kHz PCM，JoyVASA 生成运动，FasterLivePortrait 渲染，LiveTalking 按 25 FPS 播放原音频与对应视频。每段最长 12 秒；生成期间显示静态人像。首帧等待包含整段推理和编码。它不保证实时逐帧生成，性能由实际测评确认。打断会清理待播段，已交给 WebRTC 的帧可能短暂播放，worker 当前任务自然结束。

## 本地资源

默认 --local-root 是启动脚本所在仓库；独立 worktree 可指向 D:/staff_cky/digital-life 复用已有资源。

- LiveTalking：local-root/LiveTalking，基线 2aa3ca11ab48d519997bed3b9a274faaa68c4604。
- FasterLivePortrait：local-root/local_models/repos/avatar_animation/FasterLivePortrait，本机基线 8aad3602177547aaa5e4beec0c3ef5b7944e7a1f。
- PyTorch 渲染模式读取 `local_models/repos/avatar_animation/LivePortrait` 的源码，以及该目录下 `pretrained_weights/liveportrait/base_models/warping_module.pth` 和 `spade_generator.pth`。
- 人像：默认 local-root/test_assets/video/portrait.png。worker 和 LiveTalking 必须使用同一张图。
- 三个独立环境：CosyVoice、LiveTalking、FasterLivePortrait；沿用已有安装。
- worker 默认使用仓库内 integrations/liveportrait/onnx_infer_opset20.yaml，来自本机新增配置；权重路径相对 FasterLivePortrait 根目录。

权重、环境、上游 checkout 均不提交。先准备 FasterLivePortrait、JoyVASA、chinese-hubert-base 权重和 FFmpeg。worker 读取 PCM WAV 时使用 SoundFile，保留已有 Windows 兼容实现。安装与模型文件清单依据固定版本，不在此入口自动下载权重。

## 启动三个进程

在总整合仓库目录打开 PowerShell。

窗口一启动 CosyVoice，详见 [CosyVoice 说明](CosyVoice整合.md)：

~~~powershell
$localRoot = (Get-Location).Path
& "$localRoot/local_models/envs/cosyvoice/python.exe" -B -m integrations.cosyvoice.server --local-root $localRoot
~~~

窗口二用 FasterLivePortrait 的独立 Python 环境启动 worker。本机使用 `local_models/envs/liveportrait`。

~~~powershell
$localRoot = (Get-Location).Path
& "$localRoot/local_models/envs/liveportrait/python.exe" -B -m integrations.liveportrait.worker --local-root $localRoot --port 9871 --renderer torch --warmup
~~~

`--renderer torch` 用 LivePortrait 原生 PyTorch CUDA 模型生成图像，沿用 FasterLivePortrait 的人像预处理、JoyVASA 音频驱动和贴回流程。省略参数或指定 `--renderer config` 即采用当前 YAML 配置的渲染后端。`/health` 与 E2E 每轮 `run.json` 的 `video_worker.renderer` 会记录实际后端。

可以覆盖 `--faster-root`、`--portrait` 和 `--config`。显式相对配置路径按 FasterLivePortrait 根目录解析。默认配置来自本仓库，渲染使用最长边 512 像素。`--warmup` 在开放端口前生成一个短视频片段。worker 打印监听信息后再启动窗口三。

~~~powershell
$localRoot = (Get-Location).Path
& "$localRoot/local_models/envs/livetalking/python.exe" -B -m integrations.liveportrait.launcher --local-root $localRoot --tts cosyvoice --tts-server http://127.0.0.1:9881 --worker-port 9871 --transport webrtc --avatar_id liveportrait --listenport 8012
~~~

打开 http://127.0.0.1:8012/index.html 后连接，可用 Echo 文字或上传 WAV。选择其他 TTS 时仍可传 --tts edgetts 或 --tts gpt-sovits，TTS 参数沿用 LiveTalking 配置。启动器固定模型 liveportrait、25 FPS、单会话，不接受其他值覆盖这一原型约定。Chat 另外依赖本机 LLM 设置。

--check 只检查路径、源码布局或插件注册，不调用 worker、不加载模型权重，也不代表模型资源/推理已验收。

## Windows ONNX 配置

本机记录为 Python 3.10、PyTorch 2.9.1+cu128、ONNX Runtime GPU 1.23.2、Transformers 4.38.0。默认配置使用 warping_spade_opset20.onnx。若机器上只有原始 opset16 文件，可在 FasterLivePortrait 根目录和对应环境执行以下本地转换，不覆盖原模型：

~~~powershell
python -c "import onnx; from onnx import version_converter; model=version_converter.convert_version(onnx.load('checkpoints/liveportrait_onnx/warping_spade.onnx'),20); onnx.checker.check_model(model); onnx.save(model,'checkpoints/liveportrait_onnx/warping_spade_opset20.onnx')"
~~~

已有转换文件时跳过。若采用其他经验证的配置，用 --config 显式指定，例如 configs/trt_infer.yaml。该配置与上游提交一起固定，不能只复制 YAML 就认定权重齐备。

## 运行 E2E-05

先手动启动 TTS 和 worker，评测启动器只管理它自己启动的 LiveTalking 与采样进程：

~~~powershell
./eval/e2e/run_e2e.ps1 -CaseId E2E-05 -SelectedTts cosyvoice -Step both
~~~

使用评测脚本时，由脚本启动 LiveTalking，CosyVoice 和 worker 在各自窗口保持运行。客户端单次等待首回复上限 60 秒，同时受整场时长限制。视频结果和 EchoMimic V2 启动方式见 [E2E 操作指南](../eval/e2e/E2E操作指南.md)。
