# 单模块性能测试

从项目根目录运行。编号对应 Excel 的「2_单模块性能实测」。一次只启动一个待测模块，每个模块用各自的 Python 环境。先检查 [计时补丁](../README.md#安装补丁)，视频测试使用本地权重、FFmpeg、ffprobe 和 NVIDIA 驱动。

在 RTX 4090 上预览并运行全部模块：

~~~powershell
$py = '.\local_models\envs\livetalking\python.exe'
& $py -B .\eval\models\run_avatar_suite.py --cases all --label M4090 --dry-run
& $py -B .\eval\models\run_avatar_suite.py --cases all --label M4090
~~~

单独运行 TTS 和情绪模型：

~~~powershell
& $py -B .\eval\models\run_avatar_suite.py --cases 05 06 07 08 --label M4090
# 运行补测新增 TTS（11–19，可按需只传优先批次如 11 12 13）
& $py -B .\eval\models\run_avatar_suite.py --cases tts-new --label M4090 --dry-run
& $py -B .\eval\models\run_avatar_suite.py --cases 11 12 13 --label M4090
# 运行补测新增视频驱动（20–23：SoulX-FlashHead Lite/Pro、Ditto-TalkingHead、EchoMimic V3 Flash）
& $py -B .\eval\models\run_avatar_suite.py --cases video-new --label M4090 --dry-run
& $py -B .\eval\models\run_avatar_suite.py --cases 20 22 23 --label M4090
# 离线计算 W 列 CER (%) 和 X 列音色 SIM (0–1)
.\local_models\envs\cosyvoice3\python.exe -B .\eval\models\tts_quality.py .\local_models\results\modules\suite-<时间戳> --asr-backend whisper --asr-model medium
~~~

4060 复测时使用同一套代码、参数和素材，把 `--label` 改为 `M4060`。标签用于匹配 Excel 编号，实际 GPU 由程序记录。需要在多卡机器上指定物理卡时传 `--gpu-index`。`--musetalk-fp16` 会切换 MuseTalk 精度，跨设备横评时应两边一同开启或关闭。

| 编号 | 实验与计时口径 |
| --- | --- |
| 01 Wav2Lip | 默认头像和固定 WAV，batch 16。每条 WAV 独占一个 WebRTC 连接，默认 3 轮。记录上传至首段非静音音频的时间、模型加载耗时和生成吞吐。生成计时包括前向和结果搬回 CPU。 |
| 02 MuseTalk | 同一张图和 WAV，MuseTalk v1.5。生成耗时取前向至 VAE 解码结束，另记整次进程耗时和视频时长。 |
| 03 LivePortrait | 同一张图和驱动视频。生成吞吐以主输出动画帧数计，拼接预览不重复计入运行次数。 |
| 04 EchoMimic V2 | 默认官方半身图 `0035.png`、中文音频和 `01` 姿态，768×768、30 步、24 FPS 的编码配置。生成吞吐只计 pipeline，用于与同配置的历史单测比较。 |
| 05 CosyVoice 2 | FP16 开关开启，zero-shot 流式，参考音色缓存在内存。计原生 PCM 首块与合成 RTF，不经过 HTTP。 |
| 06 GPT-SoVITS | 使用本地 v2 配置和参考逐字稿，batch 1，流式片段。计原生 PCM 首块与合成 RTF。实际版本、配置哈希和 FP16 随结果记录。 |
| 07 OpenVoice V2 + MeloTTS | 加载本地模型并缓存目标音色，先合成整句再做音色转换。记录整句首次返回 PCM 的时间及 RTF。 |
| 08 emotion2vec | CPU，默认 8 线程。同一官方 WAV 预热一次后重复 10 次。计读盘、预处理和单条分类耗时。 |
| 09 SadTalker | 同一张图和 WAV。生成吞吐取人脸渲染阶段。整次耗时另计，包括音频转运动系数和编码。 |
| 10 Qwen2-Audio | 本地 7B-Instruct，FP16，batch 1，CUDA。默认把短样本补到 5 秒，预热一次后重复 10 次。延迟包括读取、预处理、生成和解码。该配置需要足够的显存。 |
| 11–12 CosyVoice3 / RL | FP16，zero-shot 流式，缓存参考音色。记录首块 PCM（均值及 P95）与 RTF。 |
| 13 / 17 Qwen3-TTS 0.6B / 1.7B | Base 语音克隆，缓存 `voice_clone_prompt`，SDPA/FA2 整句输出 PCM。 |
| 14 dots.tts-mf-2steps | BF16，固定两步 sCM，`generate_stream` 流式输出，`normalize_text=False`。 |
| 15 VoxCPM2 | 原生 PyTorch 流式，预构 `prompt_cache`，48 kHz 输出。 |
| 16 MOSS-TTS-Nano ONNX | 纯 CPU ONNX Runtime 流式 codec 解码（无需 GPU），缓存参考音编码。 |
| 18 MOSS-TTS-Realtime | 单轮流式 session + `MOSS-Audio-Tokenizer` 24 kHz 流式解码。 |
| 19 ZONOS3-Mini | PyTorch 参考实现前缀流式解码（44.1 kHz），离线复用 `.hf-hub` 缓存。 |
| 20 SoulX-FlashHead Lite | 同一张图和 WAV，Lite（LTX VAE，4 步，512×512，25 FPS 流式分块）。通过 `video_bench_runner.py` 记录加载耗时、生成吞吐 FPS、整次耗时与显存峰值；无 Triton 时自动关闭 `torch.compile`。 |
| 21 SoulX-FlashHead Pro | 同一张图和 WAV，Pro（Wan VAE，4 步，512×512，25 FPS 流式分块）。计时口径同 20。 |
| 22 Ditto-TalkingHead | 同一张图和 WAV，25 FPS 运动空间扩散。默认自动优先检测本机 `ditto_trt_4090`（需 TensorRT），否则回退 `ditto_pytorch`；可用 `--ditto-data-root` 与 `--ditto-cfg-pkl` 显式指定。 |
| 23 EchoMimic V3 Flash | 同一张图和 WAV，Flash 8 步、TeaCache 开启、默认 `sequential_cpu_offload`、768×768、25 FPS、上限 81 帧。支持 `--echomimicv3-steps`、`--echomimicv3-video-length`、`--echomimicv3-size`、`--echomimicv3-gpu-mode` 覆盖。 |

01–04、09 的 `--runs` 默认 3。每次离线视频运行会新起进程。05–07 默认用相同参考声音和五句短文本，每个模型加载一次、预热一条、测 3 轮。08、10 用 `--emotion-runs` 控制正式样本数。冷启动加载时间单独记录。若要统计多次启动，应重复启动独立批次并比较各批 `L` 列，避免把首个冷启动与后续启动混在一个平均值里。

默认测试素材放在 `test_assets`。视频用 `--assets-root` 覆盖，声音用 `--reference`、`--transcript`、`--texts` 指定配套素材。情绪分析用 `--audio`。Qwen2-Audio 可用 `--qwen-python`、`--qwen-model` 指定已有环境和权重。参考音频和短句必须在两机使用相同版本。素材、版本和计时范围与历史批次有差异时，应把这一轮记为复测。

### 选择视频测试素材

`--video-source` 指定人像文件，`--video-drive` 指定驱动音频或视频。两个参数可单独使用，未指定时沿用 `--assets-root` 下的默认文件。02、03、09、20–23 支持这些参数。03 需要驱动视频，其余需要音频。01 使用固定 WebRTC 头像，04 使用 `--echo-config` 指定素材。

以下示例分别测试成年男性和成年女性，每组运行 20、21、22，默认每个模块运行 3 轮。

~~~powershell
$py = '.\local_models\envs\livetalking\python.exe'
$base = '.\test_assets\video\man_and_woman'
& $py -B .\eval\models\run_avatar_suite.py --cases 20 21 22 --label M4090-P1 --video-source "$base\man.png" --video-drive "$base\P1_man_reference_3-10s.wav"
& $py -B .\eval\models\run_avatar_suite.py --cases 20 21 22 --label M4090-P2 --video-source "$base\woman.png" --video-drive "$base\P2_woman_reference_0-8s.wav"
~~~

可追加 `--dry-run` 预览命令，或用 `--runs 1` 做快速检查。此处 WAV 直接驱动视频，不执行声音克隆。若要单独比较人像差异，两组应使用同一段驱动音频。

## 结果与 Excel

先检查运行状态，再判断哪些指标可引用。

- `status` 按计划轮数和成功数核对。离线视频只统计可探测且时长为正的主输出，拼接预览和 EchoMimic 无声中间文件不计入。TTS 按实际短句数乘轮数，情绪分类按 `--emotion-runs` 统计。
- 01 的 `realtime.csv` 分开记录首声和 `playback_complete`。后者要求收到播放开始和结束事件、窗口内有解码视频、收到非静音音频，且两条媒体轨均接收到结束事件之后。该检查不能识别重复画面或验证口型。与过去收到首声后仅等待 0.5 秒的批次分开比较。
- 视频的 `timing_status=incomplete` 表示加载或生成计时缺失、无效或未配对。原始观测保存在 `metrics` 中，回填列 L、M、N 留空。排查时查看 `incomplete_timing_runs` 和单轮日志。推理完成与计时完整性分别判断。

输出在 `local_models/results/modules/suite-<时间戳>/`。总表是 `module_metrics.csv`，`suite.json` 给出每个编号的 `excel` 字段和可追溯的命令。每个模块的子目录包含：

- `command.json`、`result.json` 和服务或启动日志。离线视频每轮另存实际调用、素材哈希、上游版本、成片、`inference.log`、`timing.json` 和 `gpu.csv`。
- 语音与情绪的 `settings.json`、`warmup.json`、`trials.csv`。TTS 保存实际合成的 WAV，情绪模型保存预测标签和延迟。预测标签可用于核对推理输出，准确率需配套标注样本。
- GPU 项同时记录测试前的整卡占用、整卡峰值和利用率。做正式对照时确保 GPU 处于相同空闲状态。08 为 CPU 实验，GPU 字段留空。

Excel 的 J/K/L 分别为整卡峰值 GiB、采样利用率和加载耗时，M 为生成吞吐，N 是 M 的倒数换算。O 为模型首块 PCM 均值，P 为语音合成 RTF 或离线整次耗时除以成片时长，Q 为音频情绪推理延迟，T/U 为离线整次耗时与视频时长，V 为 Wav2Lip 上传到客户端首声，Z 为预热首包 P95 (ms)。W (中文 CER %) 与 X (音色 SIM) 由 `eval/models/tts_quality.py` 统一离线计算输出。失败轮保留日志，空指标留空。合成、渲染和完整会话的计时应按各自口径引用。脚本生成 CSV 和 JSON 供回填。
