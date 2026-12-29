# 本地实时数字人

## 连续播放与 CosyVoice2 调优

`python -B -m realtime.cli musetalk sun --optimized` 默认合并短句，优先在自然停顿处切分，采用固定 50 个语音 token 的流式分块、6 步 Flow 采样和语音解码 CUDA Graph。首块通常约 1.84 秒，实际长度取决于参考音频和句长。较大分块可能推迟首声。减少采样步数可能影响音色和咬字，请用同一段文本加 `--flow-steps 10` 对照试听。

- `--chunk-policy legacy` 复测旧的 25 → 50 → 100 策略，默认恢复 10 步、旧分句和原播放队列，关闭语音图。也可选 `fixed`（25）、`balanced`（25 → 50）或 `steady`（50）。单独比较分块时请显式固定其余参数。
- `--buffer-ms 900` 限制额外预缓冲。大块默认预留约 320 ms，小块可等至 900 ms，收到句尾可提前释放。设为 0 仅保留原有口型等待。播放中口型迟到时优先保证声音连续。会话结束后检查 `mouth_playback.jsonl` 中同一回答内的 `audio_gaps_s`、`audio_gap_total_s`。它们统计服务端缺少音频的时间，不包含语音本身的停顿和网络抖动。
- `--no-merge-phrases` 恢复旧分句。`--no-token-graph` 关闭语音解码图及其采样优化，和 MuseTalk 的 `--no-cuda-graph` 独立。语音图仅用于单请求 FP16 Qwen2，启动时检查输出相似度。请检查服务日志中是否有 `Qwen2 speech token graph verified`。

关闭数字人服务后可独立测 TTS。输出目录须为新目录，每组保存 WAV 和逐块到达时间。`reserve` 表示从首块到达起，为避免本次断供需要额外等待的秒数。去掉 `--token-graph` 并更换输出目录可做对照。

```powershell
& .\local_models\envs\cosyvoice\python.exe -B eval/tools/bench_cosy_chunks.py --token-graph --out local_models/tmp/chat/sun-tts-01
```

## RTX 4090 首轮复测 · MuseTalk 官方 sun

先用 `sun`、Batch Size 4 和默认语音 CUDA Graph 跑优化版，再单独关闭优化做原生对照。两组均使用同一 LLM、CosyVoice2 FP16 和音色缓存。跨 GPU 比较时需在两台机器上使用相同素材。

按 [README 部署说明](../README.md) 准备已应用项目补丁的 LiveTalking、模型权重和 Python 环境。这些本地依赖和生成的缓存不随 Git 分支分发。确认以下文件可用。

- `local_models/repos/avatar_animation/MuseTalk/data/video/sun.mp4`
- `local_models/repos/avatar_animation/MuseTalk/data/audio/sun.wav`
- `local_models/envs/ffmpeg/Library/bin/ffmpeg.exe`
- `eval/e2e/.env` 中的 `E2E_API_KEY`、`E2E_BASE_URL`、`E2E_MODEL`，也可配置在 `eval/.env`。不要提交密钥。

### 窗口 A · 准备缓存并启动服务

在仓库根目录使用 PowerShell 执行。首次预处理生成 550 帧缓存。预检查通过后再启动，等待 8010 开始监听。自动测试期间请断开网页连接，服务只允许一个会话。

```powershell
$py = ".\local_models\envs\livetalking\python.exe"
& $py -B -m realtime.prepare_musetalk sun
& $py -B -m realtime.cli musetalk sun --optimized --check
$d = "local_models/tmp/chat/sun4090-opt-b4"
New-Item -ItemType Directory -Force -Path $d | Out-Null
& $py -B -u -m realtime.cli musetalk sun --optimized --batch-size 4 --events $d 2>&1 | Tee-Object "$d/server.log"
```

首次启动从本地 MuseTalk 的 data/video 和 data/audio 读取同名 MP4 和 WAV。按 25 FPS 提取视频帧，使用 LiveTalking 的 S3FD 检测、Face Parsing 和 VAE 缓存人物。采用官方视频原有动作，使用参考 WAV 前 8 秒生成 16 kHz 单声道音色提示。合成回复时不播放原始音轨。此预处理沿用项目裁剪规则，未套用官方脚本的 bbox_shift。备选素材为 `yongen`，切换时也要将客户端人物 ID 改为 `musetalk_yongen_v1`。

打开 http://127.0.0.1:8010/index.html ，留空人物 ID 与参考音频，点击“开始连接”，选 Chat LLM 后输入问题。该入口接收文字，每次请求独立。客户端勾选“打断”可在说话中途换问题。

### 窗口 B · 固定短句和打断

在仓库根目录另开 PowerShell。下列命令会向已配置的 LLM 发送测试文本。首轮开始播放约一秒后自动打断。每组至少重复三次，并分别记录首次和后续请求的结果。

```powershell
$py = ".\local_models\envs\livetalking\python.exe"
$d = "local_models/tmp/chat/sun4090-opt-b4"
$out = Join-Path $d (Get-Date -Format "yyyyMMdd-HHmmss-fff")
New-Item -ItemType Directory -Path $out | Out-Null
Set-Content "$out/prompt.txt" "请只回复这一句话：欢迎你来体验数字人对话测试。" -Encoding utf8
$env:CIVAL_INTERRUPT_TEXT = "请只回复这一句话：好的，我们换个话题聊聊吧。"
& $py -B eval/e2e/run_live_e2e_client.py --case E2E-03 --avatar musetalk_sun_v1 --tts cosyvoice --base-url http://127.0.0.1:8010 --duration 40 --min-requests 2 --prompt-file "$out/prompt.txt" --out $out --service-events "$d/service_events.jsonl" --track-tts-segments
& $py -B eval/tools/chat_fluency.py $out | Tee-Object "$out/fluency.json"
```

原生对照时先在窗口 A 按 Ctrl+C，两个窗口的 `$d` 均改为 `local_models/tmp/chat/sun4090-base-b4`，启动命令去掉 `--optimized`。完成后可单独尝试优化版 Batch Size 8。开放问答另测，避免把固定短句的结果当成长期对话表现。

请回传 GPU 型号、驱动版本、Git 提交号、LLM 型号、启动参数，以及每组的 `server.log`、`service_events.jsonl`、优化版的 `mouth_playback.jsonl` 和各轮的 `client_metrics.json`、`fluency.json`。检查日志并移除敏感信息。关注首轮音画均到时间、打断到新声音、最长有声间隔、实际新口型占比和最长断帧。CosyVoice 的分块 RTF 见日志中的 `yield speech len`，汇总时按各块语音时长加权，排除预热和取消的请求。首响目标 ≤1.5 秒，打断恢复目标 ≤1 秒，客户端视频目标 ≥25 FPS。

原生调度没有逐段入队标记，测试时省略 `--track-tts-segments`。最长有声间隔按客户端收到的 RMS 达到 262 的音频块之间的时间差计算，包含自然停顿和网络抖动。打断后的旧声尾长是新回复开始标记之前最后一个有声块的估计值，不能证明旧任务已完成取消。

## 推理参数与性能对照

实时模式默认使用 `--batch-size 4`。可选值为 1、2、4、8。每个语音段首批最多两帧，最后一批按实际帧数计算。Whisper 在一次窗口中最多处理 24 个输出帧及前后文，隐藏状态切片和 UNet 条件特征留在 GPU 上。相邻窗口仍需分别运行 Whisper 编码器。

视频侧默认使用 PyTorch 常规推理。加 `--cuda-graph` 可在启动时为首批和常规批次捕获 MuseTalk CUDA Graph。本地曾在回放时遇到 CUDA illegal instruction。若日志出现 `MuseTalk inference failed`，应排除该轮测试，关闭视频图并重启服务。模型在同一进程的单个口型推理线程中使用，不能在多个推理线程之间并发复用图的输入输出。

聊天线程在排队文本达到 2 段时等待，PCM 读取线程在积压达到 50 块时暂停读取。音视频配对队列容量是 10 帧。这些限制针对实时聊天路径，直接上传音频和手动发送朗读请求仍使用上游入口。CosyVoice2 在每次请求开始时恢复原始流式步长，避免预热和上一句的步长影响下一句。

关闭占用显存的服务后，在仓库根目录运行下列对照。以下使用已准备好的 sun 缓存。脚本校验 Whisper 特征和解码图像，计时范围包括口型网络、解码和返回 CPU，不含 Whisper、TTS、LLM 或 WebRTC。

```powershell
$py = ".\local_models\envs\livetalking\python.exe"
$avatar = "musetalk_sun_v1"
& $py -B eval/tools/bench_realtime_muse.py $avatar
& $py -B eval/tools/bench_realtime_muse.py $avatar --graph
& $py -B eval/tools/bench_realtime_muse.py $avatar --channels-last
```

会话结束后，`mouth_playback.jsonl` 的 `inferred_frames` 统计实际网络输出数量，包含算完时已错过播放时间的帧。`unet_vae_seconds` 统计口型批次总耗时，含设备同步和返回 CPU 的时间。评估用户实际看到的效果时，同时检查 `fresh_frames`、`late_frames` 和录制的视频。

## 可选的预生成动作模式

在仓库根目录运行。首次使用会根据素材包的人像和参考 WAV 生成一段中性嘴型的 LivePortrait 动作，再计算 MuseTalk 的逐帧特征。准备时需要独占模型显存，先关闭旧的本地数字人服务。后续按照片、录音内容和缓存版本复用。动作是往返循环，与本轮回答的语义无关。

```powershell
$py = ".\local_models\envs\livetalking\python.exe"
& $py -B -m realtime.prepare p1
& $py -B -m realtime.cli realtime p1 --check
& $py -B -m realtime.cli realtime p1 --events local_models/tmp/chat/run01
```

可将 p1 替换成 p2。直接启动时也会自动准备缺少的缓存。单独的 --check 只检查已生成的缓存、素材及应用入口。原有 liveportrait 和 musetalk 模式保留。

在 eval/e2e/.env 或 eval/.env 设置 E2E_API_KEY、E2E_BASE_URL、E2E_MODEL。页面 http://127.0.0.1:8010/index.html 连接 WebRTC 后选择 Chat LLM，留空 Avatar ID 使用启动时加载的人物。文本发往配置的 LLM 服务，声音和人像在本地处理。退出时在服务终端按 Ctrl+C。

## 短测

另开终端，选择和服务相同的目录。每组评测使用新目录，避免覆盖之前的客户端文件。下例会发起真实的模型调用。

```powershell
$py = ".\local_models\envs\livetalking\python.exe"
$d = "local_models/tmp/chat/run01"
Set-Content "$d/prompt.txt" "请只说一句约十五个汉字的中文问候，句中不要使用标点。" -Encoding utf8
$avatar = & $py -B -c "from realtime.cli import assets; from realtime.prepare import cache_id; print(cache_id('p1', *assets('p1', 'liveportrait')[:2]))" | Select-Object -Last 1
& $py -B eval/e2e/run_live_e2e_client.py --case E2E-03 --avatar $avatar --tts cosyvoice --base-url http://127.0.0.1:8010 --min-requests 2 --duration 28 --prompt-file "$d/prompt.txt" --out $d
```

client_metrics.json 记录客户端的首音、视频和恢复时间。service_events.jsonl 中 tts_first_pcm 从 TTS 请求发起开始计时，server_first_tts_audio_frame 从用户请求到达开始计时，二者不能相加。会话断开后查看 mouth_playback.jsonl。fresh_frames 是新生成的口型帧，reused_frames 是按 GPU 速度主动复用的帧，late_frames 是推理未赶上播放期限而用上一张脸或中性脸代替的帧。三项合计为 speech_frames。客户端接收帧率包含空闲动作，不能用于推算模型吞吐。短测完成仍需检查音频停顿和口型自然度。

实时模式沿用 LiveTalking 的 16 kHz PCM、25 FPS 输出和每视频帧两块音频的配对。中断后，已发送的 WebRTC 数据仍可能播放，已提交的 GPU 任务也可能继续运行至当前批次结束。

### 打断后的吸气动作

`realtime`、`echomimic` 和开启 `--optimized` 的 MuseTalk 默认启用。说话中被打断并进入静音时，画面用一帧缓和口型切换，随后头部和肩膀轻抬、回落。25 FPS 下共 14 帧（约 0.56 秒）。动作叠加在原有待机或倾听画面上，不添加声音。新回复可以立即开口。播放日志中的 `interrupt_inhales` 记录触发次数。

启动前在 PowerShell 设置 `$env:CHAT_INHALE_STRENGTH = "0.7"` 可减弱动作。默认值为 1，范围 0 到 2，设为 0 关闭。效果依赖人脸框对肩部位置的估计，复杂背景或侧身镜头建议先降低强度。

EchoMimic 角色包可附带独立的 `interrupt_inhale.mp4`，尺寸和帧率须与角色一致，长度为 5 帧至 2 秒。构建时在 spec 的 `interrupt_inhale` 字段填写视频路径。专用片段只在静音时播放一次，新语音会立即接管。强度 1 以上按原片播放，0 到 1 之间控制混合比例。缺少片段时自动使用程序动作。

P2 近景版使用 `python -B -m realtime.cli echomimic p2 --avatar echomimic_p2_close_v1`，其中吸气片段为 19 帧，持续 0.76 秒。

P1 男性近景包使用 `python -B -m realtime.cli echomimic p1`。16 帧动作来自 `outputs/inhale/p1/48.mp4` 的第 9 至 24 帧（从 0 开始）。项目根目录下用 LiveTalking Python 运行 `-m integrations.echomimic.inhale_assets --build P1` 可重新生成素材。成品的安装路径和验证命令见 [工作台说明](LiveTalking实验台.md)。专用片段在切入时估算一次头部角度，匹配不可靠时沿用原始姿态。

用 `python -B -m integrations.echomimic.scale_motion 输入.mp4 输出.mp4 --strength 0.45 --eyes 154 153 276 192 --start 9 --length 16` 可以单独做离线减幅。眼部坐标仅适用于当前 P1 构图。参数控制相对首帧保留的估计位移，眼睑局部变化单独保留。这和播放时的透明度混合不同。
