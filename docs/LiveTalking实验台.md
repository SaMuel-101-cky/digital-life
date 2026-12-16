# LiveTalking 实验台

## 一键启动

双击仓库根目录的 `start_experiment.cmd`。脚本会启动本地控制器，加载官方 sun 的 MuseTalk 实时优化链路，就绪后打开演示页。已经就绪的官方 sun 链路会直接复用。退出演示时可以点击页面上的「停止链路」释放显存。

PowerShell 中可以指定方案、人物和端口。

~~~powershell
.\start_experiment.ps1
.\start_experiment.ps1 -Preset fusion -Demo P2
.\start_experiment.ps1 -Preset E2E-03 -Demo P1
.\start_experiment.ps1 -Preset realtime -Photo "E:\素材\照片.png" -Reference "E:\素材\参考.wav" -TranscriptFile "E:\素材\参考.txt"
.\start_experiment.ps1 -UiOnly -Port 18015
~~~

参考文本使用 UTF-8 文件。使用 `-NoBrowser` 可只启动服务，使用 `-CheckOnly` 可预检文件并查看控制器状态。控制器启动日志保存在 `outputs/experiment_launcher`。脚本会检查当前是否正在播报或录制，再决定能否切换链路。

## 单独启动控制器

在新检出的仓库中，按照根目录 README 准备 LiveTalking 的固定版本及依赖。运行 `eval/apply_patches.py --models LiveTalking --apply` 安装集成补丁，补丁包含实验页面。随后配置本机的 `eval/.env`。实时优化预设还需要单独检出 GitHub 的 `codex/realtime-avatar` 分支，并将该工作目录的绝对路径设置为 `LIVETALKING_REALTIME_WORKTREE`，或传给启动脚本的 `-RealtimeWorktree` 参数。

从仓库根目录启动本地控制器，再打开页面。控制器通过项目的 `eval/.env` 读取 LLM 配置。

~~~powershell
& .\local_models\envs\livetalking\python.exe -B .\run_experiment.py
~~~

打开 `http://127.0.0.1:18014/experiment.html`。默认是 LivePortrait + MuseTalk 融合。上传人物照片、参考录音和对应逐字稿，或者选择本机已有的男女示例，再点击「应用素材并启动链路」。使用 Wav2Lip 或 MuseTalk 时，控制器先生成头像。融合方案会检测正脸，失败时可填写手动裁剪和嘴周区域。切换方案或语音后重新点击启动，控制器会结束上一套服务并加载新组合。

如果端口已被占用，可传入 `--port`。如果本机的 MuseTalk Python 或 FFmpeg 路径不同，可传入 `--musetalk-python` 和 `--ffmpeg`。测试完点击「停止链路」释放显存。

### MuseTalk 实时优化

在实验方案内选择「MuseTalk 实时优化」，再点击启动。该预设使用独立 worktree 中的流式调度、MuseTalk CUDA Graph 和 CosyVoice2 FP16 音色缓存。默认使用官方 `sun` 视频和参考音频，首次启动准备 550 帧的本地缓存。选择「自定义人物」后，可上传照片、录音和逐字稿。控制器先生成中性嘴形的头部动作底图，再缓存 MuseTalk 特征并启动流式回复。自定义底图会循环播放。若工作区路径不同，可设置 `LIVETALKING_REALTIME_WORKTREE`。

对话结束并断开后，指标区会显示上一次会话的新口型帧数和错过播放的口型帧数。可在同一页面切回「融合方案」，继续用上传的肖像和参考录音运行 LivePortrait + MuseTalk 去重影融合。

从已运行的 LiveTalking 首页打开「实验台」也可直接连接服务。这个入口按地址建立 WebRTC 会话。页面会显示服务实际报告的模型、TTS 和 LLM。

## 人物和音色

- 已准备的头像可通过头像 ID 选择。MuseTalk 和 Wav2Lip 服务可用「从照片准备头像」提交原生素材任务，任务完成后重新连接即可使用。
- 控制器会用上传的图片启动新的 LivePortrait 或融合服务。手动连接模式由对应服务提供启动时指定的肖像。
- 连接 CosyVoice2 后，可以上传单声道 16 kHz PCM16 WAV 和准确的参考文本，点击「应用参考音色」。新音色用于该会话后续语音请求。参考录音上限约为 20 秒。
- 「音频驱动」把上传的声音直接送到渲染链路，可单独检查口型。

## 对话和指标

「LLM 对话」显示在线回复全文，并播放由 LiveTalking 送出的音画。「原文朗读」将输入直接送给 TTS。「打断」清空当前播报队列并使正在生成的对话失效。

在线接收帧率取自浏览器 WebRTC 统计，包含静态等待画面。首非静音时间来自每秒一次的音频能量采样。首个回复视频帧通过 LiveTalking 视频轨的事件计时。分段视频服务回传首段渲染及传输耗时。控制器每两秒采样 NVIDIA GPU 使用情况，显示当前显存、利用率和本轮显存峰值。录制按钮保存浏览器收到的有声音画，指标可以单独导出为 JSON。离线页可打开有声视频和对应的评测记录或指标导出。
