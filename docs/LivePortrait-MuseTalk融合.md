# LivePortrait 与 MuseTalk 嘴部融合

LivePortrait 使用 JoyVASA 生成姿态和眉眼动作，嘴部表情点固定到源图。MuseTalk V1.5 根据同一段语音生成口型，逐帧融合到嘴周。遮罩中心使用完整的 MuseTalk 画面，边缘使用余弦过渡。

## 本地服务

需要本机已有的 LivePortrait、FasterLivePortrait、JoyVASA、MuseTalk V1.5、Whisper 和 VAE 权重。两个模型使用各自的 Python 环境。FFmpeg 需支持 libx264。

从仓库根目录启动 MuseTalk 服务。下面的坐标对应本次男性素材，其他素材需重新测量。

~~~powershell
$root = (Get-Location).Path
$musePython = 'E:\conda_envs\musetalk\python.exe'
$ffmpeg = (Get-Command ffmpeg.exe).Source
& $musePython -B -m integrations.musetalk.server --repo "$root\local_models\repos\avatar_animation\MuseTalk" --port 9873 --box 94 83 220 215 --mouth 157 174 43 29 --feather 0.2 --ffmpeg $ffmpeg
~~~

另开终端启动 LivePortrait。将肖像路径替换为实际文件。

~~~powershell
& .\local_models\envs\liveportrait\python.exe -B -m integrations.liveportrait.worker --portrait $portrait --port 9871 --renderer torch --eye-lock --pose-weight 0.35 --fusion-url http://127.0.0.1:9873
~~~

坐标 `--box` 为初始脸部裁剪框的左、上、右、下。 `--mouth` 为嘴周椭圆的中心坐标和水平、垂直半径，单位为输入视频像素。当前使用上半脸光流估计逐帧变换。眼部锁定会抑制自然眨眼。

## 端到端测试

准备 P1、P2 的 E2E 配置、肖像、参考语音及文本，并按现有 E2E 指南配置 CosyVoice2 和 LLM。配置文件可从 `eval/e2e/e2e_cases.json` 复制，分别设置 E2E-05 的肖像、E2E-03 的参考语音和文本，以及 common 的 emotion_audio。运行脚本会按人物启动和停止本地服务。

~~~powershell
& .\local_models\envs\livetalking\python.exe -B .\eval\e2e\run_hybrid_e2e.py --output .\outputs\e2e\E2E-05\fusion\manual-run --config-dir $configDir --smoke-audio-dir $smokeAudioDir --musetalk-python $musePython --ffmpeg $ffmpeg
~~~

配置文件名为 `P1_e2e05_config.json` 和 `P2_e2e05_config.json`。冒烟音频目录下需有 `P1/speech.wav` 和 `P2/speech.wav`。脚本内的几何坐标针对本次两份素材，使用其他人物时需调整。默认执行长测和五轮打断测试，`--smoke-only` 仅验证本地渲染服务。

短片验证工具位于 `eval/tools/validate_liveportrait_musetalk.py` 和 `eval/tools/render_neutral_lips.py`。测试记录、肖像、参考录音及模型权重保留在本地。
