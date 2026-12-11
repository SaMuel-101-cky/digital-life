# LiveTalking + FasterLivePortrait + JoyVASA

`LivePortrait-adapter` 上的原型使用 LiveTalking 接收文字或 WAV。TTS 仍由 LiveTalking 执行。适配器按句收集 16 kHz PCM，将该句音频交给本机 FasterLivePortrait 服务。JoyVASA 生成运动数据，FasterLivePortrait 渲染人像，LiveTalking 用原始 PCM 和渲染帧在 WebRTC 中同步播放。

首版面向单会话和单张人像。模型生成期间浏览器显示静态人像。每段最长 12 秒，视频按 25 FPS 播放。首帧等待包含整段模型推理及编码。打断会清理适配器的待播段，已经交给 WebRTC 的帧仍可能短暂播放，模型服务中的当前任务会自然结束。

## 测试准备

- 两个 Python 环境。一个是已跑通 WebRTC 的 LiveTalking 环境，另一个是按 [FasterLivePortrait 上游说明](https://github.com/warmshao/FasterLivePortrait#environment-setup) 安装的环境。当前项目的原版 LivePortrait 环境可能需要另装 FasterLivePortrait 的依赖。
- LiveTalking 启动入口按项目现有的 `2aa3ca11ab48d519997bed3b9a274faaa68c4604` 检查。建议给这次测试单独准备一份 LiveTalking checkout，避免多个服务共用数据库和日志。启动器在内存中注册后端。
- FasterLivePortrait 需要渲染权重、JoyVASA 和 chinese-hubert-base。上游 README 的 JoyVASA 更新说明有下载命令。Windows 还需准备上游要求的 FFmpeg 文件。先在 FasterLivePortrait WebUI 的 **Driving Audio** 用同一张人像和短 WAV 跑通。若已验证的是 TensorRT 环境，下面的 worker 命令加上 `--config configs/trt_infer.yaml`。
- 准备一张正面、单人脸的人像，两个进程使用同一张图片。先用 2–5 秒语音试跑。

## PowerShell 启动

两个窗口都先切到此分支的工作区。变量用自己机器上的绝对路径。每个窗口里各自设置 portrait。

窗口一使用 FasterLivePortrait 环境：

```powershell
$portrait = 'D:\test-assets\portrait.jpg'
$fasterRoot = 'D:\models\FasterLivePortrait'
python .\liveportrait_worker.py --faster-root $fasterRoot --portrait $portrait
```

等 worker 打印监听 9871 后，窗口二使用 LiveTalking 环境：

```powershell
$portrait = 'D:\test-assets\portrait.jpg'
$liveTalkingRoot = 'D:\models\LiveTalking'
python .\run_liveportrait.py --livetalking $liveTalkingRoot --portrait $portrait --transport webrtc --tts edgetts --avatar_id liveportrait --max_session 1 --listenport 8012
```

打开 [本地 LiveTalking 页面](http://127.0.0.1:8012/index.html)，连接后先上传 WAV 或发送 Echo 短句。WAV 能单独验证视频驱动。Echo 还会验证 Edge-TTS，需要联网。确认能看到待机人像，随后能听到语音并看到对应口型。可发两句或用页面打断，观察是否出现旧片段。若推理失败，查看 worker 窗口的错误栈。

`python -B -m unittest test_liveportrait_adapter` 可检查时间轴换算。GPU 推理和浏览器联调需在装好权重后执行。
