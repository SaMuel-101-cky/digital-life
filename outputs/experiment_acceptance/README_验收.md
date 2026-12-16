# LiveTalking 实验台验收

## 后台切换

所有测试都从实验台控制器提交肖像、参考录音和逐字稿，通过预设启动模型与 LiveTalking，向真实 Qwen 发送短问题，检查文字回复事件、WebRTC 视频和非静音语音，再提交打断请求。

| 方案 | 视频驱动 | 语音 | 短问答 |
|---|---|---|---|
| 默认融合 | LivePortrait + MuseTalk 去重影融合 | CosyVoice2 | 通过 |
| E2E-01 | Wav2Lip | Edge TTS 固定音色 | 通过 |
| E2E-02 | Wav2Lip | CosyVoice2 | 通过 |
| E2E-03 | MuseTalk | CosyVoice2 | 通过 |
| E2E-04 | MuseTalk | GPT-SoVITS | 通过 |
| E2E-05 | LivePortrait | CosyVoice2 | 通过 |
| E2E-06 | EchoMimic V2 | CosyVoice2 | 通过 |
| E2E-07 | MuseTalk | OpenVoice + MeloTTS | 通过 |

每个方案的回执保存在同目录的 managed_E2E-01.json 至 managed_E2E-07.json，融合结果为 managed_liveportrait.json。视频帧数包含等待期间的画面，样本用于确认接口连通和媒体到达。

回归测试共通过 35 项，覆盖现有端到端调度、LivePortrait/EchoMimic 视频队列、CosyVoice 服务及打断恢复。

## 浏览器验收

使用上传的女性照片、8 秒参考音频和对应文本从页面启动默认融合方案。浏览器收到 Qwen 的完整文本及 WebRTC 音画，显示各阶段指标，通过页面录制并下载了 36.30 秒的 MP4。录制全片包含音视频流，另提供约 6 秒说话片段 browser_fusion_preview.mp4。

本次实测 LLM 首字 2.64 秒，首段视频生成与传输 23.97 秒，首个回复视频帧事件 30.36 秒，界面接收帧率 25.0 FPS。显存数据为整卡采样，峰值 24007 MiB，截屏时当前显存 14999 MiB。此次为短问答，等待时间包含冷启动后的首次推理开销。

离线页也通过浏览器测试，成功打开既有 210 秒视频和对应 run.json，并显示留档指标。
