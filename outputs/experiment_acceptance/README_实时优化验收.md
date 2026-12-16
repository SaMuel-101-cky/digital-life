# MuseTalk 实时优化验收

- 源分支为 codex/realtime-avatar，提交 4a371cf。演示台在独立 worktree 中加载其 MuseTalk 流式调度、CUDA Graph 和 CosyVoice2 FP16 音色缓存。
- 官方 sun 短问答通过，收到 Qwen 回复文字和 WebRTC 音画，打断接口返回成功。分支记录说话帧 53 帧，其中新口型帧 35 帧，错过播放 18 帧。
- 在同一个控制器切回 LivePortrait + MuseTalk 融合后，真实 Qwen 问答和音画通过。
- 浏览器上传女性肖像、参考 WAV 和逐字稿后，生成 200 帧的动作底图。真实问答后成功从页面下载有声 MP4，并通过 FFmpeg 全片音视频解码。原始浏览器录屏有少量重复时间戳警告。
- 自定义短测显示 LLM 首字 1.41 秒、首次回复视频帧事件 3.64 秒、浏览器接收帧率 25.0 FPS。接收帧率包含静态和复用画面。
