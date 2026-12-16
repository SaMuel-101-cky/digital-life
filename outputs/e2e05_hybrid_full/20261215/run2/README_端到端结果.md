# E2E-05 融合端到端结果

## 链路

Qwen Chat、CPU emotion2vec、CosyVoice2 零样本语音、LiveTalking WebRTC、LivePortrait/JoyVASA 姿态与眉眼、MuseTalk V1.5 嘴周融合。LivePortrait 的嘴部表情点固定到源图，MuseTalk 中心使用全强度，边缘保留柔化。眼部表达锁定，头部运动权重为 0.35。男女分别设置嘴周区域。

## 测试结果

| 人物 | 长测 | 完整回复 | 接收帧率 | 平均首段音画就绪 | GPU 峰值 | 打断轮次通过 |
|---|---|---:|---:|---:|---:|---:|
| P1 男性 | 210 秒完成 | 6 | 25.03 FPS | 15.39 秒 | 14.90 GiB | 4/5 |
| P2 女性 | 210 秒完成 | 7 | 25.00 FPS | 14.27 秒 | 14.59 GiB | 2/5 |

打断的 10 轮均记录到了恢复后的首音频和首视频帧。未通过的轮次均出现 `reply_audio_not_finished`，发生在 60 秒窗口内的后续回复尚未播完时。套件按完整轮次判定，因此整体退出码为 1。

接收 FPS 是 WebRTC 播放帧率，包含等待期间的静态画面。融合渲染需要额外时间，当前首段音画等待较长。眼部锁定会抑制眨眼。画面仍需人工检查嘴周边缘和口型同步。

## 文件

- P1/P1_E2E05_hybrid_long.mp4、P2/P2_E2E05_hybrid_long.mp4 为按客户端接收时间重建的有声回放，均通过 FFmpeg 全片解码。
- 各人物目录的 suite.json、metrics.csv、suite.log 和服务日志记录测试结果。
- suite.json 的各轮 path 指向保留原始 WebRTC 媒体、事件及 GPU 采样的目录。
- speech_inspection.png 为长测说话片段抽帧。

首次尝试因受限环境无法连接 DashScope 失败，记录保留在 run1。本次 run2 已完成联网长测与打断测试。
