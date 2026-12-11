# CosyVoice 正常路径验证记录

日期：2026-12-11。分支：codex/cosyvoice-integration；基线：main@1671869。

## 环境

- 本地资源根目录：D:/staff_cky/digital-life。
- GPU：NVIDIA GeForce RTX 3080 Ti Laptop GPU，16384 MiB。
- CosyVoice：Python 3.10.22、PyTorch 2.3.1+cu121；本机 ONNX Runtime 1.18.0 使用 CPU Provider，主模型使用 CUDA。
- LiveTalking：Python 3.12.16、PyTorch 2.9.1+cu128。
- 使用已有本地模型和 WeText 资源，没有安装新依赖或下载权重。

## 结果

- 自动化测试：16 项全部通过，命令见整合说明。
- 真实 LiveTalking 插件注册检查通过；上游源码没有落盘改动。
- instruct2：输出 79360 字节 PCM，2.48 秒，单次首 PCM 约 3249.8 ms。
- zero-shot：输出 122880 字节 PCM，3.84 秒，单次首 PCM 约 3261.5 ms；PCM RMS 1346.8，非静音。
- instruct2 + Wav2Lip + WebRTC：解码视频 230 帧、音频 456 帧，其中非静音 124 帧。
- 最终 zero-shot + Wav2Lip + WebRTC：解码视频 354 帧、音频 703 帧，其中非静音 169 帧。

首 PCM 记录包含本次请求的参考音频处理和冷启动影响，只是连通性实测，不作为稳定性能基准。视频帧总数不是 FPS 测量；没有据此判断音质、口型同步或交互延迟达标。

本机原始 WAV、JSON 和进程日志在工作区忽略目录 local_models/results/cosyvoice-integration/ 下。演示使用 9881 TTS 端口与 8013 LiveTalking 端口，Echo 可用；Chat 和 ASR 不在本次验收范围。

## 范围与后续

经独立代码审查，首响应取消的锁释放、模型异常后的安全恢复仍需实现。用户明确要求本阶段先保证正常运行，其余记入文档。完整清单见 [待办](CosyVoice待办.md)，启动方式见 [整合说明](CosyVoice整合.md)。
