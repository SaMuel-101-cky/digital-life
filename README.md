# Digital Life 数字人实验项目

项目用 LiveTalking 把文本对话、语音合成和数字人视频驱动接到同一个 WebRTC 客户端。用 [E2E 配置](eval/e2e/e2e_cases.json) 切换七组方案，比较首响应、打断后恢复、接收帧率和显存占用。测试从客户端提交文本开始，到本机收到音视频为止，不含麦克风采集、语音识别和设备实际播放延迟。

**第一次运行建议从 E2E-03 开始。** 先用 Echo 查看启动参数，再做单句连通性检查，最后运行 Chat。已部署的同事可直接跳到[运行 E2E-03](#运行-e2e-03)。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| [eval/](eval/README.md) | 统一实验入口、计时、WebRTC 客户端、GPU 采样及单模块测评 |
| [eval/models/](eval/models/README.md) | Excel 01–10 单模块复测和数据归档 |
| [eval/e2e/e2e_suite.py](eval/e2e/e2e_suite.py) | 合并公共参数和方案配置，安排长测、打断轮次并汇总结果 |
| [eval/e2e/run_live_e2e_case.py](eval/e2e/run_live_e2e_case.py) | 管理每轮的 LiveTalking 进程、客户端和显存采样 |
| [eval/e2e/run_live_e2e_client.py](eval/e2e/run_live_e2e_client.py) | 发送请求、关联回复事件、录制音视频并计算延迟 |
| [integrations/](integrations/) | CosyVoice 适配器、LivePortrait 渲染后端及配置 |
| [serve_cosyvoice.py](serve_cosyvoice.py) · [serve_openvoice.py](serve_openvoice.py) | 独立语音服务，按方案启动其中之一 |
| [liveportrait_worker.py](liveportrait_worker.py) · [echomimic_worker.py](echomimic_worker.py) | 为 05、06 分段生成视频，共用 [渲染服务](avatar_render_service.py) |
| [tests/](tests/) · [docs/](docs/) | 自动化测试、环境部署和集成说明 |
| `LiveTalking/` · `local_models/` · `test_assets/` | 本地上游源码、环境、权重和输入文件，克隆后需单独准备 |

## 选择实验

| 编号 | 视频驱动 | 语音合成 | 需提前启动的本机服务 |
| --- | --- | --- | --- |
| E2E-01 | Wav2Lip | Edge-TTS | 无，需联网 |
| E2E-02 | Wav2Lip | CosyVoice 2 | 9881 |
| E2E-03 | MuseTalk | CosyVoice 2 | 9881 |
| E2E-04 | MuseTalk | GPT-SoVITS | 9880，提供兼容的 `/tts` 接口 |
| E2E-05 | FasterLivePortrait / JoyVASA | 显式选择 | 所选语音服务和 9871 |
| E2E-06 | EchoMimic V2 Acc | 显式选择 | 所选语音服务和 9872 |
| E2E-07 | MuseTalk | OpenVoice V2 + MeloTTS | 9883 |

01、02 用作历史基线。比较语音时固定 MuseTalk，运行 03、04、07。比较视频时固定语音，运行对应的 MuseTalk 方案和 05、06。各组依次运行，避免其他推理进程影响整卡显存和延迟。

## 准备环境

所有示例都在 Windows PowerShell 或 PowerShell 7 的项目根目录执行。各窗口使用相同的工作目录。

1. 根据[部署手册](docs/RTX3080Ti_全新电脑_模型部署与实验执行手册.md)核对上游版本，准备 Git、NVIDIA 驱动、`nvidia-smi` 和各模型的 Python 环境。LiveTalking 放在根目录，其余上游代码按 `local_models/repos/tts/`、`avatar_animation/`、`emotion/` 分类。各环境放在 `local_models/envs/` 下。
2. 按[测评环境说明](eval/README.md)核对计时依赖。03 需要本地 `musetalk_e2e` 头像和 [CosyVoice 服务](docs/CosyVoice整合.md)。检查 [e2e_cases.json](eval/e2e/e2e_cases.json) 中对应方案的依赖路径。Chat 模式下 02–07 默认还需 `emotion` 环境、emotion2vec 权重及配置中的情绪音频。
3. 运行 Chat 前，确认本地 `eval/e2e/.env` 或已有的 `eval/.env` 中配置了 `E2E_API_KEY`、`E2E_BASE_URL` 和 `E2E_MODEL`。系统同名环境变量优先。Echo 跳过 LLM 和情绪推理，可先用它排查本地链路。

```powershell
if (-not (Test-Path .\eval\e2e\.env) -and -not (Test-Path .\eval\.env)) {
    Copy-Item .\eval\e2e\.env.example .\eval\e2e\.env
}
```

## 运行 E2E-03

**第一步，在启动服务前预览命令。** `-DryRun` 只检查部分配置并打印计划，不启动模型或请求云端接口。它不能验证权重、服务或 WebRTC 连接是否正常。

```powershell
.\eval\e2e\run_e2e.ps1 -CaseId E2E-03 -Mode echo -Step long -DryRun
```

**第二步，在窗口 A 启动语音服务并保持运行。** 如果服务已就绪，可跳过启动。

```powershell
.\local_models\envs\cosyvoice\python.exe -B .\serve_cosyvoice.py --local-root $PWD
```

**第三步，在窗口 B 确认服务就绪，再发送一句话。** 检查健康状态中 `ready` 为真且 `busy` 为假。脚本会自行启动 LiveTalking 和本机客户端，保持 18014 端口空闲，无需另外打开网页。

```powershell
Invoke-RestMethod http://127.0.0.1:9881/health
.\eval\e2e\run_live_e2e_case.ps1 -CaseId E2E-03 -Model musetalk -Avatar musetalk_e2e -Tts cosyvoice -TtsServer http://127.0.0.1:9881 -Mode echo -Port 18014 -DurationSeconds 45 -MinRequests 1 -SingleRequest -PromptFile .\eval\e2e\prompts\echo_smoke.txt
```

单句记录在 `local_models/results/eval/`。检查最近一轮的 `run.json` 和音视频。服务报错时先看 `server.stderr.log` 和 `client.log`。

**第四步，在窗口 B 运行 Chat。** 确认本机已配置可信的模型接口。实际运行会多次调用该接口，可能产生费用。

```powershell
.\eval\e2e\run_e2e.ps1 -CaseId E2E-03 -Mode chat -Step both
```

默认先长测 210 秒，再做 5 轮独立的 60 秒打断测试。只测长对话用 `-Step long`，只测一次打断用 `-Step interrupt -Rounds 1`。每轮会重启测评用 LiveTalking，实际用时还包括服务启动和清理。

## 切换视频方案

05、06 建议显式传 `-SelectedTts cosyvoice`、`gpt-sovits` 或 `openvoice`，这样无需读取本机工作簿。以下示例沿用窗口 A 的 CosyVoice。窗口 C 启动对应视频服务，窗口 B 检查健康状态后执行测试。完成 05 后退出 9871 服务再测 06。

```powershell
# 05 · 窗口 C
.\local_models\envs\liveportrait\python.exe -B .\liveportrait_worker.py --port 9871 --renderer torch --warmup
# 05 · 窗口 B
Invoke-RestMethod http://127.0.0.1:9871/health
.\eval\e2e\run_e2e.ps1 -CaseId E2E-05 -SelectedTts cosyvoice -Step long
```

```powershell
# 06 · 窗口 C
.\local_models\envs\echomimicv2\python.exe -B .\echomimic_worker.py --port 9872
# 06 · 窗口 B
Invoke-RestMethod http://127.0.0.1:9872/health
.\eval\e2e\run_e2e.ps1 -CaseId E2E-06 -SelectedTts cosyvoice -Step long
```

更多选项见 [E2E 操作指南](eval/e2e/E2E操作指南.md)和 [LivePortrait 调试说明](README-liveportrait.md)。

## 查看结果与排查问题

统一入口每批写入 `local_models/results/e2e/<方案>/<模式>-<时间戳>/`。先看 `suite.json` 的实际配置和各轮状态，再看 `metrics.csv` 的失败原因和统计值。单轮目录中有 `run.json`、`client_metrics.json`、服务端事件、GPU 采样和音视频录制。

- **首响应**取每次请求首声、首画中较晚的到达时间，再求均值。LLM 首字和服务端首音都从服务端收到请求起算，不能直接相加。
- **打断恢复**统计完成轮从打断到收到新回复声音的时间。比较时同时报告完成轮数和尝试轮数，失败项不要填零。
- **接收 FPS** 包含待机画面。05、06 会缓存语音后分段渲染，生成耗时见视频服务日志。即使状态为 `completed`，仍要回看说话片段，检查人脸完整性、画面冻结和口型同步。

## 开发验证

按环境分别运行。第一组依赖本机 LiveTalking，第二组使用包含 FastAPI 的 CosyVoice 环境。单元测试不能代替真实 GPU 和 WebRTC 联调。

```powershell
.\local_models\envs\livetalking\python.exe -B -m unittest tests.test_e2e_suite tests.test_e2e_recovery tests.test_avatar_eval tests.test_module_results tests.test_liveportrait_integration tests.test_cosyvoice
.\local_models\envs\cosyvoice\python.exe -B -m unittest tests.test_cosyvoice_service
```
