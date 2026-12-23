# Digital Life 数字人项目

项目基于 LiveTalking 将文本对话、语音合成和数字人视频驱动接入同一 WebRTC 链路，包含**预生成动作 + 实时 MuseTalk 口型交互链路**（见[交付架构目标](docs/实时数字人交付架构与开发目标.md)）、**多方案本地实验台**以及**单模块与端到端（E2E）评测体系**。E2E 测试从客户端提交文本开始，到本机收到音视频为止，不含麦克风采集、语音识别和设备实际播放延迟。

- **快速体验实验台**：双击根目录 [start_experiment.cmd](start_experiment.cmd) 或运行 `.\start_experiment.ps1`（默认仅打开工作台界面，不预占显存；支持预设方案与「视频驱动 × TTS」自定义组合，确认素材后点击「生成数字人」再启动后台服务），详见[实验台说明](docs/LiveTalking实验台.md)与[本地实时数字人](docs/realtime-chat.md)。
- **新视频驱动模型规划与部署（2025–2026）**：面向 RTX 4090 的候选视频驱动路线见[视频驱动选型与路线规划](docs/数字生命视频驱动选型与路线规划_2025-2026.md)，源码/环境/权重落盘步骤见[新视频驱动模型部署与环境搭建指南](docs/新视频驱动模型部署与环境搭建指南.md)。当前阶段聚焦实时对话链路，**EchoMimic V2 与 EchoMimic V3 均不再继续安排后续单模块测试和 E2E 测试**（两者偏离线/批次半身视频生成，与当前实时交互需求不匹配，现阶段用不上）。
- **首次运行 E2E 测评**：建议从 E2E-03 开始，先用 Echo 查看启动参数并做单句连通性检查，再运行 Chat。已部署的同事可直接跳到[运行 E2E-03](#运行-e2e-03)。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| [realtime/](realtime/) | 实时交互交付链路：流式分句、MuseTalk GPU 批推理、音画调度与动作资产准备 |
| [workbench/](workbench/) · [start_experiment.ps1](start_experiment.ps1) | LiveTalking 多方案本地实验台控制器与一键启动入口 |
| [integrations/](integrations/) | 模型适配器与独立本机服务：`cosyvoice`、`openvoice`、`tts`、`musetalk`、`liveportrait`、`echomimic`、`avatar` |
| [eval/](eval/README.md) | 统一实验入口、计时、WebRTC 客户端、GPU 采样、单模块测评及 `eval/tools/` 辅助分析工具 |
| [eval/models/](eval/models/README.md) | 单模块复测、离线音质/相似度评估（CER/SIM）与证据归档 |
| [eval/e2e/e2e_suite.py](eval/e2e/e2e_suite.py) | 合并公共参数和方案配置，安排长测、打断轮次并汇总结果 |
| [eval/e2e/run_live_e2e_case.py](eval/e2e/run_live_e2e_case.py) | 管理每轮的 LiveTalking 进程、客户端和显存采样 |
| [eval/e2e/run_live_e2e_client.py](eval/e2e/run_live_e2e_client.py) | 发送请求、关联回复事件、录制音视频并计算延迟 |
| [experiments_results/](experiments_results/) | 阶段测评报告、TTS 初筛结论、汇总工作簿与历史归档（`archive/`） |
| [tests/](tests/) · [docs/](docs/) | 自动化测试、环境部署、实时方案说明及历史归档（`docs/archive/`） |
| `LiveTalking/` · `local_models/` · `test_assets/` | 本地上游源码、环境、权重和输入文件，克隆后需单独准备 |
| [local_models/setup_tts_envs.ps1](local_models/setup_tts_envs.ps1) | 为补测 TTS 创建独立的 Conda 前缀并安装推理依赖 |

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

> **阶段测试范围说明**：E2E-06（EchoMimic V2）此前已完成历史测试；当前阶段 **EchoMimic V2 与 EchoMimic V3 均不再继续做新的单模块测试和 E2E 测试**。两者偏向离线/批次半身手势视频生成，在当前实时对话主场景中用不上，继续投入测试意义不大；后续仅在规划离线纪念/寄语短视频等非实时功能时再按需评估。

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

### 新增 TTS 补测环境（初筛入围 4 模型）

经 4 组参考音色零样本克隆初筛（详见[初筛实验结论](experiments_results/TTS补测初筛实验结论.md)），以下 **4 个新增 TTS 模型**进入后续正式性能与 E2E 评测（`CosyVoice 2` 保留作基线对照，继续使用原有 `CosyVoice/` 与 `envs/cosyvoice/`；其余初筛淘汰模型不再作为默认部署项）。

```text
local_models/
  repos/
    tts/                 # 各自保留 .git 的 TTS 上游检出
    avatar_animation/    # MuseTalk、LivePortrait 等上游检出
    emotion/             # 情绪识别上游检出
  envs/                  # 每个推理环境独立的 Conda 前缀
  models/
    tts/                 # 存放新 TTS 权重、tokenizer 和 codec
    avatar_animation/    # 存放新视频驱动模型权重（SoulX-FlashHead、Ditto、EchoMimicV3 等）
  cache/                 # 依赖及模型缓存
  results/               # 本地实验和环境安装日志
```

补测源码放在 `local_models/repos/tts/`。标准版和 RL 版 CosyVoice3 共用一个上游检出与 Conda 环境：

| 单模块编号 | 模型名称 | 对应 E2E / 端口 | 上游检出目录 | Conda 环境 / Python | 固定的上游提交 |
| --- | --- | --- | --- | --- | --- |
| M4090-11 | Fun-CosyVoice3-0.5B-2512 | E2E-10 / 9891 | `CosyVoice3/` | `cosyvoice3` / 3.10 | [06becc8476ae](https://github.com/QwenAudio/CosyVoice/tree/06becc8476ae40d1cb9afe8143e7311e650a301c) |
| M4090-12 | Fun-CosyVoice3-0.5B-2512_RL | E2E-11 / 9892 | `CosyVoice3/` | `cosyvoice3` / 3.10 | [06becc8476ae](https://github.com/QwenAudio/CosyVoice/tree/06becc8476ae40d1cb9afe8143e7311e650a301c) |
| M4090-14 | dots.tts-mf-2steps | E2E-13 / 9894 | `dots.tts/` | `dots-tts` / 3.12 | [4cf7d6b13f42](https://github.com/studio-dots-ai/dots.tts/tree/4cf7d6b13f42066f97784e7d7cf2a9ed5f956997) |
| M4090-15 | VoxCPM2 | E2E-14 / 9895 | `VoxCPM/` | `voxcpm` / 3.12 | [300e4260b509](https://github.com/OpenBMB/VoxCPM/tree/300e4260b509066151d623dc9c0aa922cf82232b) |

在新机器上按表克隆上述上游仓库并检出固定提交。`CosyVoice3` 还需在仓库内执行 `git submodule update --init --recursive`。上游工作树、Conda 环境和权重均由本机管理，适配器位于 [integrations/tts/](integrations/tts/)。

```powershell
# 创建基础 Python + pip 环境并安装入围模型依赖
.\local_models\setup_tts_envs.ps1 -Model cosyvoice3,dots-tts,voxcpm
```

如果本机的 Conda 启动器不可用，用 `-CondaPython <Anaconda 基础环境的 python.exe>` 调用 `python -m conda`。有本地缓存时可加 `-OfflineConda`，需要指定软件源时用 `-CondaChannel` 或 `-CondaForgeChannel`。脚本使用项目目录下的 pip 缓存，并优先复用 `cache/pytorch/` 中对应的 wheel。

- **CosyVoice3**：沿用原有 Windows 环境的做法，从 Conda Forge 安装 PyWorld，并用兼容的 setuptools 构建上游固定的 Whisper 包。
- **dots.tts**：使用项目共用的 PyTorch 2.9.1 / CUDA 12.8，沿用上游推荐的 Transformers 和 NumPy 版本。[Windows 补丁](eval/patches/dots.tts.windows.patch) 延后加载可选的 WeTextProcessing，补测时保持 `--normalize-text` 关闭；如实验要求预先规范化文本，所有参测模型共用同一份处理结果。
- **VoxCPM2**：使用原生 PyTorch CUDA wheel，其 TorchCodec 在 Windows 依赖共享版 FFmpeg 6.1.2。运行前用 `conda activate .\local_models\envs\voxcpm` 加载环境 DLL 路径；若 Windows 无法直接运行 `conda.exe`，可在 PowerShell 通过基础 Python 激活前缀并验证 TorchCodec：

```powershell
$condaPython = "$env:USERPROFILE/anaconda3/python.exe"
$prefix = (Resolve-Path .\local_models\envs\voxcpm).Path
$activation = & $condaPython -m conda shell.powershell activate $prefix | Out-String
if ($LASTEXITCODE -ne 0) { throw 'Conda activation failed' }
. ([ScriptBlock]::Create($activation))
& (Join-Path $prefix 'python.exe') -c "import torchcodec; print(torchcodec.__version__)"
```

权重按上表链接中的上游说明手动准备并显式指定本地目录。单模块复测已接入 [eval/models/run_avatar_suite.py](eval/models/run_avatar_suite.py)（支持 `--cases 11 12 14 15` 及 [eval/models/tts_quality.py](eval/models/tts_quality.py) 离线 CER/SIM 计算）；E2E 补测（E2E-10/11/13/14，均使用 MuseTalk FP16 且关闭情绪识别，基线对照为 E2E-08）可在对应 TTS 环境中启动本地 16 kHz PCM 服务后运行：

```powershell
# 示例：启动 CosyVoice3 服务并运行 E2E-10（其余模型分别传入 cosyvoice3-rl / dots-tts / voxcpm2）
.\local_models\envs\cosyvoice3\python.exe -B -m integrations.tts.server --tts cosyvoice3
.\eval\e2e\run_e2e.ps1 -CaseId E2E-10 -Mode chat -Step both
```

## 运行 E2E-03

**第一步，在启动服务前预览命令。** `-DryRun` 只检查部分配置并打印计划，不启动模型或请求云端接口。它不能验证权重、服务或 WebRTC 连接是否正常。

```powershell
.\eval\e2e\run_e2e.ps1 -CaseId E2E-03 -Mode echo -Step long -DryRun
```

**第二步，在窗口 A 启动语音服务并保持运行。** 如果服务已就绪，可跳过启动。

```powershell
.\local_models\envs\cosyvoice\python.exe -B -m integrations.cosyvoice.server --local-root $PWD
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

05、06 建议显式传 `-SelectedTts cosyvoice`、`gpt-sovits` 或 `openvoice`，这样无需读取本机工作簿。以下示例沿用窗口 A 的 CosyVoice。窗口 C 启动对应视频服务，窗口 B 检查健康状态后执行测试。（其中 E2E-06 已完成历史测试，当前阶段不再继续对 EchoMimic V2/V3 安排新测试，下方 06 命令保留作复现参考。）

```powershell
# 05 · 窗口 C
.\local_models\envs\liveportrait\python.exe -B -m integrations.liveportrait.worker --port 9871 --renderer torch --warmup
# 05 · 窗口 B
Invoke-RestMethod http://127.0.0.1:9871/health
.\eval\e2e\run_e2e.ps1 -CaseId E2E-05 -SelectedTts cosyvoice -Step long
```

```powershell
# 06 · 窗口 C
.\local_models\envs\echomimicv2\python.exe -B -m integrations.echomimic.worker --port 9872
# 06 · 窗口 B
Invoke-RestMethod http://127.0.0.1:9872/health
.\eval\e2e\run_e2e.ps1 -CaseId E2E-06 -SelectedTts cosyvoice -Step long
```

更多选项见 [E2E 操作指南](eval/e2e/E2E操作指南.md)和 [LivePortrait 调试说明](docs/liveportrait.md)。

## 查看结果与排查问题

统一入口每批写入 `local_models/results/e2e/<方案>/<模式>-<时间戳>/`。先看 `suite.json` 的实际配置和各轮状态，再看 `metrics.csv` 的失败原因和统计值。单轮目录中有 `run.json`、`client_metrics.json`、服务端事件、GPU 采样和音视频录制。

- **首响应**取每次请求首声、首画中较晚的到达时间，再求均值。LLM 首字和服务端首音都从服务端收到请求起算，不能直接相加。
- **打断恢复**统计完成轮从打断到收到新回复声音的时间。比较时同时报告完成轮数和尝试轮数，失败项不要填零。
- **接收 FPS** 包含待机画面。05、06 会缓存语音后分段渲染，生成耗时见视频服务日志。即使状态为 `completed`，仍要回看说话片段，检查人脸完整性、画面冻结和口型同步。

## 开发验证

按环境分别运行。第一组依赖本机 LiveTalking，第二组使用包含 FastAPI 的 CosyVoice 环境。单元测试不能代替真实 GPU 和 WebRTC 联调。

```powershell
.\local_models\envs\livetalking\python.exe -B -m unittest tests.test_e2e_suite tests.test_e2e_recovery tests.test_avatar_eval tests.test_module_results tests.test_liveportrait_integration tests.test_liveportrait_adapter tests.test_cosyvoice tests.test_musetalk_official tests.test_tts_supplement
.\local_models\envs\cosyvoice\python.exe -B -m unittest tests.test_cosyvoice_service tests.test_realtime_chat
```
