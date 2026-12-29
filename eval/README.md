# 数字人模型补丁与测评

来源为远程 [feature/deployment_test@1e964f1](https://github.com/SaMuel-101-cky/digital-life/tree/1e964f1a49912f3f3f88e52b618e52e4ff65cf9d/docs/migration/E_AI)。本目录把同事的 avatar_bench 工具迁入当前项目结构；原始来源与哈希见 [SOURCE.json](SOURCE.json)。环境、权重、素材与历史结果不进入此目录。

## 目录

| 入口 | 用途 |
|---|---|
| apply_patches.py | 五个上游仓库的固定提交检查、补丁预检和安装 |
| patches/ | LiveTalking/Wav2Lip、LivePortrait、MuseTalk、SadTalker、EchoMimic V2 计时补丁 |
| [e2e/](e2e/E2E操作指南.md) | 七组长测、打断测评、WebRTC 客户端、情绪分类和 GPU 采样 |
| [models/](models/README.md) | Excel 01–19 的单模块性能测评和证据归档 |
| tools/ | 微基准、口型融合校验、动作对比和回看视频生成等辅助脚本 |
| e2e/prepare_musetalk_avatar_from_w2l_frames.py | 将已有 Wav2Lip 帧制备成 MuseTalk Avatar |
| cival_e2e_events.py | 由补丁使用的请求/阶段计时 helper |
| install_e2e_service_timing.py | 补丁工具的 LiveTalking 单模型兼容入口，不再安装旧 CosyVoice 文件 |

## 安装补丁

以下命令从包含 eval 的仓库目录执行。独立 worktree 的代码可使用另一目录中的现有本地资源：

~~~powershell
$localRoot = (Get-Location).Path  # 资源在其他位置时改为该项目根目录
$py = "$localRoot/local_models/envs/livetalking/python.exe"
& $py -B ./eval/apply_patches.py --local-root $localRoot
& $py -B ./eval/apply_patches.py --local-root $localRoot --apply
~~~

默认仅检查；加 --apply 才修改上游源码。可用 --models LivePortrait MuseTalk 选定模型。工具先预检所有选中仓库及 helper，再写入；补丁已存在时跳过，不覆盖其他工作区改动。不匹配固定 HEAD 或存在补丁冲突时会拒绝安装，需人工比对；不要强行 reset。

LiveTalking 的补丁保留请求关联、LLM/首音频/首视频、视频事件传递和 Wav2Lip 计时。迁移时去掉了旧 CosyVoice 注册和 .gitignore 改动，继续使用本仓库已有插件。helper 安装到 LiveTalking/cival_e2e_events.py，新插件只在测评环境开启时增加 TTS 阶段事件。

这些补丁包含 CUDA synchronize 与日志，可能改变性能；应在结果中记录启用补丁。它们不会自动把离线 LivePortrait/SadTalker/EchoMimic 变为实时后端。EchoMimic 的 Windows 依赖清单仅作归档，安装仍需核对固定环境。

## 单轮调试与 Echo 连通性检查

GPU 采样优先使用 `pwsh`，找不到时使用 Windows PowerShell（`powershell.exe`）。

先按 [CosyVoice 说明](../docs/CosyVoice整合.md) 启动 9881 TTS 服务。运行测评时不要同时运行另一个演示或模型任务，以免显存占用影响测量。

~~~powershell
./eval/e2e/run_live_e2e_case.ps1 -CaseId E2E-02 -Model wav2lip -Avatar wav2lip256_avatar1 -Tts cosyvoice -LocalRoot $localRoot -Mode echo -PromptFile ./eval/e2e/prompts/echo_smoke.txt -DurationSeconds 45 -MinRequests 1 -SingleRequest -Port 8014
~~~

此入口不调用 LLM。启动器默认 batch_size=4，可用 -BatchSize 修改。先用 -DryRun 查看启动命令和资源目录。测试完成会关闭它自己创建的 LiveTalking 和采样进程，外部 TTS 服务保持运行。

## E2E 批量长测与打断

在项目根目录运行。先按 [E2E 操作指南](e2e/E2E操作指南.md) 准备头像、情绪模型和语音服务。Chat 读取系统环境变量和 `eval/e2e/.env`，新文件不存在时才回退至 `eval/.env`。实际运行会调用已配置的模型接口，可能产生费用。

~~~powershell
./eval/e2e/run_e2e.ps1 -CaseId E2E-03 -Step both -DryRun
./eval/e2e/run_e2e.ps1 -CaseId E2E-03 -Step both
~~~

默认配置见 [e2e_cases.json](e2e/e2e_cases.json)。`both` 先长测 210 秒，至少 5 次请求，再独立运行 5 轮打断，每轮 60 秒。05、06 长测还要求至少 5 条完整回复。只运行一次打断用 `-Step interrupt -Rounds 1`。单轮调试入口的默认时长和请求数不适用于批测。

检查每轮的 `status` 和 `failures`，同时报告打断完成数和尝试数。接收帧率包含待机画面。DataChannel 事件可帮助关联音视频时间，口型同步需另行回看。

## 离线模型与素材

所有单模块编号、选项与回填字段见 [单模块性能测试](models/README.md)。

~~~powershell
& $py -B ./eval/models/run_avatar_suite.py --local-root $localRoot --cases 01 03 09 02 --runs 3 --label M3080TI
~~~

suite 的启动环境是 LiveTalking，各离线子任务直接调用各自环境的解释器。默认素材在 test_assets/video/{portrait.png,speech.wav,driving.mp4}；用 --assets-root 覆盖。要求 FFmpeg/ffprobe、nvidia-smi 可用。Wav2Lip 01 在这里通过上传 WAV 测量，不使用离线 avatar_bench 的模型分支。

单独运行离线模型时，使用对应模型环境：

~~~powershell
& "$localRoot/local_models/envs/liveportrait/python.exe" -B ./eval/models/avatar_bench.py 03 --repo "$localRoot/local_models/repos/avatar_animation/LivePortrait" --source "$localRoot/test_assets/video/portrait.png" --drive "$localRoot/test_assets/video/driving.mp4" --runs 3 --label M3080TI
~~~

avatar_bench 支持 02/03/04/09。直接运行 EchoMimic 04 时需通过 `--echo-config` 指定模型推理配置，图像、音频和姿态使用上游脚本的默认示例。MuseTalk Avatar 制备帮助如下。

~~~powershell
& $py -B ./eval/e2e/prepare_musetalk_avatar_from_w2l_frames.py --help
~~~

制备会新建目标 Avatar，拒绝覆盖；模型和检测器权重应事先准备齐。此次迁移没有执行制备或下载权重，也没有宣称全部模型均完成推理测试。

## 输出与限制

E2E 结果默认写到代码仓库的 `outputs/e2e/`。批测按组合编号分目录，单轮调试、独立采样和正式请求测量写到 `outputs/e2e/single/`，男女素材补测写到 `outputs/e2e/man-woman-dataset/`。独立入口可用 `-OutputRoot` 或 `--output-root` 指定输出路径。单模块批次输出到 `local_models/results/modules/`。

E2E 输出含 run.json、client_metrics.json、service_events.jsonl、client_events.jsonl、录音 WAV、视频 MP4、帧时间 CSV、GPU CSV/summary 和服务日志。来源仓库 HEAD/工作区差异哈希、GPU 身份、模式和批量参数随记录归档。离线输出含 environment.txt、command.json、inference.log、gpu.csv、summary.csv；加载/生成阶段的 CIVAL_METRIC 保留在原始日志里。

显存采样是整张 GPU 的占用，包含其他进程，不是单模型显存；Windows shared 计数器不可用时会注明，不伪造数字。measure_e2e 的 E2E-05/06 只包装用户提供并阻塞至测量完成的请求脚本，不把离线生成后播放算作实时。

之前延期的 CosyVoice 服务异常恢复仍见 [待办](../docs/archive/CosyVoice待办.md)。

## 历史迁移记录

[对接记录](../docs/archive/数字人测评对接记录.md) 保留了早期联调问题。复测请以当前配置、启动命令和该批次日志为准。

## LivePortrait 分段后端

E2E-05 和 E2E-06 可通过 `e2e/run_e2e.ps1` 分别测试 FasterLivePortrait / JoyVASA 和 EchoMimic V2 Acc。先手动启动 TTS 和对应的视频 worker，再用 `-SelectedTts cosyvoice` 固定为 E2E-03 的 TTS 配置。`-DryRun` 只预览参数。运行命令和分段生成口径见 [E2E 操作指南](e2e/E2E操作指南.md)。
