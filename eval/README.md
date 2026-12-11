# 数字人模型补丁与测评

来源为远程 [feature/deployment_test@1e964f1](https://github.com/SaMuel-101-cky/digital-life/tree/1e964f1a49912f3f3f88e52b618e52e4ff65cf9d/docs/migration/E_AI)。本目录把同事的 avatar_bench 工具迁入当前项目结构；原始来源与哈希见 [SOURCE.json](SOURCE.json)。环境、权重、素材与历史结果不进入此目录。

## 目录

| 入口 | 用途 |
|---|---|
| apply_patches.py | 五个上游仓库的固定提交检查、补丁预检和安装 |
| patches/ | LiveTalking/Wav2Lip、LivePortrait、MuseTalk、SadTalker、EchoMimic V2 计时补丁 |
| run_live_e2e_case.ps1 / .py | 启动专用 LiveTalking、GPU 采样与 WebRTC 测评客户端，归档结果 |
| run_live_e2e_client.py | 请求关联首音频/首视频、FPS、打断恢复和客户端音视频录制 |
| sample_e2e_gpu.ps1 | nvidia-smi 显存/利用率，Windows dedicated/shared 计数器及请求关联 |
| measure_e2e.ps1 | 给 E2E-05/06 外部请求脚本包一层资源采样，不自动提供实时后端 |
| avatar_bench.py | MuseTalk、LivePortrait、EchoMimic V2、SadTalker 离线测评 |
| run_avatar_suite.py | Wav2Lip WAV/WebRTC 和几个离线模型的批量启动 |
| prepare_musetalk_avatar_from_w2l_frames.py | 将已有 Wav2Lip 帧制备成 MuseTalk Avatar，属于准备步骤 |
| cival_e2e_events.py | 由补丁使用的请求/阶段计时 helper |
| install_e2e_service_timing.py | 补丁工具的 LiveTalking 单模型兼容入口，不再安装旧 CosyVoice 文件 |

## 安装补丁

以下命令从包含 eval 的仓库目录执行。独立 worktree 的代码可使用另一目录中的现有本地资源：

~~~powershell
$localRoot = 'D:\staff_cky\digital-life'
$py = "$localRoot/local_models/envs/livetalking/python.exe"
& $py -B ./eval/apply_patches.py --local-root $localRoot
& $py -B ./eval/apply_patches.py --local-root $localRoot --apply
~~~

默认仅检查；加 --apply 才修改上游源码。可用 --models LivePortrait MuseTalk 选定模型。工具先预检所有选中仓库及 helper，再写入；补丁已存在时跳过，不覆盖其他工作区改动。不匹配固定 HEAD 或存在补丁冲突时会拒绝安装，需人工比对；不要强行 reset。

LiveTalking 的补丁保留请求关联、LLM/首音频/首视频、视频事件传递和 Wav2Lip 计时。迁移时去掉了旧 CosyVoice 注册和 .gitignore 改动，继续使用本仓库已有插件。helper 安装到 LiveTalking/cival_e2e_events.py，新插件只在测评环境开启时增加 TTS 阶段事件。

这些补丁包含 CUDA synchronize 与日志，可能改变性能；应在结果中记录启用补丁。它们不会自动把离线 LivePortrait/SadTalker/EchoMimic 变为实时后端。EchoMimic 的 Windows 依赖清单仅作归档，安装仍需核对固定环境。

## 短句 Echo 连通性检查

先按 [CosyVoice 说明](../docs/CosyVoice整合.md) 启动 9881 TTS 服务。运行测评时不要同时运行另一个演示或模型任务，以免显存占用影响测量。

~~~powershell
./eval/run_live_e2e_case.ps1 -CaseId E2E-02 -Model wav2lip -Avatar wav2lip256_avatar1 -Tts cosyvoice -LocalRoot $localRoot -Mode echo -PromptFile ./eval/prompts/echo_smoke.txt -DurationSeconds 20 -MinRequests 1 -SkipInterruption -Port 8014
~~~

此入口不调用 LLM。启动器默认 batch_size=4，可用 -BatchSize 修改。先用 -DryRun 查看启动命令和资源目录。测试完成会关闭它自己创建的 LiveTalking 和采样进程，外部 TTS 服务保持运行。

## 正式 Chat 与打断测评

~~~powershell
./eval/run_live_e2e_case.ps1 -CaseId E2E-02 -Model wav2lip -Avatar wav2lip256_avatar1 -Tts cosyvoice -LocalRoot $localRoot -DurationSeconds 180 -MinRequests 3 -Port 8014
~~~

默认 Chat，复用 LiveTalking 本机配置和 .env；不强制 GLM 模型或阿里云部署。需要覆盖时用 -LlmProvider / -LlmModel。准备好有效 API 配置后再运行；Echo 结果中 LLM 指标为空是正常情况，不能当作完整 Chat 验收。脚本不会输出凭据。

可用 -PromptFile 指定 UTF-8 文本，或不指定以采用同事原始固定提示词。E2E-01～04 的编号保留，模型与 TTS 显式指定；MuseTalk 需先具备对应 Avatar，GPT-SoVITS 需先启动匹配 API 服务并指定 -TtsServer / -RefFile。

默认正式测评要求至少三次有效请求，并在首轮真实播放期间打断。输出太短未实际打断、媒体不覆盖测量末段、解码失败、请求失败、视频不完整或采样器失败，都会记录为失败，不补零当成功。逐请求 FPS 在采集结束后重算。音视频对应基于 DataChannel 事件和接收时间，不能替代人工口型同步判断。

## 离线模型与素材

~~~powershell
& $py -B ./eval/run_avatar_suite.py --local-root $localRoot --cases 01 03 09 02 --runs 3 --label M3080TI
~~~

suite 的启动环境是 LiveTalking，各离线子任务直接调用各自环境的解释器。默认素材在 test_assets/video/{portrait.png,speech.wav,driving.mp4}；用 --assets-root 覆盖。要求 FFmpeg/ffprobe、nvidia-smi 可用。Wav2Lip 01 在这里通过上传 WAV 测量，不使用离线 avatar_bench 的模型分支。

单独运行离线模型时，使用对应模型环境：

~~~powershell
& "$localRoot/local_models/envs/liveportrait/python.exe" -B ./eval/avatar_bench.py 03 --repo "$localRoot/local_models/repos/avatar_animation/LivePortrait" --source "$localRoot/test_assets/video/portrait.png" --drive "$localRoot/test_assets/video/driving.mp4" --runs 3 --label M3080TI
~~~

avatar_bench 支持 02/03/04/09；EchoMimic 04 还需 --echo-config 指向已配置的本地图片、音频和姿态组合。没有完整素材时不要启动推理。MuseTalk Avatar 制备帮助：

~~~powershell
& $py -B ./eval/prepare_musetalk_avatar_from_w2l_frames.py --help
~~~

制备会新建目标 Avatar，拒绝覆盖；模型和检测器权重应事先准备齐。此次迁移没有执行制备或下载权重，也没有宣称全部模型均完成推理测试。

## 输出与限制

默认输出：本机 local_models/results/eval/<case>-<timestamp>/。可用 -OutputRoot / --output-root 指定其他目录。

E2E 输出含 run.json、client_metrics.json、service_events.jsonl、client_events.jsonl、录音 WAV、视频 MP4、帧时间 CSV、GPU CSV/summary 和服务日志。来源仓库 HEAD/工作区差异哈希、GPU 身份、模式和批量参数随记录归档。离线输出含 environment.txt、command.json、inference.log、gpu.csv、summary.csv；加载/生成阶段的 CIVAL_METRIC 保留在原始日志里。

显存采样是整张 GPU 的占用，包含其他进程，不是单模型显存；Windows shared 计数器不可用时会注明，不伪造数字。measure_e2e 的 E2E-05/06 只包装用户提供并阻塞至测量完成的请求脚本，不把离线生成后播放算作实时。

之前延期的 CosyVoice 服务异常恢复仍见 [待办](../docs/CosyVoice待办.md)。

## 对接状态

当前任务按用户要求完成代码对接，实际模型测评交由用户执行。迁移中发现带 DataChannel 的客户端可能等待首次音频前端延迟导入，预热尚未实现；详见 [对接记录](../docs/数字人测评对接记录.md)。不要将本次代码提交视为完整实机测评已通过。

## LivePortrait 分段后端

本地 LivePortrait-adapter 已与当前 TTS 接入整合，可使用 `-Model liveportrait -CaseId E2E-05 -Portrait <人像路径> -WorkerPort 9871`。先手动启动 FasterLivePortrait worker 与 TTS；`-DryRun` 只预览参数。完整启动与分段生成限制见 [LivePortrait 说明](../README-liveportrait.md)。E2E-05 的新内置入口与原 measure_e2e.ps1 外部请求包装器均保留；不要将分段生成的播放 FPS 当作模型实时生成 FPS。
