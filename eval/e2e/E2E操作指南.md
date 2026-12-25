# 两阶段选型与七组端到端实验

## 男女素材性能测试

E2E-08、10、11、13、14 共用 `test_assets/e2e_testset/performance_testset.json`。默认每个短问题运行 2 次，长问题运行 3 次，打断运行 3 次。每组模型、音色和模式共 12 次正式测试，另有 1 次预热。全部组合共 240 次正式测试。

在项目根目录运行以下命令。Chat 使用本机 LLM 配置，Echo 直接播报固定正文。P1 为男性素材，P2 为女性素材。

    python -B eval/e2e/run_supplement_dataset.py
    python -B eval/e2e/run_supplement_dataset.py --case E2E-08 --voice p1 --mode echo

可用 `--dataset-case PERF-SHORT-01` 选择问题，或用 `--repeats 1` 覆盖重复次数。结果保存在 `local_models/results/e2e-man-woman-dataset`。

在项目根目录打开 PowerShell。端到端评估入口是 `eval/e2e/run_e2e.ps1`（单轮调试入口是 `eval/e2e/run_live_e2e_case.ps1`）。已有的 `eval/.env` 仍可使用。

## 汇报与选型

01、02 只保留历史结果。第一阶段按 03、04、07 顺序测试，共用 MuseTalk、同一 LLM、CPU emotion2vec、相同测试文本、情绪音频和授权参考人声。统一用 Chat，建议每组长测一次、打断五次。先核验实际参考音频、FP16、许可和服务配置。不同语音服务按需启动，闲置模型退出以避免影响整卡峰值。

    .\eval\e2e\run_e2e.ps1 -CaseId E2E-03 -Step both
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-04 -Step both
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-07 -Step both

分别回填表 3 第 7、8、17 行。表 4 第 10–12、13–15、22–24 行由三位评审独立填写。I 列自然度只评节奏、连贯性、重音、断句和机械感，不改变 G 列原三项均分。1 分为严重不自然，3 分为明显合成感，5 分为接近真人。无分数留空。

如果使用包含选型页的工作簿，可在 experiments_results/experiments_results.xlsx 的 5_选型汇报 B4 选择 E2E-03、04 或 07，保存后再运行第二阶段。没有选型页时，按下方示例用 -SelectedTts 显式指定语音服务。脚本默认读取 B4，复用该方案的语音服务和参考参数。独立配置文件可用 selected_tts 指定 cosyvoice、gpt-sovits 或 openvoice 覆盖 B4，汇报时务必核对 suite.json 与 B4 一致。B4 改动会联动表内语音名称，改选前请归档旧工作簿，避免把既有结果归给新模型。

    .\eval\e2e\run_e2e.ps1 -CaseId E2E-05 -SelectedTts cosyvoice -Step both
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-06 -SelectedTts cosyvoice -Step both

05、06 写入第 9、10 行。未具备实时接口时保留未测。复用 B4 所选的 MuseTalk 结果作为视频基准。B5 填最终编号，B23 给出选型理由，4060 仅复测最终组合，按需补 MuseTalk 对照。

## OpenVoice V2 + MeloTTS

在项目根目录运行以下命令。本机的 OpenVoice 虚拟环境位于 `local_models/envs/openvoice`，复用同一根目录下 CosyVoice 环境的 Python 3.10 和 PyTorch。搬迁到新机器时，需重建环境并恢复 `local_models/cache/huggingface` 中 MeloTTS 初始化所需的分词器文件。服务从 `local_models/models` 读取中文 BERT 和 WavMark 权重，从 `local_models/envs/gsv/nltk_data` 读取 NLTK 数据。使用已授权的参考人声。

    $env:OMP_NUM_THREADS = '4'
    $env:MKL_NUM_THREADS = '4'
    .\local_models\envs\openvoice\Scripts\python.exe -s -m integrations.openvoice.server --check
    .\local_models\envs\openvoice\Scripts\python.exe -s -m integrations.openvoice.server --reference test_assets/tts/reference_seed/reference.wav

`--check` 检查文件与模块。启动后在另一个 PowerShell 窗口核对 `Invoke-RestMethod http://127.0.0.1:9883/health` 返回 `ready: true` 和 `mode: openvoice-v2-melo`，再运行 E2E-07。MeloTTS 先合成中文语音，OpenVoice 完成整段音色转换后返回 PCM。LiveTalking 复用 `integrations.cosyvoice.launcher` 的 PCM 传输插件，实际模型按 `/health` 和 `suite.json` 识别。

服务启动后可在第二个窗口预热一次语音合成，再运行 45 秒 Echo 短测。短测使用 batch 4、短句和本机 WebRTC 端口。

    $env:OMP_NUM_THREADS = '4'
    $env:MKL_NUM_THREADS = '4'
    Invoke-WebRequest -Uri http://127.0.0.1:9883/tts -Method Post -ContentType 'application/x-www-form-urlencoded' -Body @{text = (Get-Content -Raw -Encoding UTF8 .\eval\e2e\prompts\echo_smoke.txt).Trim()} | Out-Null
    .\local_models\envs\livetalking\python.exe -B .\eval\e2e\run_live_e2e_case.py --case E2E-07 --model musetalk --avatar musetalk_e2e --tts openvoice --mode echo --duration 45 --min-requests 1 --skip-interruption --batch-size 4 --port 18014 --prompt-file eval/e2e/prompts/echo_smoke.txt

## 一次配置

编辑 eval/e2e/.env（已被 Git 忽略，迁移到其他电脑时从 eval/e2e/.env.example 复制）。填 E2E_API_KEY、E2E_BASE_URL、E2E_MODEL。地址填服务商提供的 OpenAI 兼容 API 根地址，不能追加 /chat/completions。默认是阿里云百炼的国内兼容接口和 qwen-plus。换厂商时三项一起更换，服务须支持流式 Chat Completions 和 stream_options.include_usage。系统同名环境变量优先。密钥只写在本机，不要填入 JSON、命令行、截图或报告。只使用可信模型端点与启动器。

## 启动依赖

| 编号 | 组合 | 先准备 |
|---|---|---|
| E2E-01 | Wav2Lip + Edge TTS | 网络可用，无情绪 |
| E2E-02 | Wav2Lip + CosyVoice 2 | 9881 语音服务 |
| E2E-03 | MuseTalk + CosyVoice 2 | 9881 和 musetalk_e2e 角色 |
| E2E-04 | MuseTalk + GPT-SoVITS | 兼容 /tts 的服务，默认 9880，核对参考音频和文字 |
| E2E-07 | MuseTalk + OpenVoice V2 / MeloTTS | 9883 语音服务 |
| E2E-05 | FasterLivePortrait / JoyVASA + 优选 TTS | 优选语音服务和 9871 视频 worker |
| E2E-06 | EchoMimic V2 Acc + 优选 TTS | 优选语音服务和 9872 视频 worker |
| E2E-19 | SoulX-FlashHead Lite + CosyVoice3 常规版 | 9891 语音服务和 9873 视频 worker（无情绪） |
| E2E-20 | SoulX-FlashHead Pro + CosyVoice3 常规版 | 9891 语音服务和 9874 视频 worker（无情绪） |
| E2E-21 | Ditto-TalkingHead + CosyVoice3 常规版 | 9891 语音服务和 9875 视频 worker（无情绪） |

CosyVoice 若已运行且空闲，不要重复启动。否则另开终端运行并保持窗口。

    .\local_models\envs\cosyvoice\python.exe -B -m integrations.cosyvoice.server --local-root $PWD

在 eval/e2e/e2e_cases.json 修改 common 公共参数或单个编号的同名覆盖项。路径相对项目根目录。改视频模型时同步改 model、avatar 和相关资源。改 TTS 时同步改 tts、tts_server 和参考素材。改实验组合后保留原编号对应关系和实际配置快照。外部视频后端仍可用 launcher 指向兼容的 LiveTalking Python 入口，沿用 WebRTC 路由、事件通道和 CIVAL 请求计时。

## 用 CosyVoice 测视频驱动

三个 PowerShell 窗口都从项目根目录启动。第一窗口保持同一个 CosyVoice 服务运行，使用与 E2E-03 相同的语音服务模式和参考素材。

    .\local_models\envs\cosyvoice\python.exe -B -m integrations.cosyvoice.server

第二窗口为本轮选择一个视频 worker。两者使用 `test_assets/video/portrait.png`。EchoMimic V2 默认使用 Acc 权重、512 方形画布、6 步、25 FPS 和仓库内的 01 号预计算半身姿态。更换图像或姿态时在 worker 显式传 `--portrait` 或 `--pose`，并同步改 E2E 配置里的 `portrait`。

    .\local_models\envs\liveportrait\python.exe -B -m integrations.liveportrait.worker --port 9871 --renderer torch --warmup
    .\local_models\envs\echomimicv2\python.exe -B -m integrations.echomimic.worker --port 9872

第三窗口确认对应服务的 `/health`，再启动 Chat 长测和打断。逐组测试，测完一组后退出对应的视频 worker，再启动下一组。同一套 CosyVoice 可以继续使用。

    Invoke-RestMethod http://127.0.0.1:9881/health
    Invoke-RestMethod http://127.0.0.1:9871/health
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-05 -SelectedTts cosyvoice -Step both
    Invoke-RestMethod http://127.0.0.1:9872/health
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-06 -SelectedTts cosyvoice -Step both

更新代码后，先停止仍在运行的旧 worker。按上面的命令启动 E2E-05 worker 后，确认 9871 的 `/health` 返回 `renderer` 为 `torch`。这是使用本机 LivePortrait 原生 PyTorch 权重的渲染模式，E2E 每轮 `run.json` 的 `video_worker.renderer` 会记录实际后端。复测原 YAML 配置时使用 `--renderer config`。

视频 worker 的 `/health` 在生成期间也会返回。若 `busy` 为 `true`，统一脚本会等上一段渲染结束，再开始下一轮采样和 LiveTalking 启动。

LivePortrait 和 EchoMimic V2 长测会等一条回复的所有语音段播完再发下一条。`requests` 是已发请求数，`completed_reply_count` 是整条播完的回复数。若请求还在等待音视频时长测窗口先结束，结果记录 `measurement_window_ended_before_first_reply`。整条播完的回复少于 5 次时记录 `insufficient_completed_replies`。

`-SelectedTts cosyvoice` 复用 E2E-03 的 TTS 配置，覆盖工作簿对本次运行的选择。两种视频后端都先缓存 TTS 音频，再生成一段视频，与原音频一起经 WebRTC 播放。LivePortrait 每段最多 12 秒，EchoMimic V2 最多 4 秒。EchoMimic 每段从预计算姿态序列的开头取帧，播放当前片段时可以提前渲染下一段。等待期间播放静态人像。打断会丢弃当前会话待播片段，worker 正在运行的任务会继续占用该 worker，直到任务结束。结果中的接收 FPS 是播放帧率，模型生成耗时在各视频 worker 的终端日志按片段列出。

EchoMimic V2 的默认配置是 512 像素、6 步。需要测试速度优先的配置时，退出旧的 9872 worker，再用显式参数启动。`/health` 和 E2E 每轮 `run.json` 的 `video_worker.settings` 会记录分辨率和步数。更换配置后的延迟和盲评应与默认配置分别归档。

    .\local_models\envs\echomimicv2\python.exe -B -m integrations.echomimic.worker --port 9872 --size 384 --steps 4
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-06 -SelectedTts cosyvoice -Step long

统一脚本保留 60 秒首回复超时。若需要单独确认慢速模型能够完整返回一段视频，使用下面的本地 Echo 联调命令，联调结果记录实际窗口与首回复超时。

    .\eval\e2e\run_live_e2e_case.ps1 -CaseId E2E-05 -Model liveportrait -Avatar liveportrait -Tts cosyvoice -TtsServer http://127.0.0.1:9881 -Mode echo -DurationSeconds 95 -ReplyTimeoutSeconds 90 -MinRequests 1 -SingleRequest -PromptFile .\eval\e2e\prompts\echo_smoke.txt

## 用 CosyVoice3 常规版测 SoulX-FlashHead（E2E-19/20）与 Ditto（E2E-21）

仓库忽略 `test_assets/` 下的本地素材。新机器运行前，请准备 `test_assets/e2e_testset/performance_testset.json`，并将 `man.png` 和 `P1_man_reference_3-10s.wav` 放到 `test_assets/video/man_and_woman/`。默认逐字稿随代码保存在 `eval/e2e/prompts/p1_reference.txt`。换用其他参考音频时需同步指定对应逐字稿。

三组默认与 E2E-08、10、11、13、14 共用 `test_assets/e2e_testset/performance_testset.json` 和同一个 WebRTC 题库客户端。每次启动读取最新文件。当前 v1.3.0 每组预热 1 次，短题 3 道各 2 次，长题和打断各 3 次。Chat 向 LLM 发送原题，Echo 播报题库参考答案。每次回复超时为 300 秒。

    .\eval\e2e\run_e2e.ps1 -CaseId E2E-19 -Mode echo -DatasetCase PERF-SHORT-01 -Repeats 1 -DryRun
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-19 -Mode echo -DatasetCase PERF-SHORT-01 -Repeats 1

`-Step both` 使用全套题，`-Step long` 运行短题和长题，`-Step interrupt` 仅测打断。指定单道长题用 `-DatasetCase PERF-LONG-01`。多个题号用逗号分隔。`-Repeats` 覆盖每题次数，`-Rounds` 仅覆盖打断次数，两者不能同时使用。旧的定时测试加 `-LegacyTimed`。

PowerShell 会显示模型加载、预热、当前题号、重复次数和本题耗时。运行中每 15 秒报告等待阶段，语音段总数显示为 `?` 时表示尚未确定总段数。长回答需要等所有语音段播放结束，收到首帧后仍会继续计时。按 Ctrl+C 会中断当前轮次。

每轮结果在 `local_models/results/e2e/<方案编号>/<模式-时间戳>/`。查看 `selected_dataset.json` 核对题目，`metrics.csv` 查看逐次结果，`suite.json` 查看汇总。首响应只统计成功的非打断题，打断恢复按成功的打断题单独统计。FPS 为预热后全会话接收帧率，峰值显存为整轮采样值。测试中的进度和失败详情见 `dataset/<运行编号>/client_metrics.json`。中断后请核对 `completed_reply_count` 与 `total_trials`，单独补测会写入新的结果目录。

在项目根目录运行。脚本默认使用 `test_assets/video/man_and_woman` 中的成年男性图片、P1 参考音频和对应文字，自动启动 CosyVoice3 及本组视频 worker，测试结束后关闭本次启动的服务。逐组执行以避免显存叠加。

    .\eval\e2e\run_e2e.ps1 -CaseId E2E-19 -Mode chat -Step both
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-20 -Mode chat -Step both
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-21 -Mode chat -Step both

E2E-19、20 自动启动服务时可加 `-UseFaceCrop` 启用 FlashHead 官方人脸定位裁剪。等待画面使用同一张裁剪图，保存在本轮 `services/face_crop.png`，原图不变。以下命令使用默认男性素材测试一题，去掉 `-UseFaceCrop` 即可对比原来的中心裁剪。该开关不能与 `-UseExistingServices` 同用。

    .\eval\e2e\run_e2e.ps1 -CaseId E2E-19 -Mode echo -UseFaceCrop -Port 28019 -DatasetCase PERF-SHORT-01 -Repeats 1

`-Port 28019` 只覆盖本次 LiveTalking 服务端口，便于避开实验台占用的 18014。仍需确保语音端口 9891 和对应视频端口空闲。

可通过 `-Portrait`、`-ReferenceAudio` 和 `-ReferenceText` 指定图片、参考 WAV 和逐字稿。也可用 `-ReferenceTextFile` 读取 UTF-8 文字文件，和 `-ReferenceText` 二选一。

    $base = '.\test_assets\video\man_and_woman'
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-19 -Mode echo -Step long -Portrait "$base\man.png" -ReferenceAudio "$base\P1_man_reference_3-10s.wav" -ReferenceTextFile ".\eval\e2e\prompts\p1_reference.txt"

添加 `-DryRun` 可预览命令。默认管理服务时，9891 和对应视频端口须空闲。需要复用手动启动的服务时传 `-UseExistingServices`，并自行确认 TTS 参考素材和 worker 的图片一致。参考音频和文字参数仅在自动管理模式下生效。

## 每次实验

    .\eval\e2e\run_e2e.ps1 -CaseId E2E-02 -Step both -Rounds 1 -DryRun
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-02 -Step long
    .\eval\e2e\run_e2e.ps1 -CaseId E2E-02 -Step interrupt -Rounds 5

也可用 -Step both 连跑。默认 Chat，长测 210 秒至少 5 次，打断每轮 60 秒，默认 5 轮。每轮重启测评专用服务，端口 18014，无需打开网页。会多次调用付费接口。DryRun 只构造命令。加 -Mode echo 关闭 LLM 与情绪，复测直读基线。用 -Config 指定其他 JSON。prompt_file 是 UTF-8 文本，留空走固定提示词。interrupt_text 是打断后的新提示。若旧句在打断前已结束，换更长的测试文本并保留失败轮次。

02–07 的 Chat 默认启动 CPU emotion2vec，整轮只加载一次。每次请求对 emotion_audio 指向的本地语音重新分类，输出标签加入发送给 LLM 的文本。原始语音不发送到该 LLM。默认 demo_16k.wav 仅供接线验证，正式评测换成与提示语配套、获得许可的语音。打断沿用同一音频。当前没有麦克风、ASR 或情绪驱动的 TTS 表情控制。要做无情绪对照，在相应编号设置 "emotion":"off"。更换同架构权重可改 emotion_model，其他分类器需适配 eval/e2e/emotion_worker.py 的输入输出。

## 看结果

每批目录 local_models/results/e2e/编号/模式-时间戳。suite.json 记录配置、状态及各轮目录。metrics.csv 每行一轮，先核对 status 和 failures，失败不能按 0 秒统计。各轮 client_metrics.json 的 emotion_by_request 记录标签、分数和推理秒数。run.json、service_events.jsonl、client.log、音视频、显存 CSV 均保留。

suite.json 的 excel 对象给出 J 至 P 对应数值，按字母回填。K、L 分别为服务端收到请求至 LLM 首字、首音帧的累计时间，M 是首音帧到视频入队，N 是逐请求取客户端首声和首视频的较晚时间再求均值，含情绪识别。三者不可相加。O 为成功轮新声恢复均值，X 另写 recovery.completed / attempted 及失败原因。P 为整卡 GiB。失败指标和未执行项留空。Q 查看共享显存和 OOM 日志，R 进行三分钟人工复核，V 独立核查许可。表 3 的 W 仅为指标初筛，缺少实时证据、打断失败或有 OOM 时需另行复核。脚本不改写 Excel。
