# RTX 3080 Ti 全新电脑：模型部署与 Excel 实验执行手册

整理日期：2026-12-10。实验依据：[experiments_results.xlsx](../experiments_results.xlsx) 的五个工作表。默认系统为 **Windows 11 x64 + PowerShell + 单张桌面版 RTX 3080 Ti（通常 12GB，执行前以 nvidia-smi 为准） + Conda**。如果新电脑是 Linux，请使用各仓库的 Linux 安装说明，不能直接照抄 PowerShell 命令。

本文是新机执行方案：已只读核对现有 Excel、工程脚本和上游文档；**没有在这台全新电脑实际安装或运行模型**。旧表的“已跑通”及旧设备性能不代表新设备验证结果。所有安装命令逐块执行，某块报错后先解决，再继续。

### 执行分工：可直接交给新电脑上的 AI

> 运行根目录为 `D:\staff_cky\digital-life`，硬件为 RTX 3080 Ti。先检测系统、实际显存、驱动和 Conda，再按本手册拉取代码、建立独立 Conda 环境、安装依赖、设置新路径并检查 CUDA。模型权重由用户手动下载；只给出下载地址、必需文件和存放目录，不执行权重下载命令，也不通过首次推理、notebook、模型库或下载脚本触发自动拉取。允许安装代码依赖所需的 pip/Conda 包。权重不齐时记录缺失清单，继续准备其他环境。用户放好权重后，再校验文件并运行本地模型。连接使用 HTTP/SSE，不启用 WebSocket。

**本次更新的是执行文档；尚未在目标目录拉取代码或创建环境。** 源码及依赖准备与模型运行分成两个阶段：本手册中的推理、服务、notebook 和实验命令均在用户手动放齐权重后执行。

### 3080 Ti 的实验调整

桌面版 RTX 3080 Ti 官方规格为 12GB，见 [NVIDIA 规格页](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/)。若实际设备是 Laptop GPU 或其他显存配置，以检测结果调整。

- Wav2Lip、CosyVoice2、GPT-SoVITS、MuseTalk、LivePortrait、SadTalker、OpenVoice 先分别验证，不把安装完成等同于全部模型能同时常驻。
- MuseTalk 从 batch=1 和短素材起步；视频 + TTS 的共卡配置逐步增加负载，保留 OOM 与降配记录。
- EchoMimic V2、Hallo 作为显存边界实验：短片、低分辨率起步，不保证 12GB 可以完成官方默认配置。
- Qwen2-Audio 7B 的完整 FP16 权重无法作为 12GB 单卡默认路线；先准备代码、环境和手动下载目录，量化或 CPU offload 另建配置并验证。SALMONN 同样后置。
- 本手册使用 `M3080TI-01～10` 对应原模板 `M4090-01～10`；E2E 使用 `E2E-01-3080TI～E2E-06-3080TI`。实际结果写入新机副本的新增行，保留原 4090 数据和原始文件；新增行公式引用需核对。
- 数据抽样继续保留 `seed=4090`，它是历史随机种子，与 GPU 型号无关，便于复用同一子集。

## 1. 实验范围与执行顺序

“几乎所有模型”在本文中指：覆盖 Excel 的全部 10 个 M4090 单模块编号，以及其余 4 个归档模型的可选路线；LiveTalking 是框架，Wav2Lip 是它的基线后端，两者分别计入选型表的 15 项。

| 顺序 | Excel 编号 | 模块/固定版本 | 新机目标 | 环境 |
|---|---|---|---|---|
| 1 | 框架、M3080TI-01 | LiveTalking + Wav2Lip 256 | 浏览器收看并播放音视频 | `livetalking` |
| 2 | M3080TI-05 | CosyVoice2-0.5B | 零样本克隆、原生流式合成 | `cosyvoice` |
| 3 | M3080TI-06 | GPT-SoVITS v2 | 同素材 TTS 对照 | `gsv` |
| 4 | M3080TI-08 | emotion2vec_plus_large | CPU 情绪分类 | `emotion` |
| 5 | M3080TI-02 | MuseTalk 1.5 | 离线推理，再制作实时 Avatar | `musetalk` |
| 6 | M3080TI-03 | LivePortrait 人像版 | 图片 + 驱动视频对照 | `liveportrait` |
| 7 | M3080TI-09 | SadTalker 256 | 单图音频驱动对照 | `sadtalker` |
| 8 | M3080TI-04 | EchoMimic V2 | 半身离线生成、瓶颈测试 | `echomimicv2` |
| 9 | M3080TI-07 | OpenVoice V2 + MeloTTS 中文 | 音色转换备选 | `openvoice` |
| 10 | M3080TI-10 | Qwen2-Audio-7B-Instruct | 先建环境；量化/offload 后续验证 | `qwen2audio` |
| 11 | 无单模块编号 | Hallo、F5-TTS、Fish Speech、SALMONN | 扩展研究；不挤占主实验进度 | 分别隔离 |

建议先做 1～5，再依次验证 E2E-01～04，最后做离线和大模型对照。部署可同时保留在硬盘；**单模块计时每次只加载一个待测 GPU 模型**。端到端只同时启动该组合需要的模型，LLM 按表使用云端 HTTP/SSE API，emotion2vec 放 CPU。Qwen2-Audio 仅在可用的量化或 offload 配置验证后单独测试，不与视频和 TTS 同卡常驻。

LivePortrait 本身以驱动视频/运动模板驱动；EchoMimic V2、SadTalker、Hallo 主要是离线生成。这些模型安装成功，不代表已经具备 LiveTalking 实时后端。

## 2. 全新电脑准备

### 2.1 安装工具

| 工具 | 获取来源 | 安装后验证 |
|---|---|---|
| NVIDIA 驱动 | [NVIDIA 官方驱动](https://www.nvidia.com/Download/index.aspx) | `nvidia-smi` 核对 3080 Ti 与实际显存 |
| Miniconda | [Conda 安装说明](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html) | `conda --version` |
| Git | [Git for Windows](https://gitforwindows.org/) | `git --version` |
| Git LFS | [Git LFS](https://git-lfs.com/) | `git lfs version` |
| FFmpeg / FFprobe | [BtbN Windows 构建](https://github.com/BtbN/FFmpeg-Builds/releases) | 两个程序均加入 PATH |
| VS C++ Build Tools | [微软 C++ 工具](https://visualstudio.microsoft.com/visual-cpp-build-tools/) | 仅在 pyworld 等包需要编译时安装 C++ 桌面开发组件 |

打开 **Miniconda Prompt** 执行 `conda init powershell`，关闭后新开 PowerShell。不要在 base 环境安装模型依赖。建议为全部环境、权重、数据、缓存和结果预留约 **250～400GB** 可用空间，这是工程预算，不是精确下载总量；归档模型、全量数据与视频输出会继续增加空间。

```powershell
nvidia-smi
conda --version
git --version
git lfs version
ffmpeg -version
ffprobe -version
```

`nvidia-smi` 的 CUDA Version 是驱动支持上限；`torch.version.cuda` 是该环境的运行时。新机先安装官方 CUDA 版 PyTorch wheel，只有编译扩展需要时再装匹配的 CUDA Toolkit。安装组合参考 [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/)。

### 2.2 统一目录和缓存

全文运行根目录固定为 `D:\staff_cky\digital-life`，代码、Conda 环境、模型、素材、缓存和新结果均以此目录为根。历史交接文档仍保留原路径，引用其步骤时由 AI 映射到本手册目录。

```powershell
$labRoot = 'D:\staff_cky\digital-life'
New-Item -ItemType Directory -Force -Path $labRoot | Out-Null
Set-Location -LiteralPath $labRoot
$labDirs = @('local_models\repos','local_models\models','local_models\envs',
  'local_models\manifests','local_models\results','local_models\tmp',
  'local_models\cache','test_assets','datasets','results3080ti','tools')
foreach ($labDir in $labDirs) {
  New-Item -ItemType Directory -Force -Path (Join-Path $labRoot $labDir) | Out-Null
}
$env:HF_HOME = "$labRoot\local_models\cache\huggingface"
$env:MODELSCOPE_CACHE = "$labRoot\local_models\cache\modelscope"
$env:TORCH_HOME = "$labRoot\local_models\cache\torch"
$env:PIP_CACHE_DIR = "$labRoot\local_models\cache\pip"
$env:CONDA_PKGS_DIRS = "$labRoot\local_models\cache\conda"
$env:TEMP = "$labRoot\local_models\tmp"
$env:TMP = $env:TEMP
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
```

把本块保存为 `tools\lab-env.ps1`，新开终端后先执行 `. D:\staff_cky\digital-life\tools\lab-env.ps1`。这些变量只影响当前终端及子进程。

### 2.3 从现有项目带走什么

新电脑需要同时取得公开源码和本项目脚本。公开 clone 不包含本地 HTTP 插件与实验计时改动。

| 文件/目录 | 新机用途 |
|---|---|
| `experiments_results.xlsx` | 实验编号、阈值、结果模板；留原件，另建新机结果副本 |
| `test_assets/` | 三份固定文本；另补人物图、参考录音及逐字稿 |
| `local_models/scripts/`、根目录 `.ps1` | TTS/情绪推理、HTTP 服务和采集入口 |
| `local_models/manifests/`、`assets/` | 锁定版本、GSV 配置、短句清单和依赖记录 |
| `experiment_monitor/` | GPU、FPS、阶段延迟、打断采集 |
| `LiveTalking` 的本地改动及未跟踪新增文件 | CosyVoice 插件、音频情绪 Chat、计时功能 |
| CosyVoice 的本地前端改动、`models/wetext/` | Windows 本地 FST 文本规范化 |

迁移本地改动的方法见 [TTS 与 E2E 同步交接](4090_TTS与情绪识别同步及E2E测试交接.md)。现有同步包是 `outputs/20261210_4090_handoff/sync_payload.zip`，使用前检查包是否实际存在并核对 manifest；没有包就按该文档的文件清单复制。不要直接复制旧 Conda 环境目录；不要把带密钥的 `.env` 打包。本文的主部署目录保持与现有 `run.ps1` 一致，可重建环境后复用。

## 3. 获取源码并记录版本

### 3.1 主实验仓库

在全新、空目录执行。已有仓库跳过 clone，先检查 `git status`，不要覆盖本地修改。

```powershell
Set-Location D:\staff_cky\digital-life
git clone https://github.com/lipku/LiveTalking.git LiveTalking
git clone --recursive https://github.com/QwenAudio/CosyVoice.git local_models/repos/CosyVoice
git clone https://github.com/RVC-Boss/GPT-SoVITS.git local_models/repos/GPT-SoVITS
git clone https://github.com/ddlBoJack/emotion2vec.git local_models/repos/emotion2vec
git clone https://github.com/TMElyralab/MuseTalk.git local_models/repos/MuseTalk
git clone https://github.com/KlingAIResearch/LivePortrait.git local_models/repos/LivePortrait
git clone https://github.com/OpenTalker/SadTalker.git local_models/repos/SadTalker
git clone https://github.com/antgroup/echomimic_v2.git local_models/repos/echomimic_v2
git clone https://github.com/myshell-ai/OpenVoice.git local_models/repos/OpenVoice
git clone https://github.com/myshell-ai/MeloTTS.git local_models/repos/MeloTTS
git clone https://github.com/QwenLM/Qwen2-Audio.git local_models/repos/Qwen2-Audio
git clone https://github.com/BytedanceSpeech/seed-tts-eval.git local_models/repos/seed-tts-eval
```

用于复用本地 TTS/E2E 脚本时，优先固定下面三个已记录基线，再合并项目改动：

```powershell
git -C LiveTalking checkout --detach 2aa3ca11ab48d519997bed3b9a274faaa68c4604
git -C local_models/repos/CosyVoice checkout --detach 074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
git -C local_models/repos/CosyVoice submodule update --init --recursive
git -C local_models/repos/GPT-SoVITS checkout --detach 6d51ffceafbf240145619af4c92408a6e54b7924
```

这些提交来自本地清单，不是对新机的运行保证。其他仓库首次下载后记录 HEAD；严格重现旧结果时应取得旧运行对应提交和补丁，不能仅使用当前 main。CosyVoice 旧地址 FunAudioLLM 已迁移至 [QwenAudio/CosyVoice](https://github.com/QwenAudio/CosyVoice)，LivePortrait 旧地址也会跳转至 [当前官方仓库](https://github.com/KlingAIResearch/LivePortrait)。

### 3.2 手动下载权重：地址与完整存放位置

本节所有下载由用户手动完成；AI 负责建立空目录、列出缺失文件和检查本地文件，不创建下载专用环境，不自动执行模型下载。HF 页面选择 Files and versions，保留表中子目录；不能只保存网页或 Git LFS 指针。模型卡、配置、tokenizer、词表等推理资源也需一并保留。已下载资源可从旧机复制并核对哈希。

| 模型/资源 | 手动下载地址 | 存放位置（新电脑） |
|---|---|---|
| Wav2Lip 256 主权重 | [官方 Drive 文件夹](https://drive.google.com/drive/folders/1FOC_MD6wdogyyX_7V1d4NDIO7P9NlSAJ) / [夸克](https://pan.quark.cn/s/83a750323ef0) | `D:\staff_cky\digital-life\LiveTalking\models\wav2lip.pth`；下载 `wav2lip256.pth` 后改名 |
| Wav2Lip 示例 Avatar | 同上官方文件夹中的 `wav2lip256_avatar1.tar.gz` | 解压到 `D:\staff_cky\digital-life\LiveTalking\data\avatars\wav2lip256_avatar1\` |
| CosyVoice2-0.5B | [HF](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/main) / [ModelScope](https://modelscope.cn/models/iic/CosyVoice2-0.5B) | `D:\staff_cky\digital-life\local_models\repos\CosyVoice\pretrained_models\CosyVoice2-0.5B\`；保留 YAML、模型、ONNX、tokenizer |
| WeText 文本规则 | [ModelScope](https://modelscope.cn/models/pengzhendong/wetext) | `D:\staff_cky\digital-life\local_models\models\wetext\`；含 `zh/tn/`、`en/tn/` 下的 `tagger.fst`、`verbalizer.fst` |
| GPT-SoVITS v2 | [HF](https://huggingface.co/lj1995/GPT-SoVITS/tree/main) | `D:\staff_cky\digital-life\local_models\repos\GPT-SoVITS\GPT_SoVITS\pretrained_models\`；只取 `gsv-v2final-pretrained/`、`chinese-hubert-base/`、`chinese-roberta-wwm-ext-large/` 所需资源 |
| GPT-SoVITS 中文 G2PW | [官方资源说明](https://github.com/RVC-Boss/GPT-SoVITS#pretrained-models) | `D:\staff_cky\digital-life\local_models\repos\GPT-SoVITS\GPT_SoVITS\text\G2PWModel\`；解压后核对目录层级 |
| emotion2vec_plus_large | [HF](https://huggingface.co/emotion2vec/emotion2vec_plus_large/tree/main) / [ModelScope](https://modelscope.cn/models/iic/emotion2vec_plus_large) | `D:\staff_cky\digital-life\local_models\models\emotion2vec_plus_large\`；保留配置、模型、标签和 `example/test.wav` |
| MuseTalk 1.5 | [HF](https://huggingface.co/TMElyralab/MuseTalk/tree/main) | `D:\staff_cky\digital-life\local_models\repos\MuseTalk\models\`；主模型为 `musetalkV15/unet.pth` 和 `musetalkV15/musetalk.json` |
| MuseTalk VAE | [HF](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/main) | `D:\staff_cky\digital-life\local_models\repos\MuseTalk\models\sd-vae\`；与配置一致 |
| MuseTalk Whisper tiny | [HF](https://huggingface.co/openai/whisper-tiny/tree/main) | `D:\staff_cky\digital-life\local_models\repos\MuseTalk\models\whisper\`；这是 Transformers 目录格式 |
| MuseTalk DWPose | [HF](https://huggingface.co/yzd-v/DWPose/tree/main) | `D:\staff_cky\digital-life\local_models\repos\MuseTalk\models\dwpose\`；按固定源码清单选择配置和权重 |
| MuseTalk 人脸解析 | [官方脚本指定的模型页](https://huggingface.co/ManyOtherFunctions/face-parse-bisent/tree/main) | `D:\staff_cky\digital-life\local_models\repos\MuseTalk\models\face-parse-bisent\`；放 `79999_iter.pth`、`resnet18-5c106cde.pth`；来源核对见 [上游清单](https://github.com/TMElyralab/MuseTalk/blob/main/download_weights.bat)（仅阅读） |
| MuseTalk SyncNet（所选入口需要时） | [HF](https://huggingface.co/ByteDance/LatentSync/tree/main) 中 `latentsync_syncnet.pt` | `D:\staff_cky\digital-life\local_models\repos\MuseTalk\models\syncnet\latentsync_syncnet.pt` |
| LivePortrait 人像版 | [HF](https://huggingface.co/KlingTeam/LivePortrait/tree/main) | `D:\staff_cky\digital-life\local_models\repos\LivePortrait\pretrained_weights\`；保留人像模型及检测辅助目录 |
| SadTalker 256 | [官方 Release](https://github.com/OpenTalker/SadTalker/releases/tag/v0.0.2-rc) | `D:\staff_cky\digital-life\local_models\repos\SadTalker\checkpoints\`；放 `SadTalker_V0.0.2_256.safetensors`、两个 `mapping_*.pth.tar` |
| EchoMimic V2 主权重 | [HF](https://huggingface.co/BadToBest/EchoMimicV2/tree/main) | `D:\staff_cky\digital-life\local_models\repos\echomimic_v2\pretrained_weights\`；四个主 `.pth`，其余所需目录一并保留 |
| EchoMimic VAE | [HF](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/main) | `D:\staff_cky\digital-life\local_models\repos\echomimic_v2\pretrained_weights\sd-vae-ft-mse\` |
| EchoMimic 图像变体基础模型 | [HF](https://huggingface.co/lambda/sd-image-variations-diffusers/tree/main) | `D:\staff_cky\digital-life\local_models\repos\echomimic_v2\pretrained_weights\sd-image-variations-diffusers\` |
| EchoMimic Whisper tiny.pt | [OpenAI 原始权重](https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt) | `D:\staff_cky\digital-life\local_models\repos\echomimic_v2\pretrained_weights\audio_processor\tiny.pt`；与 MuseTalk 的 Whisper 目录格式不同 |
| OpenVoice V2 | [HF](https://huggingface.co/myshell-ai/OpenVoiceV2/tree/main) | `D:\staff_cky\digital-life\local_models\repos\OpenVoice\checkpoints_v2\`；含 `converter/`、`base_speakers/ses/` |
| MeloTTS 中文 | [HF](https://huggingface.co/myshell-ai/MeloTTS-Chinese/tree/main) | `D:\staff_cky\digital-life\local_models\models\MeloTTS-Chinese\`；含 `config.json`、`checkpoint.pth` |
| MeloTTS 多语 BERT | [HF](https://huggingface.co/google-bert/bert-base-multilingual-uncased/tree/main) | `D:\staff_cky\digital-life\local_models\models\melo-bert-multilingual\`；在前端中显式指定本地路径或恢复对应缓存映射 |
| OpenVoice WavMark | [HF](https://huggingface.co/M4869/WavMark/tree/main) | `D:\staff_cky\digital-life\local_models\models\WavMark\`；配置本地路径/缓存映射后再运行 |
| Qwen2-Audio 7B Instruct | [HF](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct/tree/main) | `D:\staff_cky\digital-life\local_models\models\Qwen2-Audio-7B-Instruct\`；分片、索引、处理器和 tokenizer 都要齐；此目录是原始权重，不等于已量化 |
| Hallo（可选） | [HF](https://huggingface.co/fudan-generative-ai/hallo/tree/main) | `D:\staff_cky\digital-life\local_models\models\hallo\`；WSL 使用时配置映射 `/mnt/d/staff_cky/digital-life/local_models/models/hallo` |
| F5-TTS（可选） | [HF](https://huggingface.co/SWivid/F5-TTS/tree/main) | `D:\staff_cky\digital-life\local_models\models\F5-TTS\`；固定所选版本，含主权重、词表；vocoder 按该版本官方说明另补并显式指定 |
| Fish S1-mini（可选） | [HF](https://huggingface.co/fishaudio/s1-mini/tree/main) | `D:\staff_cky\digital-life\local_models\models\fish-s1-mini\`；主模型及匹配 codec，网页完成访问条件 |
| SALMONN 7B（可选） | [HF](https://huggingface.co/tsinghua-ee/SALMONN-7B/tree/main) | `D:\staff_cky\digital-life\local_models\models\SALMONN-7B\`；连接层权重不含全部基座；按该版本模型卡下载 Vicuna、Whisper、BEATs 到此目录下分别命名的子目录并修改配置 |

模型辅助资源在固定源码中若仍指向在线 ID，AI 先改为本地路径或明确缓存映射；仅把文件放到任意目录不足以阻止自动下载。另有 fastText、NLTK、UniDic 等语言支持资源时，列出实际缺失项及来源，由用户补齐。读取官方批处理/脚本只能用于确定文件清单，不能执行其中的权重下载逻辑。权重齐备后的验证阶段可设置 `HF_HUB_OFFLINE=1`，并对 Transformers 使用 `local_files_only=True`；其他下载器仍需逐项检查，不能只凭这个变量认定所有网络下载已禁用。

## 4. Conda 环境与共同验收

独立创建下表环境，均位于 `local_models\envs`。这是本文选择的安装起点；依赖以固定源码为准，旧交接资料中的另一套版本不要混装。

| 环境目录名 | Python | PyTorch 安装起点 | 说明 |
|---|---|---|---|
| livetalking | 3.12 | 2.9.1 / cu128 | 按框架官方组合 |
| cosyvoice | 3.10 | 2.3.1 / cu121 | 与现有 CosyVoice 基线 requirements 对齐 |
| gsv | 3.10 | 2.5.1 / cu121 | 本地音频环境记录；配 GSV v2 |
| emotion | 3.10 | 2.5.1 / cpu | 不占 GPU |
| musetalk | 3.10 | 2.0.1 / cu118 | 保持 MMCV wheel 匹配 |
| liveportrait | 3.10 | 依官方 requirements | 安装后核对 CUDA wheel |
| sadtalker | 3.8 | 2.0.1 / cu118 | 采用已有 Windows 交接路线 |
| echomimicv2 | 3.10 | 2.5.1 / cu124 | xformers 0.0.28.post3 |
| openvoice | 3.9 | 2.0.1 / cu118 | 官方推荐 Python 3.9；Windows 额外兼容性待测 |
| qwen2audio | 3.10 | 2.5.1 / cu121 | 仅准备基础环境；量化/offload 后续验证 |

一次建立主实验所需的十个环境（已存在的环境跳过对应行）：

```powershell
conda create -y -p D:\staff_cky\digital-life\local_models\envs\livetalking python=3.12 pip
conda create -y -p D:\staff_cky\digital-life\local_models\envs\cosyvoice python=3.10 pip
conda create -y -p D:\staff_cky\digital-life\local_models\envs\gsv python=3.10 pip
conda create -y -p D:\staff_cky\digital-life\local_models\envs\emotion python=3.10 pip
conda create -y -p D:\staff_cky\digital-life\local_models\envs\musetalk python=3.10 pip
conda create -y -p D:\staff_cky\digital-life\local_models\envs\liveportrait python=3.10 pip
conda create -y -p D:\staff_cky\digital-life\local_models\envs\sadtalker python=3.8 pip
conda create -y -p D:\staff_cky\digital-life\local_models\envs\echomimicv2 python=3.10 pip
conda create -y -p D:\staff_cky\digital-life\local_models\envs\openvoice python=3.9 pip
conda create -y -p D:\staff_cky\digital-life\local_models\envs\qwen2audio python=3.10 pip
```

例如激活其中一个环境：

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\cosyvoice
python -m pip install -U pip wheel
```

各节命令默认已创建并激活对应环境。每个环境安装结束必须运行：

```powershell
python -c "import sys,torch; print(sys.executable); print(torch.__version__,torch.version.cuda); print('CUDA:',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pip check
```

GPU 环境还应执行实际 CUDA 运算，防止“能导入但无可用内核”：

```powershell
python -c "import torch; assert torch.cuda.is_available(); x=torch.randn(512,512,device='cuda'); print((x@x).mean().item()); torch.cuda.synchronize()"
```

`pip check` 失败、CUDA 不可用或推理未输出有效文件，均不登记安装成功。不要使用 `--no-deps` 整体跳过依赖；仅在下文明确指定的单个包上使用。上游依赖可能含 WebSocket 库，安装库本身不表示启用该传输；服务和模型 API 统一选择 HTTP/SSE，不启动 WebSocket 服务。浏览器音视频仍使用原有 WebRTC。

## 5. LiveTalking + Wav2Lip 256：M3080TI-01

来源：[框架及官方安装说明](https://github.com/lipku/LiveTalking)。Wav2Lip 原项目为 [Rudrabha/Wav2Lip](https://github.com/Rudrabha/Wav2Lip)。本实验采用 **LiveTalking 提供的 256 权重**，不要随意用原仓库其他尺寸权重替换。

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\livetalking
Set-Location D:\staff_cky\digital-life\LiveTalking
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

从官方 README 链接的 [Google Drive 文件夹](https://drive.google.com/drive/folders/1FOC_MD6wdogyyX_7V1d4NDIO7P9NlSAJ) 或 [夸克网盘](https://pan.quark.cn/s/83a750323ef0) 获取：

| 文件 | 放置路径 |
|---|---|
| `wav2lip256.pth` | 改名为 `LiveTalking/models/wav2lip.pth` |
| `wav2lip256_avatar1.tar.gz` | 解包到 `LiveTalking/data/avatars/wav2lip256_avatar1/` |

检查没有多套一层目录，再启动：

```powershell
python app.py --transport webrtc --model wav2lip --avatar_id wav2lip256_avatar1 --tts edgetts --listenport 8010
```

浏览器访问 [本地页面](http://127.0.0.1:8010/index.html)，连接后发送固定短句。验收：能看见人像、能听见声音、口型随音频变化；同时保留服务日志。Edge-TTS 需要联网，只是普通声音基线，不是声音克隆。默认 Avatar 也不能标记为项目人物 IMG-01。

## 6. CosyVoice2-0.5B：M3080TI-05

来源：[代码](https://github.com/QwenAudio/CosyVoice)、[HF 权重](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B)、[ModelScope 权重](https://modelscope.cn/models/iic/CosyVoice2-0.5B)。固定 CosyVoice **2**，不替换为 CosyVoice3。

手动下载地址与存放目录见第 3.2 节。

推理环境执行：

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\cosyvoice
Set-Location D:\staff_cky\digital-life\local_models\repos\CosyVoice
git submodule update --init --recursive
python -m pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install "setuptools<81" wheel
python -m pip install -r D:\staff_cky\digital-life\local_models\manifests\cosyvoice-requirements.txt
```

最后一行使用随项目复制的 Windows 清单，保留 CPU ONNX 前处理，生成仍走 CUDA。若使用纯上游源码，没有该清单，则按固定提交的 `requirements.txt` 安装；Linux 专用包不能直接装进 Windows。`pyworld` 没有 wheel 时使用 C++ Build Tools。首次合成可能尝试下载 tokenizer、文本规范化规则；AI 先检查并配置本地资源，缺失时列清单给用户手动补齐，完成后才运行与计时。

本地前端补丁使用 `models/wetext` 下的真实规则：`zh/tn/{tagger,verbalizer}.fst` 和 `en/tn/{tagger,verbalizer}.fst`，也兼容中间多一层 `wetext/`。上游资源为 [pengzhendong/wetext](https://modelscope.cn/models/pengzhendong/wetext)，本机文件哈希与前端验证见 [WeText 记录](../local_models/manifests/wetext_local_validation.json)。旧日志出现过该在线资源 403，优先复制已核验的四个 FST；重新下载时确认路径与文件完整。复制规则时同时保留 CosyVoice 的 `frontend.py` 与 `local_wetext.py` 改动。缺规则时先补齐，不通过关闭文本前端掩盖问题。

复用现有入口做连通测试：

```powershell
Set-Location D:\staff_cky\digital-life
.\local_models\run.ps1 -Model cosyvoice -Stream -Warmup 1 -Repeat 3
```

默认参考来自官方仓库 `asset/zero_shot_prompt.wav`，用于连通验证；正式测试换成第 12 节 AUD-01 和真实逐字稿。输出在 `local_models/results/`，必须有非空可播放 WAV、首块时间、完整生成时间和模型版本。

## 7. GPT-SoVITS v2：M3080TI-06

来源：[代码与预训练资源说明](https://github.com/RVC-Boss/GPT-SoVITS)、[权重仓库](https://huggingface.co/lj1995/GPT-SoVITS)。实验固定 **v2**；v2Pro、v3、v4、v5 应另建实验配置。

权重手动下载地址与存放目录见第 3.2 节。只取 v2 所需资源。

中文 G2PW 额外资源按 [官方预训练模型说明](https://github.com/RVC-Boss/GPT-SoVITS#pretrained-models) 获取，解压到 `GPT_SoVITS/text/G2PWModel/`。fast_langdetect、NLTK、G2P 等资源也应在首次中文合成前补齐；不要把缺辅助资源误认为主模型已安装完整。

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\gsv
Set-Location D:\staff_cky\digital-life\local_models\repos\GPT-SoVITS
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r D:\staff_cky\digital-life\local_models\manifests\gsv-requirements.txt
```

使用随项目复制的 `local_models/manifests/gsv_v2.yaml`，逐项核对 custom 中四个绝对路径指向新机：

| 配置项 | 必需资源 |
|---|---|
| `t2s_weights_path` | `gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt` |
| `vits_weights_path` | `gsv-v2final-pretrained/s2G2333k.pth` |
| `bert_base_path` | `chinese-roberta-wwm-ext-large/` |
| `cnhuhbert_base_path` | `chinese-hubert-base/` |

设置 `version: v2`、`device: cuda`、`is_half: true`。然后：

```powershell
Set-Location D:\staff_cky\digital-life
.\local_models\run.ps1 -Model gsv -Stream -Warmup 1 -Repeat 3
```

需要 HTTP 服务时用 `.\local_models\serve-gsv.ps1`，监听 `127.0.0.1:9880`。模型原生分块、HTTP 分块和播放器首声分别计时；短句只有一块时，不能据此认定持续流式播放已验证。

## 8. emotion2vec_plus_large：M3080TI-08

来源：[代码](https://github.com/ddlBoJack/emotion2vec)、[HF 权重与示例](https://huggingface.co/emotion2vec/emotion2vec_plus_large)、[ModelScope](https://modelscope.cn/models/iic/emotion2vec_plus_large)。用 plus_large 分类模型，不是只有 embedding 的基础版。

手动下载地址与存放目录见第 3.2 节。

CPU 环境：

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\emotion
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install funasr modelscope "numpy<2" soundfile hydra-core omegaconf
Set-Location D:\staff_cky\digital-life
.\local_models\run.ps1 -Model emotion -Warmup 1 -Repeat 10 -Threads 8
```

先使用下载目录 `example/test.wav`，然后换 ESD 固定子集。验收输出包含九类完整分数，输入为 16kHz 单声道。重复同一示例 10 次只能测延迟，不能生成准确率。现有入口设置 `disable_update=True`，正式测试避免在线更新。成功后保存确切依赖版本。

## 9. MuseTalk 1.5：M3080TI-02

来源：[代码/安装/推理说明](https://github.com/TMElyralab/MuseTalk)、[主权重](https://huggingface.co/TMElyralab/MuseTalk)。这是较容易出现 Windows 二进制兼容问题的环境，MMCV 必须匹配 Python、torch 和 CUDA wheel。

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\musetalk
Set-Location D:\staff_cky\digital-life\local_models\repos\MuseTalk
python -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install "numpy<2" setuptools==80.9.0
python -m pip install -r requirements.txt
python -m pip install mmengine
python -m pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
python -m pip install mmdet==3.1.0 mmpose==1.1.0
python -c "import mmcv; from mmcv.ops import nms; print(mmcv.__version__)"
```

如果开始本地编译 MMCV，先核对索引中有没有匹配的 `cp310 win_amd64` wheel；不要直接等待长时间编译。NumPy 升到 2.x 时将其恢复到 1.x 后再次检查。

权重按 [官方清单](https://github.com/TMElyralab/MuseTalk#download-weights) 下载到仓库 `models/`，至少包括：

| 内容 | 来源 | 路径要点 |
|---|---|---|
| MuseTalk 1.5 | [TMElyralab/MuseTalk](https://huggingface.co/TMElyralab/MuseTalk) | `musetalkV15/unet.pth`、`musetalkV15/musetalk.json` |
| VAE | [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) | 目录名与当前配置一致，常见为 `sd-vae` |
| Whisper | [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) | `whisper/` |
| DWPose | [yzd-v/DWPose](https://huggingface.co/yzd-v/DWPose) | `dwpose/` |
| 人脸解析/检测 | [官方下载脚本](https://github.com/TMElyralab/MuseTalk/blob/main/download_weights.bat) | `face-parse-bisent/`、ResNet/S3FD 等 |

当前上游提供 Windows `download_weights.bat`，这里只阅读其链接清单，不运行；按第 3.2 节手动放置权重。旧提交以相同提交的文件清单为准。不要把 VAE 下载到一个目录、配置却指向另一个目录。

依当前官方接口，准备 `configs/inference/lab.yaml`：

```yaml
lab_case:
  video_path: D:/staff_cky/digital-life/test_assets/img_01.png
  audio_path: D:/staff_cky/digital-life/test_assets/speech_10s.wav
  bbox_shift: 0
```

```powershell
python -m scripts.inference --help
python -m scripts.inference --inference_config configs/inference/lab.yaml --result_dir D:/staff_cky/digital-life/results3080ti/musetalk --unet_model_path models/musetalkV15/unet.pth --unet_config models/musetalkV15/musetalk.json --version v15 --batch_size 1 --use_float16
```

以所固定提交的 `--help` 为准；旧版参数不兼容时按其 README 调整并记录。验收：输出有音轨的视频，脸部检测成功，口型随语音变化。人脸检测可能尝试自动下载 S3FD；先根据固定源码列出来源和缓存位置，用户手动放齐后再运行。

**后续接入 LiveTalking**：先在 LiveTalking 对应后端的 Avatar 生成流程中预处理自己的源视频，生成该版本要求的完整 Avatar 目录，再运行 `--model musetalk --avatar_id <实际目录名>`。离线 MuseTalk 权重不是完整 Avatar；单图离线输出也不能代替实时 Avatar。参见 [LiveTalking Avatar 文档](https://github.com/lipku/LiveTalking/blob/main/docs/avatar_api.md)。

## 10. 其余视频模型

### 10.1 LivePortrait：M3080TI-03

来源：[当前代码](https://github.com/KlingAIResearch/LivePortrait)、[当前权重](https://huggingface.co/KlingTeam/LivePortrait)。旧文档 `KwaiVGI/LivePortrait` 是历史地址，下载时优先跟随官方 README 当前 ID。

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\liveportrait
Set-Location D:\staff_cky\digital-life\local_models\repos\LivePortrait
python -m pip install -r requirements.txt
```

检查 torch 是 CUDA 构建；如果安装结果为 CPU 版，按仓库 requirements 的 torch/torchvision 版本安装对应 CUDA wheel，再复查依赖。不要用 LiveTalking 的 2.9.1 随意覆盖它的版本。

手动下载地址与存放目录见第 3.2 节。

回到 liveportrait 环境、仓库根目录：

```powershell
python inference.py -s D:/staff_cky/digital-life/test_assets/img_01.png -d D:/staff_cky/digital-life/test_assets/driving_10s.mp4
```

首次连通也可直接 `python inference.py` 使用仓库默认样例。人像模式不需要额外构建动物 X-Pose。验收主输出视频，分开标记拼接预览视频；不把驱动视频原有音轨当成模型从语音生成口型的证据。E2E-05 尚需音频到运动的适配和实时调度。

### 10.2 SadTalker：M3080TI-09

来源：[代码](https://github.com/OpenTalker/SadTalker)、[v0.0.2-rc 官方发布页](https://github.com/OpenTalker/SadTalker/releases/tag/v0.0.2-rc)。这里选择已有交接记录使用的 cu118 组合；它与官方最早的 torch 1.12/cu113 环境不同，必须新机验证。

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\sadtalker
Set-Location D:\staff_cky\digital-life\local_models\repos\SadTalker
python -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --only-binary=lmdb -r requirements.txt
```

从发布页 Assets 取得 `SadTalker_V0.0.2_256.safetensors`、`mapping_00109-model.pth.tar`、`mapping_00229-model.pth.tar`，放 `checkpoints/`。保留仓库已有的 BFM 资源。第一轮关闭 GFPGAN 增强，减少额外模型；需要增强再按 [官方完整模型目录](https://github.com/OpenTalker/SadTalker#2-download-models) 补齐 `gfpgan/weights/`。

```powershell
python inference.py --driven_audio D:/staff_cky/digital-life/test_assets/speech_10s.wav --source_image D:/staff_cky/digital-life/test_assets/img_01.png --result_dir D:/staff_cky/digital-life/results3080ti/sadtalker --size 256 --preprocess crop
```

验收有音轨的成片。注明 FPS 是渲染阶段还是整条流水线；不要把渲染 FPS 直接当作实时对话帧率。

### 10.3 EchoMimic V2：M3080TI-04

来源：[官方代码及配置](https://github.com/antgroup/echomimic_v2)、[权重](https://huggingface.co/BadToBest/EchoMimicV2)。上游主要测试 Linux；本项目交接资料记录过 Windows 兼容路线，本文不将它视为新机已通过。

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\echomimicv2
Set-Location D:\staff_cky\digital-life\local_models\repos\echomimic_v2
python -m pip install setuptools==80.9.0 wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 xformers==0.0.28.post3 --index-url https://download.pytorch.org/whl/cu124
```

复制 `requirements.txt` 为 `requirements.windows.txt`；Windows 清单按现有交接路线将 onnxruntime-gpu 约束改成 `1.20.2`、Transformers 固定 `4.46.3`。检查是否仍有不兼容平台包，然后安装：

```powershell
python -m pip install --no-build-isolation -r requirements.windows.txt
python -m pip install --no-deps facenet_pytorch==2.6.0
```

torchao 若在所固定代码中为必需，使用与该 torch 对应的可用构建；不要直接混装当前 nightly。无 Windows 构建时使用 WSL2/Ubuntu 独立环境按官方路线安装，并将平台变化记入结果，不声称原生 Windows 已通过。

手动下载地址与存放目录见第 3.2 节。

SD Image Variations 历史也使用 `lambdalabs/` ID；若发生迁移，按 [原模型页](https://huggingface.co/lambdalabs/sd-image-variations-diffusers) 跳转，并确保 `infer.yaml` 指向实际目录。另从 [OpenAI Whisper tiny 原始文件](https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt) 下载到 `pretrained_weights/audio_processor/tiny.pt`。主目录应有 `denoising_unet.pth`、`reference_unet.pth`、`motion_module.pth`、`pose_encoder.pth`。

先在 EchoMimic 环境、仓库根目录运行官方完整样例：

```powershell
$ffmpegPath = (Get-Command ffmpeg.exe -ErrorAction Stop).Source
$env:FFMPEG_PATH = Split-Path -Parent $ffmpegPath
python infer.py --config configs/prompts/infer.yaml
```

保留官方配套图、音频、姿态序列，先验证成片。正式横评再改配置为统一素材，并记录姿态序列、分辨率、帧数、采样步数和 seed。姿态条件必需时不能只换图片和 WAV。OOM 时先记录原配置失败，再把缩短时长/降分辨率作为另一个配置测试。

## 11. OpenVoice 与 Qwen2-Audio

### 11.1 OpenVoice V2 + MeloTTS：M3080TI-07

来源：[官方 V2 安装用法](https://github.com/myshell-ai/OpenVoice/blob/main/docs/USAGE.md)、[V2 权重](https://huggingface.co/myshell-ai/OpenVoiceV2)、[MeloTTS 中文](https://huggingface.co/myshell-ai/MeloTTS-Chinese)。流程是“基础 TTS → 音色转换”，OpenVoice 转换器本身不能代替基础中文 TTS。

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\openvoice
Set-Location D:\staff_cky\digital-life\local_models\repos\OpenVoice
python -m pip install torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e .
python -m pip install -e D:\staff_cky\digital-life\local_models\repos\MeloTTS
python -m pip install jupyter
```

手动下载地址与存放目录见第 3.2 节。

回到 openvoice 环境运行 `jupyter notebook demo_part3.ipynb`，按官方 V2 notebook 顺序执行，修改参考音频为 AUD-01、合成文本为 TXT-SHORT。如本地加载 MeloTTS 中文，给 `melo.api.TTS` 明确传递 `config_path` 与 `ckpt_path`；仅下载到任意目录不保证框架会自动找到。中文 BERT、分词器、WavMark 和 NLTK 数据须先手动备齐，并显式配置本地路径，避免 notebook 首跑自动下载。

Windows 若遇到 MeCab DLL、旧版 faster-whisper/ctranslate2 或数值包冲突，优先按项目已有 freeze 和缓存恢复，或用 WSL2 独立路线。不能把其他模型环境的包复制进来覆盖。验收保存基础 TTS 和转换后 WAV；RTF 包含两阶段时间，未提供原生流式时 TTFA 填“不适用”，不能用整次耗时冒充流式首包。

### 11.2 Qwen2-Audio-7B-Instruct：M3080TI-10

来源：[代码](https://github.com/QwenLM/Qwen2-Audio)、[官方权重](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)。下载地址与存放目录见第 3.2 节。

**3080 Ti 12GB 不执行旧版“完整 FP16 整模放 cuda:0”示例。** 该模型原始权重约 16.8GB，完整 FP16 加载与推理还需要额外内存；本轮先完成以下环境准备：

```powershell
conda activate D:\staff_cky\digital-life\local_models\envs\qwen2audio
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==4.51.3 accelerate==1.1.1 "numpy<2" librosa soundfile safetensors
```

用户手动放齐资源后，再选择并验证“原始权重 CPU offload”或“受支持的 4bit/8bit 量化”独立配置，先核对 Windows、量化后端和模型结构兼容性。限制 GPU 内存预算、batch=1、短音频、短输出；不能默认装一个量化包就认定可用。未经验证时状态记为“环境就绪，推理待适配”，不记作已跑通。

固定五类情绪提示用于 ESD 对照，保留原始答案与无效预测；量化/offload 的精度、延迟和内存记录单独归档，不能填成原 4090 FP16 对照结果。模型加载显式使用本地目录；不触发在线权重下载。

## 12. 测试素材与公开数据集

### 12.1 先准备固定素材

本工作区核对时，`test_assets` 根目录已有三个文本文件；**未发现根目录 `img_01.png`、`aud_01.wav`**。旧手册中其他电脑的素材不代表这两个文件已经到位。

| 编号/文件 | 如何取得 | 规格及用途 |
|---|---|---|
| IMG-01 / `img_01.png` | 自己拍摄或取得授权的目标人物 | 正面、无遮挡、均匀光线，固定 512 或 1024 方图；记录裁剪方式 |
| AUD-01 / `aud_01.wav` | 同一授权人物录音 | 建议 5～8 秒中文干声、单声道、无音乐；保留原始录音 |
| `aud_01.txt` | 人工逐字校对 | 与 AUD-01 实际发音一致；UTF-8 |
| `speech_10s.wav` | 另录或固定一段已有授权的语音 | 10 秒，视频模型统一驱动；不应是没有人声的静音 |
| `driving_10s.mp4` | 同一授权人物录制 | 正面、10 秒、自然头动和表情；LivePortrait 使用 |
| `user_16k.wav` | 用户测试话语录音 | 16kHz 单声道；情绪分类和音频 Chat 使用 |
| TXT-SHORT | [已有五条短句](../test_assets/txt_short.txt) | 各 3 轮，共 15 次模型调用 |
| TXT-INT | [已有打断脚本](../test_assets/txt_interrupt.txt) | 3～5 次打断，记录旧声音残留 |
| TXT-3MIN | [已有长文本](../test_assets/txt_3min.txt) | 实际有效播放至少 180 秒 |

格式统一示例（替换真实输入文件名；不覆盖原件）：

```powershell
Set-Location D:\staff_cky\digital-life
ffmpeg -i test_assets/reference_original.wav -ac 1 -ar 24000 -c:a pcm_s16le test_assets/aud_01.wav
ffmpeg -i test_assets/user_original.wav -ac 1 -ar 16000 -c:a pcm_s16le test_assets/user_16k.wav
ffmpeg -i test_assets/speech_original.wav -t 10 -ac 1 -ar 16000 -c:a pcm_s16le test_assets/speech_10s.wav
ffmpeg -i test_assets/driving_original.mp4 -t 10 -r 25 -an -c:v libx264 -pix_fmt yuv420p test_assets/driving_10s.mp4
ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1 test_assets/speech_10s.wav
```

如果源文件短于 10 秒，`-t 10` 不会自动补足；检查实际时长。模型需要不同采样率或人脸尺寸时，从同一原件产生派生文件，记录转换参数和哈希。不要把图片驱动、视频驱动、不同姿态输入的结果当作完全同输入的排名。

### 12.2 无人物素材时先用官方样例

| 模型 | 官方样例位置 | 用途 |
|---|---|---|
| Wav2Lip | 官方下载的 `wav2lip256_avatar1` | 初次浏览器连通 |
| CosyVoice2 | [官方 asset](https://github.com/QwenAudio/CosyVoice/tree/main/asset) 中 `zero_shot_prompt.wav` | TTS 参考；逐字稿见相同提交 example.py |
| GPT-SoVITS | 复用同一 CosyVoice 参考和逐字稿 | 先完成两模型连通，不混用参考音色 |
| emotion2vec | 权重目录 `example/test.wav` | 单次分类与延迟 smoke |
| MuseTalk | 仓库 `data/`、示例 inference YAML | 初次离线生成 |
| LivePortrait | 仓库 `assets/examples/`、默认 inference.py | 人像与视频驱动 |
| SadTalker | 仓库 `examples/source_image/`、`examples/driven_audio/` | 单图音频驱动 |
| EchoMimic V2 | `configs/prompts/infer.yaml` 对应 `assets/` 完整组合 | 图 + 音频 + 姿态序列 |
| OpenVoice V2 | 仓库 resources 与 `demo_part3.ipynb` | V2 转换流程 |

这些样例标记为 `DEMO-*`；官方公开样例不自动等于取得商用肖像/声音授权，也不代替目标人物正式盲评。

### 12.3 TTS 数据：Seed-TTS-Eval（优先）

来源：[官方仓库、数据和评测说明](https://github.com/BytedanceSpeech/seed-tts-eval)，[官方测试包](https://drive.google.com/file/d/1GlSjVfSHkW3-leKKBlfrjuuTGqQ_xaLP/view)。保留 `zh/meta.lst`、参考 WAV 与目标文本的对应关系。下载目录为 `datasets/seed-tts-eval/`。

用户在浏览器手动下载上述测试包，保存为 `D:\staff_cky\digital-life\datasets\seedtts_testset.tar`，解压到 `D:\staff_cky\digital-life\datasets\seed-tts-eval\`，保留内部目录结构。

确认下载到的是实际压缩包而非错误网页。解析 `meta.lst` 时按官方字段读取：样本名、参考文本、参考音频、待合成文本、可选目标真值音频；不能把参考文本当作合成文本。

执行规则：先按文件 ID 排序，seed=4090 固定抽取 20 条调试，再扩成 100 条质量测评；将选中 ID、文本、路径、音频时长、SHA-256 保存到 CSV，所有 TTS 使用同一清单。20 条包含在 100 条内。超长/损坏参考的排除名单与原因也保存，不在看到模型表现后换样本。

评价：速度记录 TTFA、RTF；质量记录 2～3 人盲评和识别错误。需要客观 CER/WER、说话人相似度时，按上游评测脚本额外部署 ASR、WavLM 评测权重到独立环境；不要在被测 TTS 计时期间运行评测模型。本文主部署不包含这些额外质量评测模型。

### 12.4 情绪数据：ESD（优先）

来源：[Emotional Speech Dataset 官方页](https://github.com/HLTSingapore/Emotional-Speech-Data)。官方要求填写研究许可，数据只用于研究；申请和下载入口都在该页面，大陆用户可按页面说明联系数据方。**不要假设公共下载链接免除许可要求**。申请邮件由你自行提交。

到位后放 `datasets/ESD/`。抽取中文 **200 条**，angry/happy/neutral/sad/surprised 各 40 条，seed=4090，尽量平衡说话人，固定 utterance ID 和原始标签。归一为 16kHz 单声道派生 WAV。

emotion2vec 保留九类原始分数：五类外的预测按预先固定规则记作错误/拒识并单独计数，不临时丢弃。Qwen 使用第 11 节同一五类提示。报告准确率、macro-F1、混淆矩阵、无效输出比例和延迟。若存在微调，测试集应按说话人/文本分离；还应注明预训练数据重叠未知，不能自动称为完全独立泛化评估。

### 12.5 可选中文多说话人：AISHELL-3

来源：[OpenSLR SLR93](https://www.openslr.org/93/)，页面提供官方镜像，压缩包约 19GB。适合补充多说话人参考和后续微调，**完成本轮零样本部署不需要先下载全量**。若启用，保留说话人和文本索引，训练、验证、测试分离。

### 12.6 视频实验是否必须下载大数据集

当前 Excel 的主任务是部署和统一素材推理，不要求从零训练，因此先使用授权人物与官方样例即可。需要扩展跨人物质量评测时，再按 [HDTF 官方页](https://github.com/MRzzm/HDTF) 或 [MEAD 官方页](https://github.com/uniBruce/Mead) 的获取和授权要求准备数据；不能用网传整包替代来源记录。LivePortrait 的视频驱动结果单列。

## 13. 归档模型可选部署

四项都在 Excel 选型清单中，但没有主实验行。先完成主路线及其余模型的环境准备，确需研究比较时新增实验编号，避免覆盖 M3080TI-01～10。以下是独立路线和官方入口，不把未经验证的 Windows 安装写成已跑通。

| 模型 | 源码 | 权重 | 建议 |
|---|---|---|---|
| Hallo | [fudan-generative-vision/hallo](https://github.com/fudan-generative-vision/hallo) | [fudan-generative-ai/hallo](https://huggingface.co/fudan-generative-ai/hallo) | Python 3.10；优先 WSL2/Ubuntu，独立扩散环境 |
| F5-TTS | [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) | [SWivid/F5-TTS](https://huggingface.co/SWivid/F5-TTS) | Python 3.10；明确 F5TTS_v1_Base 等具体版本 |
| Fish Speech | [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech) | [fishaudio/s1-mini](https://huggingface.co/fishaudio/s1-mini) | 明确代码版本与权重匹配；不是默认下载所有 Fish 模型 |
| SALMONN 7B | [bytedance/SALMONN](https://github.com/bytedance/SALMONN) | [tsinghua-ee/SALMONN-7B](https://huggingface.co/tsinghua-ee/SALMONN-7B) | Python 3.9；找经典音频版本，不混同视频版 |

### 13.1 F5-TTS 最小研究路线

```powershell
conda create -y -p D:\staff_cky\digital-life\local_models\envs\f5tts python=3.10 pip
conda activate D:\staff_cky\digital-life\local_models\envs\f5tts
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install f5-tts
f5-tts_infer-cli --help
```

权重目录见第 3.2 节。AI 仅安装依赖，不运行会自动拉取权重的默认 CLI；待用户放齐主权重、vocoder 和词表，再显式指定全部本地路径运行。官方预训练权重的非商业限制以 [模型卡](https://huggingface.co/SWivid/F5-TTS) 为准；本表归档排除不应被安装成功改写为可商用。

### 13.2 Hallo（WSL2 / Ubuntu 独立终端）

以下为 Bash，不在 PowerShell 中运行；WSL 内单独安装 Conda，代码和环境放 Linux 文件系统。先在 WSL 执行 `nvidia-smi` 验证 GPU 可见，不安装另一个 Linux 显示驱动。

```bash
conda create -n hallo python=3.10 -y
conda activate hallo
git clone https://github.com/fudan-generative-vision/hallo.git
cd hallo
pip install -r requirements.txt
python scripts/inference.py --help
```

以该提交 `configs/inference/default.yaml` 配置统一图片/音频、模型路径，再按 [官方 inference 用法](https://github.com/fudan-generative-vision/hallo#inference) 运行。3080 Ti 12GB 下仅作边界测试，优先短片、降低分辨率并使用项目支持的节省显存设置；不保证默认配置可运行。

### 13.3 Fish Speech

先选择具体权重代际，再选择匹配源码。`s1-mini` 模型页可能要求登录并接受访问条件。当前 main、历史 1.x、S1、S2 的依赖和命令可能不同，不能共用一条“万能启动命令”。手动下载地址和目录见第 3.2 节。

按 [官方仓库指向的安装和推理文档](https://github.com/fishaudio/fish-speech) 创建独立 Python 环境，安装与选定提交匹配的依赖，再完成“参考音频编码 → 文本语义生成 → 解码 WAV”，或使用该版本官方 WebUI。记录 codec 权重、主模型和提交号，HTTP 部署需显式选择相应接口。`s1-mini` 目前模型卡为 CC-BY-NC-SA-4.0，不作为默认商用候选；其他代际逐项看模型卡。

### 13.4 SALMONN 7B

经典 SALMONN 需要连接层权重以及 Vicuna、Whisper、BEATs 等上游组件，单独下载 `SALMONN-7B` 不代表完整安装。仓库已扩展为模型家族，先按 [经典模型权重页](https://huggingface.co/tsinghua-ee/SALMONN-7B) 找到对应代码/配置；使用其 Python 3.9、torch/transformers/peft 约束，不套用新家族依赖。

按对应 README 下载所有基座，在配置中填写各自本地目录，再使用该版本的 CLI/demo 输入 `user_16k.wav`。优先 WSL2/Linux；3080 Ti 12GB 不作为完整 FP16 默认路线，是否可运行取决于量化、offload、模型版本和缓存，OOM 就如实记录，必要时另测量化/offload。13B 不作为本轮默认目标。保留每个基座的模型卡，不能把连接层许可套用到所有权重。

## 14. 从单模块进入 6 组端到端实验

| 编号 | 视频 | TTS | 情绪 | 前置/记录方式 |
|---|---|---|---|---|
| E2E-01 | Wav2Lip | Edge-TTS | 无 | 先跑自己的基线 |
| E2E-02 | Wav2Lip | CosyVoice2 流式 | emotion2vec CPU | 复用现有 HTTP 插件，先 echo 再 chat |
| E2E-03 | MuseTalk | CosyVoice2 流式 | emotion2vec CPU | 先制备正确实时 Avatar，验证显存共存 |
| E2E-04 | MuseTalk | GPT-SoVITS 流式 | emotion2vec CPU | 核对 GSV HTTP 请求/音频格式适配 |
| E2E-05 | LivePortrait | CosyVoice2 | emotion2vec CPU | 尚需音频→运动与实时后端；无法接入则记阻塞原因 |
| E2E-06 | EchoMimic V2 | CosyVoice2 | emotion2vec CPU | 先评估离线瓶颈；不得把生成后播放当作实时推理达标 |

所有完整组合中的 LLM 沿用 Excel 的云端 API 路线。新机自行设置服务商 URL、模型名和 API key，密钥不写进日志/Markdown。模型服务使用 HTTP，云端流式用 HTTP/SSE；不启用 WebSocket。

### 14.1 E2E-02-3080TI 启动示例（权重齐备后）

已复制并合并本项目 HTTP 服务和 LiveTalking 插件后，在三个独立 PowerShell 窗口运行：

```powershell
# 窗口 1：GPU TTS
Set-Location D:\staff_cky\digital-life
.\local_models\serve-module.ps1 -Model cosyvoice -Reference D:\staff_cky\digital-life\test_assets\aud_01.wav -PromptFile D:\staff_cky\digital-life\test_assets\aud_01.txt
```

```powershell
# 窗口 2：CPU 情绪
Set-Location D:\staff_cky\digital-life
.\local_models\serve-module.ps1 -Model emotion
```

```powershell
# 窗口 3：视频/浏览器服务
conda activate D:\staff_cky\digital-life\local_models\envs\livetalking
Set-Location D:\staff_cky\digital-life\LiveTalking
python app.py --transport webrtc --model wav2lip --avatar_id wav2lip256_avatar1 --tts cosyvoice --TTS_SERVER http://127.0.0.1:9881 --EMOTION_SERVER http://127.0.0.1:9882 --max_session 1
```

先检查健康和独立 HTTP 推理：

```powershell
Invoke-RestMethod http://127.0.0.1:9881/health
Invoke-RestMethod http://127.0.0.1:9882/health
python D:\staff_cky\digital-life\local_models\scripts\module_client.py tts --text '你好，现在开始测试数字人。'
python D:\staff_cky\digital-life\local_models\scripts\module_client.py emotion --audio D:\staff_cky\digital-life\test_assets\user_16k.wav
```

然后连接浏览器，按“echo → 文字 chat → 用户音频+真实逐字稿 chat”分开测。现有 `/human_audio_chat` 需要录音加逐字稿，**没有自动 ASR、VAD 和麦克风端点检测**。普通文字 Chat 不会自动执行情绪分类；接入情绪分类也不代表已实现 TTS 情绪表达控制。具体 API 与音频格式见 [接入说明](../local_models/LiveTalking接入.md)。

## 15. 实验采集、验收及 Excel 回填（权重齐备后）

### 15.1 单模块运行协议

1. 固定素材哈希、模型 revision、代码提交、精度、batch、线程数、分辨率和 seed。先下载全部依赖，再计时。
2. 启动前记整卡空闲显存；单独记录加载和第一次推理，不把下载、预处理、预热混入稳态。
3. 视频模型先用 5～10 秒固定输入，各 3 次；记录成功数、总时长、输出帧数、实际视频长度，注明是否含加载/编码。
4. TTS 统一参考音色缓存，预热 1 次，再五句各 3 次。报告均值、最大值和逐条数据；若报分位数，注明只有 15 条的小样本限制。
5. 情绪先测单条录音重复延迟，再做 ESD 独立样本质量评测；两者分开记录。
6. 开 GPU 采样，保留原始 CSV、输入清单、日志、输出 WAV/MP4、异常堆栈和环境信息。

现有 TTS 入口可直接复用（已复制 `assets/short_benchmark.json`；确认清单正文与 TXT-SHORT 一致）：

```powershell
Set-Location D:\staff_cky\digital-life
.\local_models\run.ps1 -Model cosyvoice -Manifest D:\staff_cky\digital-life\local_models\assets\short_benchmark.json -Reference D:\staff_cky\digital-life\test_assets\aud_01.wav -PromptFile D:\staff_cky\digital-life\test_assets\aud_01.txt -Stream -CacheReference -Warmup 1 -Repeat 3 -SampleGpu
.\local_models\run.ps1 -Model gsv -Manifest D:\staff_cky\digital-life\local_models\assets\short_benchmark.json -Reference D:\staff_cky\digital-life\test_assets\aud_01.wav -PromptFile D:\staff_cky\digital-life\test_assets\aud_01.txt -Stream -CacheReference -Warmup 1 -Repeat 3 -SampleGpu
```

两条依次运行，单模块测试期间关闭常驻 TTS、视频、大音频模型。模型入口 TTFA 是首次获得非空音频数组，不含 HTTP/浏览器；不能拿来代替 E2E 首响应。

### 15.2 端到端采集

采集器在请求前启动；从任意已装 psutil 的 Python 环境运行，不必使用推理环境：

```powershell
Set-Location D:\staff_cky\digital-life
python experiment_monitor/monitor.py --run-id E2E-02-3080TI-audio-chat-r1 --log D:\staff_cky\digital-life\LiveTalking\livetalking.log --note 'RTX3080Ti; wav2lip256; cosyvoice2 HTTP; emotion2vec CPU; warm'
```

先核对 `--log` 是当前服务实际写入的日志。旧 `interrupt_test.py` 的默认 run-id 含 4060；用于新机前先查看 `--help`，显式指定 3080TI 编号（若该版本不支持则记录并单独归档），避免混入旧数据。

按 Excel 阈值逐项验证：

| 指标 | 验收/参考线 | 测量口径 |
|---|---|---|
| 首响应 | ≤1.5 秒 | 用户说完/提交指令 → 浏览器数字人开口发声；注明输入方式 |
| 打断恢复 | ≤1 秒 | 插话/打断 → 旧播放停止并开始响应新内容；停止、恢复分开记 |
| 视频流畅 | ≥25 FPS | 最终输出/浏览器实际表现，不仅 GPU 推理吞吐 |
| 连续稳定 | ≥180 秒 | 实际播放长度，观察卡顿、漂移、显存增长和 OOM |
| 形象/声音/口型 | 各项均值 ≥4/5 | 2～3 人盲评，使用 Sheet 4 的统一标准 |

使用同一时间轴带声录屏或客户端事件校准首声、首帧、停止、恢复。服务端计时不能自动视为浏览器播放时间；手工按键仅作粗测。长文本字数不能证明已连续播放 3 分钟。未接 ASR/VAD 的“文字提交到响应”不能登记为完整语音交互延迟。

### 15.3 回填字段与文件留存

复制 Excel 为 `experiments_results_3080Ti_新机_YYYYMMDD.xlsx`，新增 `M3080TI-*` 和 `E2E-xx-3080TI` 结果行，按原模板结构补齐并核对公式。不要把 3080 Ti 数字写入原 M4090 或 4060 行，也不要改写旧设备数据。工作表 0 新增新机真实硬件、系统、驱动与环境登记；工作表 1 保留模型版本和来源；工作表 2 填单模块；工作表 3 填真实 E2E；工作表 4 填盲评原始分数。

| 字段 | 要求 |
|---|---|
| 峰值显存 | 整卡采样和进程分配器分开；注明 MiB→GiB 的换算，1GiB=1024MiB |
| FPS | 注明计时范围；`1000/FPS` 是倒数换算，不是独立逐帧计时 |
| 视频 RTF | 整次或纯生成秒数 / 实际成片秒数；明确计时范围 |
| TTS RTF | 完整生成秒数 / 实际音频秒数 |
| 首包 | 明确模型数组、HTTP PCM、浏览器首声，单位 ms/s 不混用 |
| 状态 | 已安装、smoke 通过、正式实测、失败、未测分别注明 |
| 空值 | 未测留空；不适用填 `-`；失败记原因，不填 0 假装成功 |

保留原表公式：尤其单帧耗时、总首响应、盲评分数汇总、自动达标结论，不用手工输入覆盖公式。Excel 达标结论还受评分和合规字段影响，不能仅 FPS 通过就宣称完整验收。

每个批次建议保存：

```text
results3080ti/<日期_模型_配置>/
  environment.txt       # GPU/驱动/系统/Python/torch/CUDA/源码HEAD
  pip-freeze.txt
  config.yaml
  input_manifest.csv   # 素材路径、时长、标签、SHA256
  trials.csv           # 每次测量，包含失败
  samples.csv          # GPU采样
  run.log
  outputs/             # WAV、MP4或JSON
  recording/           # E2E带声录屏
```

安装成功后在对应环境导出：

```powershell
python -m pip freeze | Set-Content -Encoding utf8 D:\staff_cky\digital-life\local_models\manifests\当前模型-pip-freeze-new3080ti.txt
conda env export --no-builds | Set-Content -Encoding utf8 D:\staff_cky\digital-life\local_models\manifests\当前模型-conda-new3080ti.yaml
Get-ChildItem D:\staff_cky\digital-life\test_assets -File | Get-FileHash -Algorithm SHA256 | Export-Csv -NoTypeInformation -Encoding utf8 D:\staff_cky\digital-life\local_models\manifests\test-assets-sha256.csv
```

“当前模型”替换为实际环境名；不要让后一个模型覆盖前一个记录。freeze 中的旧盘符、本地 wheel URI 和 editable 路径迁移时要单独处理。

## 16. 常见失败与完成清单

| 现象 | 优先检查 |
|---|---|
| torch 是 CPU 版 | 是否激活正确环境、是否被 requirements 覆盖 CUDA wheel |
| DLL / NumPy ABI 错误 | NumPy 主版本、VC++ 运行库、PATH 是否混入其他环境 |
| MMCV 无法导入 ops | torch2.0/cu118/cp310/Windows wheel 是否匹配 |
| `pkg_resources` 找不到 | 旧项目按已记录约束使用 setuptools<81；不要全局降级 |
| 权重下载后只有很小文本 | 是否 Git LFS 指针/HTML 错误页；核对文件大小和 SHA-256 |
| GSV 找不到模型/中文前端 | custom 路径、四类 v2 资源、G2PW/fastText/NLTK |
| CosyVoice 规范化失败 | WeText 真实 FST、本地前端补丁及环境变量 |
| MuseTalk 无法启动实时 Avatar | 离线权重不够；先生成对应版本 Avatar |
| HTTP 健康正常但页面无音视频 | WebRTC 连接、浏览器自动播放限制、实际会话和媒体端口 |
| 3080 Ti 显存不足/OOM | 是否多个服务同时常驻；输入帧数、分辨率、batch和精度；记录失败再单独降配 |
| 模型“快”但端到端慢 | LLM 分句、TTS 首块、队列、编码、播放缓冲分阶段看 |

- [ ] 工具和驱动可用，各 GPU 环境通过实际 CUDA 运算。
- [ ] 10 个 M3080TI 模型有明确状态（包含环境就绪、推理待适配或显存不足），权重路径、源码与依赖已记录。
- [ ] 每个已成功模型至少保存一个有效输出和原始日志。
- [ ] IMG-01、AUD-01、逐字稿、短句、长文、打断及驱动视频完整并固定哈希。
- [ ] ESD 许可及数据落实；未到位时如实标记情绪质量待测。
- [ ] 单模块冷/热和正式重复测量分开，E2E 没有套用单模块延迟。
- [ ] 实测能接通的 E2E 组合完成短句、长播、打断、盲评；未接入的写明缺口。
- [ ] 新机 Excel 副本与原始结果一并归档。

模型代码许可、权重许可、第三方模型和人物素材使用范围分别保留来源。Wav2Lip、归档 TTS 和部分第三方组件已有用途限制，部署实验通过不会改变其授权条件；商业交付沿用 Excel 的逐项复核流程。
