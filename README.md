# Digital Life 数字人实验项目

本仓库用于协作开发和复现数字人实验。项目用 LiveTalking 集成语音合成、数字人驱动和语音情绪识别，对各模块进行单项评测，再组合验证端到端延迟、帧率和交互表现。

## 目录结构

```text
digital-life/
├── docs/                         # 部署手册和实验流程
├── experiments_results/          # 实验工作簿
├── task background/              # 项目背景
├── LiveTalking/                  # 本地上游仓库，端到端框架及 Wav2Lip 后端
├── local_models/
│   ├── repos/
│   │   ├── tts/                  # CosyVoice、GPT-SoVITS、OpenVoice、MeloTTS、Seed-TTS 评测
│   │   ├── avatar_animation/     # MuseTalk、LivePortrait、SadTalker、EchoMimic V2
│   │   └── emotion/              # emotion2vec、Qwen2-Audio 源码及评测
│   ├── envs/                     # 各模型的本地 Conda 环境
│   ├── models/                   # 集中存放的本地模型权重和辅助资源
│   ├── cache/                    # 包管理器及模型库缓存
│   └── tmp/                      # 本地临时文件
├── test_assets/                   # 共享测试文本和本地测试素材
├── datasets/                      # 本地评测数据集
└── results3080ti/                 # 本地日志、指标及音视频结果
```

## 开始实验

1. 克隆本仓库后，按[部署与实验执行手册](docs/RTX3080Ti_全新电脑_模型部署与实验执行手册.md)第 3.1 节拉取上游源码，并核对固定提交及子模块。手册中的 `local_models/repos/<仓库>` 路径需加上对应的模块目录，例如 `local_models/repos/tts/CosyVoice`。LiveTalking 位于项目根目录。
2. 按手册在 `local_models/envs/` 下创建独立的 Conda 环境，安装各模块依赖并验证 CUDA 或 CPU 运算。
3. 将权重放到手册指定的位置，仓库内的权重路径也要按上一步的模块目录映射。Wav2Lip 权重放在 `LiveTalking/models/wav2lip.pth`，CosyVoice2 权重放在 `local_models/repos/tts/CosyVoice/pretrained_models/CosyVoice2-0.5B/`，emotion2vec 权重放在 `local_models/models/emotion2vec_plus_large/`。
4. 先运行单模块实验，再运行需要的端到端组合。把归档指标填入实验工作簿，批次原始输出保存在本机的 `results3080ti/`。

## 协作约定

项目维护的脚本、评测源码和配置可以随仓库共享。项目维护的评测入口统一放在仓库根目录的 `eval/` 下。上游项目各自保留 Git 历史，本仓库通过部署手册记录来源和版本。依赖环境、模型权重、素材、数据集和实验产物保存在本机，Git 中用 `.gitkeep` 保留目录入口。API 密钥写入本机的 `.env` 或环境变量。

## CosyVoice 整合

使用本仓库维护的服务与 LiveTalking 启动入口，参见 [CosyVoice 整合说明](docs/CosyVoice整合.md)。支持 instruct2 和零样本模式，沿用本地环境与权重。

## 数字人补丁与测评

模型计时补丁和可迁移的端到端/离线测评入口统一放在 [eval](eval/README.md)。包含固定版本预检、补丁安装、Echo/Chat 测试及 GPU 采样；原始结果保存在本机忽略目录。

## LivePortrait 与统一整合

本地 FasterLivePortrait/JoyVASA 适配器已接入当前 CosyVoice 插件和 eval/E2E-05，见 [LivePortrait 启动说明](README-liveportrait.md)。合入范围、验证和本地资源约定见 [main 合入说明](docs/main合入说明.md)。
