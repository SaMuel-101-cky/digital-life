# `experiments_results_RTX4090_TTS补测.xlsx` 全模型商用合规溯源复核报告

> **核查对象**：[experiments_results_RTX4090_TTS补测.xlsx](../experiments_results/experiments_results_RTX4090_TTS补测.xlsx)（覆盖 `Sheet 1: 1_模型选型与合规清单` 全部 19 个模型，以及 `Sheet 3: 3_全链路端到端对比` 中的商用合规状态列）  
> **核查口径**：按「代码仓库 LICENSE → 权重仓库 Model Card → 实际加载子权重 BOM（主干/VAE/音频编码器/人脸检测与分割）→ 上游基座与训练数据集协议」四层向上溯源，遵循**木桶效应**（最严格子组件决定整条链路是否可开箱商用）。
>
> **合规免责说明**：本文档属于工程侧开源协议与权重血缘尽调，用于暴露明显合规风险和统一实验表口径；正式商业上线或对外签约前，仍须由法务结合本机权重目录内的原始 `LICENSE` 文本做最终签字确认。

---

## 一、核心结论：原 Excel 存在的 4 类问题与已执行的修订

整体来看，原 Excel 已具备较强的合规意识（如准确排除了 `Wav2Lip`、`F5-TTS`、`Fish Speech`，并识别了 `SALMONN` 7B/13B 差异与 `LivePortrait` 的 InsightFace 问题），但沿上游权重链路逐层深挖后，发现 **4 类需要修正或补充的问题**（均已同步回填至 `experiments_results_RTX4090_TTS补测.xlsx`）：

1. **严重偏乐观误判（已下调评级）**
   - **`emotion2vec`（`emotion2vec_plus_large`）**：原表标为「可商用」，但实际上游权重在 FunASR / ModelScope 体系挂的是偏研究参考性质的自定义 `MODEL_LICENSE`，且训练语料包含严格禁商用的学术数据集 **IEMOCAP**，不能直接标为「可商用」，已下调为 **「待核验」** 并在备注写明非商用风险及替代路径。
2. **遗漏“真正卡脖子”的子权重风险（已补齐红线说明）**
   - **`MuseTalk`**：原表备注提及 HDTF、SD-VAE、DWPose、S3FD，但遗漏了最关键的 **`face-parsing.PyTorch`（`79999_iter.pth`）**——该 BiSeNet 权重基于 **CelebAMask-HQ** 训练，明确**严禁商业用途**，商用落地必须替换该分割权重或改用几何椭圆羽化遮罩。
   - **`SadTalker`**：原表标为「待核验」；溯源确认其核心 3DMM 权重依赖瑞士巴塞尔大学 **Basel Face Model（BFM，严格禁商用，需向 Unitectra 付费授权）** 及 Wav2Lip 血缘，已下调为 **「权重禁商用」**。
   - **`GPT-SoVITS`**：核心推理权重可商用，但配套 **UVR5** 人声分离工具含部分非商用第三方权重，已在备注中明确隔离边界。
3. **过保守结论细化 & 新 TTS 溯源补录**
   - **`EchoMimic V2`**：原表标「待核验」；实际蚂蚁自训 4 个主权重与代码均为 **Apache-2.0**，主要约束来自底层 **SD 1.5 / `sd-image-variations`（CreativeML Open RAIL-M）**，已细化更新为 **「有条件可商用」**。
   - **4 个新入围 TTS（`Fun-CosyVoice3-0.5B-2512`、`Fun-CosyVoice3-0.5B-2512_RL`、`dots.tts-mf-2steps`、`VoxCPM2`）**：原表「可商用」结论**完全准确**（全栈 Apache-2.0，且表格 `P19:Q22` 已附带官方 GitHub/HF 超链接），本次补充了上游底座与人格权合规备注，并将跳号序号 `19` / `20` 顺延修正为 `18` / `19`。
4. **`Sheet 1` 与 `Sheet 3` 内部口径冲突（已统一）**
   - 原 `Sheet 3` 中 `E2E-06-4060`（`V22`，EchoMimic V2）、`E2E-03-4060`（`V19`，MuseTalk）、`E2E-04-4060`（`V20`，MuseTalk）直接填了「可商用」，与 `Sheet 1` 和 4090 行不一致，已统一修正为 **「待核验」**；
   - `E2E-01` / `E2E-02` 及对应 4060 行（`V5`、`V6`、`V17`、`V18`）使用明确禁商用的 `Wav2Lip`，已由「待核验」修正为 **「存在禁商用组件」**（完全符合单元格下拉列表与 `W` 列公式枚举）。

---

## 二、全部 19 个模型逐项核查总表（对照 Excel `Sheet 1`）

| 序号 | 模型名称 | 原 Excel 结论 | 复核后结论（已回填） | 调整类型 | 核心卡点 / 上游关键链路 |
| :---: | --- | --- | --- | :---: | --- |
| 1 | **LiveTalking** | 可商用(按子模块) | **可商用(按子模块)** | 维持 | 代码 Apache-2.0，无自有权重；README 要求公开发布到 B 站/抖音/视频号等平台保留 LiveTalking 水印/Logo，商用前需由法务确认该附加声明的约束边界 |
| 2 | **Wav2Lip** | 不可商用 | **不可商用** | 维持 | 官方 README 明确禁商用，训练数据 LRS2 亦限非商业研究 |
| 3 | **MuseTalk** | 有条件可商用 | **有条件可商用** | 补强红线 | 主代码与 v1.5 权重 MIT、`sd-vae-ft-mse` MIT、`DWPose (dw-ll_ucoco_384)` Apache-2.0、Whisper MIT；**但默认 `face-parsing` (`79999_iter.pth`) 基于 CelebAMask-HQ 训练严禁商用**，且含 HDTF 数据集声明 |
| 4 | **LivePortrait** | 有条件可商用 | **有条件可商用** | 补强红线 | 核心渲染权重 MIT；但默认捆绑的 **InsightFace（`det_10g` / `2d106det` / `landmark.onnx`）明确严禁商用**，开箱不可直接商用，须替换检测/关键点模型或购买授权 |
| 5 | **EchoMimic V2** | 待核验 | **有条件可商用** | 细化更新 | 代码与蚂蚁自训 4 个主权重（UNet / Motion / PoseEncoder）均为 Apache-2.0；受底层 **SD 1.5 / `sd-image-variations`（CreativeML Open RAIL-M）** 与 Whisper（MIT）约束，另需核查姿态提取是否含 InsightFace |
| 6 | **Hallo** | 有条件可商用 | **有条件可商用** | 补强红线 | 主权重 MIT，但捆绑 **SD 1.5（Open RAIL-M）** 且明确依赖 **InsightFace（禁商用）**，开箱不可直接商用 |
| 7 | **SadTalker** | 待核验 | **权重禁商用** | **下调** | 代码已改 Apache-2.0，但默认权重依赖 **Basel Face Model（BFM，严格禁商用）** 及 Wav2Lip 血缘、GFPGAN 等，未另购 BFM 授权前不可商用 |
| 8 | **CosyVoice 2** | 可商用 | **可商用** | 维持 | 代码与 `CosyVoice2-0.5B` 权重（含 Qwen2.5 底座、`campplus`、`speech_tokenizer_v2`、WeTextProcessing）均为 **Apache-2.0**；克隆真实音色须获合法授权 |
| 9 | **GPT-SoVITS** | 可商用 | **可商用** | 补强边界 | 主代码与基础权重 MIT、`chinese-roberta-wwm-ext-large` Apache-2.0、`TencentGameMate/chinese-hubert-base` MIT（WenetSpeech CC-BY-4.0）；**但配套 UVR5 中部分第三方分离权重禁商用**，生产推理勿打包非商用分离模型 |
| 10 | **OpenVoice V2 + MeloTTS** | 可商用 | **可商用** | 维持 | 全链路纯净：OpenVoice V2（MIT）+ MeloTTS（MIT）+ Google BERT（Apache-2.0）+ WavMark（MIT） |
| 11 | **F5-TTS** | 权重禁商用 | **权重禁商用** | 维持 | 代码 MIT，但官方权重因 Emilia 数据集采用 **CC-BY-NC-4.0** 禁商用 |
| 12 | **Fish Speech** | 权重禁商用 | **权重禁商用** | 维持 | v1.x 权重 CC-BY-NC-SA-4.0，新版采用 Fish Audio Community/Research License 限制商业托管 |
| 13 | **emotion2vec** | **可商用** | **待核验** | **重要下调** | 代码仓库 MIT，但 `emotion2vec_plus_large` 权重沿用 FunASR/ModelScope 自定义 `MODEL_LICENSE`（偏学习参考，非明确无限制商用授权），且训练语料含 **IEMOCAP（严格非商用）** |
| 14 | **Qwen2-Audio** | 可商用 | **可商用** | 维持 | `Qwen/Qwen2-Audio-7B-Instruct` 代码与权重均为 **Apache-2.0**（不同于一代 Qwen-Audio 的 Tongyi Qianwen 协议） |
| 15 | **SALMONN** | 有条件可商用 | **有条件可商用** | 维持 | 7B 基于 Vicuna v1.5（Llama 2 社区许可 + ShareGPT 争议），13B 基于 LLaMA-1 禁商用；Whisper/BEATs 无障碍 |
| 16 | **Fun-CosyVoice3-0.5B-2512** | 可商用 | **可商用** | 补录溯源 | 阿里 FunAudioLLM 官方发布，代码与权重（Qwen2 底座 + Flow DiT + HiFT + 3D-Speaker CAM++）全套 **Apache-2.0** |
| 17 | **Fun-CosyVoice3-0.5B-2512_RL** | 可商用 | **可商用** | 补录溯源 | 同上，官方 RL 微调权重，全套 **Apache-2.0** |
| 18（原 19） | **dots.tts-mf-2steps** | 可商用 | **可商用** | 补录溯源/修序号 | studio-dots-ai 发布，官方明确声明代码与全部 checkpoint 为 **Apache-2.0**；上游底座 Qwen2.5（Apache-2.0）+ AudioVAE + CAM++（Apache-2.0） |
| 19（原 20） | **VoxCPM2** | 可商用 | **可商用** | 补录溯源/修序号 | OpenBMB / 面壁智能发布，基于 MiniCPM-4（Apache-2.0），官方明确标注 **Apache-2.0 & Commercial-Ready**；可选降噪器 ZipEnhancer 同属 ModelScope Apache-2.0 |

---

## 三、重点模型深度溯源细节

### 1. `emotion2vec`（为什么下调为「待核验」）
- 原表依据为“HF 标 MIT、ModelScope 标 Apache-2.0”，但进一步核查权重发布条款与训练数据：
  1. `emotion2vec_plus_large` 权重在 FunASR / ModelScope 体系中沿用自定义 `MODEL_LICENSE`（条款强调“参考与学习”，缺少明确的无限制商业分发/商业 SaaS 授权）；
  2. 其训练语料包含 **IEMOCAP**（美国南加州大学 USC SAIL 维护，明确限定 **Non-Commercial Research Only**）。
- **工程替代方案**：若商业交付需要本地情绪识别且追求零合规争议，建议优先采用 **Apache-2.0 的 `Qwen2-Audio-7B-Instruct`**（4-bit/8-bit 量化或独立部署）或由对话 LLM 结合文本上下文输出情绪标签；若继续使用 `emotion2vec+`，须先取得作者/通义团队的书面商用许可。

### 2. `MuseTalk`（如何彻底扫清商用障碍）
- MuseTalk 的核心代码、v1.5 权重（MIT）、`sd-vae-ft-mse`（MIT）、`DWPose`（Apache-2.0）、`Whisper`（MIT）本身均允许商用；
- 真正的暗坑在于贴回原图做脸部遮罩时默认加载的 `face-parsing.PyTorch` 权重 `79999_iter.pth`，该权重基于 **CelebAMask-HQ**（严格禁商用数据集）训练。
- **工程规避方案**：
  - 在「预生成动作底图 + 实时 MuseTalk 口型」交付路线中，可直接采用**几何椭圆羽化遮罩**（与本项目已实现的嘴周羽化思路一致），或替换为合法商业数据集训练的分割模型，从而彻底移除 `79999_iter.pth`；
  - 同步在法务评审时确认 HDTF 训练数据边界及 LiveTalking 水印条款。

### 3. 4 个新入围 TTS（CosyVoice3 / RL / dots.tts / VoxCPM2）
- 4 个模型均已完成本地源码与上游协议核对，**全部属于纯 Apache-2.0 商用第一梯队**：
  - `CosyVoice3` / `CosyVoice3-RL`：Qwen2 底座 + Flow DiT + HiFT + CAM++，全栈 Apache-2.0；
  - `dots.tts-mf-2steps`：Qwen2.5 底座 + 48 kHz AudioVAE + CAM++，官方 README 明确声明代码与所有 checkpoint 均为 Apache-2.0；
  - `VoxCPM2`：MiniCPM-4 底座 + 48 kHz AudioVAE V2，官方明确标注 *Fully Open-Source & Commercial-Ready (Apache-2.0)*（已不再采用早期 MiniCPM-V 的商业登记问卷制）。
- **共同非协议合规要求（人格权与 AI 监管）**：所有声音克隆模型在商业落地时，都必须确保**取得目标声源本人（或数字生命场景下逝者近亲属）的书面授权**，并对 AI 生成语音进行显著标识，严禁冒充与欺诈。

### 4. 附：2025–2026 新视频驱动候选合规速览（供后续扩表参考）
- **SoulX-FlashHead Pro**：代码 + DiT（基于 Wan2.1）+ Wan2.1 VAE + wav2vec2 + MediaPipe **全栈 Apache-2.0** → **可商用**。
- **SoulX-FlashHead Lite**：因使用 Lightricks **LTX-Video 0.9 VAE**（社区 / Open RAIL-M 协议，含使用限制及商业营收门槛）→ **有条件可商用**（商用前须核对本地 `VAE_LTX` 具体许可版本条款）。
- **Ditto-TalkingHead**：代码与 `lmdm` 扩散权重 Apache-2.0，LivePortrait 渲染主干 MIT，但权重包捆绑了 **InsightFace（`det_10g` / `2d106det` / `landmark203`，严禁商用）** → **有条件可商用（默认包开箱不可商用，须替换 InsightFace 或另购授权）**。

---

## 四、`Sheet 3: 3_全链路端到端对比` 合规列口径统一明细

为保证与 `V5:V23` 下拉校验（`可商用 / 存在禁商用组件 / 待核验`）及 `W` 列验收公式完全兼容，已同步更新以下单元格：

| 单元格 | 方案编号 | 原值 | 修正后 | 修正依据 |
| --- | --- | --- | --- | --- |
| `V5` / `V6` | `E2E-01` / `E2E-02` | 待核验 | **存在禁商用组件** | 底层 `Wav2Lip` 明确禁商用 |
| `V17` / `V18` | `E2E-01-4060` / `E2E-02-4060` | 待核验 | **存在禁商用组件** | 底层 `Wav2Lip` 明确禁商用 |
| `V19` / `V20` | `E2E-03-4060` / `E2E-04-4060` | 可商用 | **待核验** | 与 `Sheet 1` 及 4090 行对齐：MuseTalk 须替换 `face-parsing`，且含 `emotion2vec` 风险 |
| `V22` | `E2E-06-4060` | 可商用 | **待核验** | 与 `Sheet 1` 及 `V10` 对齐：EchoMimic V2 受 SD 1.5 Open RAIL-M 约束且含 `emotion2vec` |
| `V12`–`V16` | `E2E-08/10/11/13/14` | 待核验 | **待核验**（维持） | TTS 侧（CosyVoice 2/3、dots.tts、VoxCPM2）已全线 Apache-2.0；待视频侧移除 MuseTalk `face-parsing` 并确认 LiveTalking 水印边界后可升为「可商用」 |
