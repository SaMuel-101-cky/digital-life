# main 合入准备

候选分支：codex/main-integration。main 当前基线为 1671869。

## 整合内容

- CosyVoice2 本地服务与 LiveTalking TTS 插件，支持 instruct2/zero-shot。
- 远程 feature/deployment_test@1e964f1 的五份数字人计时补丁、来源清单和本地安装工具。
- eval 下的端到端、GPU 采样、离线测评、批量启动与 Avatar 制备入口。
- 本地 LivePortrait-adapter@9ffe5c5 的 FasterLivePortrait/JoyVASA 分段后端及 Windows 兼容处理，保留 Git 合并历史。
- LivePortrait 启动器复用当前 CosyVoice 插件，eval 增加 liveportrait/E2E-05 路由；本机 opset20 YAML 已纳入版本管理。
- 纳入 main 工作区已有的 test_assets 忽略策略，并增加 FasterLivePortrait checkout 忽略规则。第三方源码、环境、权重、音视频和结果不入库。

## 验证范围

已通过 CPU 单元测试（tests 下 31 项及原时间轴 3 项）、Python/PowerShell 语法检查，以及不加载权重的组合插件/worker 路径检查、E2E-05 参数预览。当前机器上的五份补丁此前已应用，重复预检识别已应用。

本轮没有启动模型或进行 GPU/音视频测评。CosyVoice 已记录的异常恢复、测评客户端首次媒体初始化等待、分段后端实时性与打断表现仍以待办和实际测评为准；不能用这次代码检查替代模型验收。

## 合入与协作

本轮准备候选分支，不移动 main、不推送。原 main 工作区中的 .gitignore 修改及 FasterLivePortrait 本地 checkout 保留在原处。候选分支已包含该 .gitignore 的已知修改，合入前仍需妥善保存原工作区改动，避免 Git 因有本地修改而拒绝覆盖；不建议 reset/清理本地模型目录。

评审可从 README-liveportrait.md、docs/CosyVoice整合.md 和 eval/README.md 进入。新增机器先克隆主仓库，再按记录准备上游固定版本、本地环境和模型，执行补丁预检/安装。不要把本机忽略目录当成可随 Git 自动共享的资产。

建议提交/PR 标题：整合 CosyVoice、LivePortrait 与数字人测评工具。

建议描述：在统一仓库中维护本地 TTS 与数字人后端接入、固定版本计时补丁及可迁移测评入口。LivePortrait 可复用 CosyVoice，E2E-05 使用同一入口；本地资源通过 local-root 指定。已完成无模型加载的单元与启动检查，实际模型性能和音视频验收由使用者执行。
