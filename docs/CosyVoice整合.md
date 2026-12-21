# CosyVoice2 与 LiveTalking

本仓库维护服务、插件和启动入口。上游源码、环境和权重留在本机；无需复制同事的 E 盘目录。以 `main@1671869` 为基础，参考 `feature/deployment_test@1e964f1` 的 CosyVoice 流式桥接，保留 instruct2 模式并增加零样本模式。没有引入其 CIVAL 评测模块或其他模型补丁。

## 路径和环境

`--local-root` 指向含 `LiveTalking/`、`local_models/`、`test_assets/` 的本机目录；省略时取启动脚本所在仓库。使用独立 worktree 时，显式指回已有资源目录。

- CosyVoice：`local_models/envs/cosyvoice/python.exe`，已安装 CosyVoice 固定源码依赖。
- LiveTalking：`local_models/envs/livetalking/python.exe`。
- 上游基线：CosyVoice `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`；LiveTalking `2aa3ca11ab48d519997bed3b9a274faaa68c4604`。
- 主权重：`local_models/repos/tts/CosyVoice/pretrained_models/CosyVoice2-0.5B/`。
- 文本规范化：`local_models/models/wetext/{zh,en}/tn/{tagger,verbalizer}.fst`。
- 默认参考音频：`test_assets/tts/reference_demo/reference.wav`。

服务启动前校验本地资源，禁止 ModelScope 下载，设置 Hugging Face 离线模式，并将 WeText 映射到本地 FST。缺文件时直接报错。默认使用 PyTorch 路线，不需要 batch tokenizer、TensorRT flow ONNX 或 TensorRT 引擎。

本机已有服务依赖；缺少包时仅在 CosyVoice 环境执行 `python -m pip install -r integrations/cosyvoice/requirements.txt`。不将两套模型依赖装到同一个环境。

## 启动

在含这两个启动脚本的仓库目录打开 PowerShell。第一个窗口启动 TTS：

~~~powershell
$localRoot = 'D:\staff_cky\digital-life'
& "$localRoot/local_models/envs/cosyvoice/python.exe" -B -m integrations.cosyvoice.server --local-root $localRoot
~~~

服务监听 `127.0.0.1:9881`。`GET /health` 返回模型就绪、忙闲状态及音频格式。CLI 可覆盖 `--cosyvoice-root`、`--model-dir`、`--wetext-dir`、`--prompt-wav`、`--host`、`--port`。默认 FP32，可用 `--fp16` 另做验证。

默认 instruct2 复用同事的中文表达指令；可用 `--instruct-text` 覆盖，指令保留模型要求的 `<|endofprompt|>` 分隔符。零样本模式使用参考声音与准确逐字稿：

~~~powershell
& "$localRoot/local_models/envs/cosyvoice/python.exe" -B -m integrations.cosyvoice.server --local-root $localRoot --mode zero-shot --prompt-wav "$localRoot/test_assets/tts/reference_seed/reference.wav" --prompt-text-file "$localRoot/test_assets/tts/reference_seed/transcript.txt"
~~~

第二个窗口先检查注册，再启动 LiveTalking：

~~~powershell
$localRoot = 'D:\staff_cky\digital-life'
& "$localRoot/local_models/envs/livetalking/python.exe" -B -m integrations.cosyvoice.launcher --local-root $localRoot --check
& "$localRoot/local_models/envs/livetalking/python.exe" -B -m integrations.cosyvoice.launcher --local-root $localRoot --tts-server http://127.0.0.1:9881 --transport webrtc --model wav2lip --avatar_id wav2lip256_avatar1 --max_session 1 --listenport 8013
~~~

打开 `http://127.0.0.1:8013/index.html`，连接后先发 Echo 文本。Chat 另外依赖本机 LLM 配置。直接运行上游 `app.py --tts cosyvoice` 不会加载此插件，需使用本仓库入口。

启动器在内存中修改并加载 BaseAvatar 的 TTS 注册映射，不落盘修改上游。遇到不匹配的源码布局会拒绝启动。以后升级上游时先跑注册检查。LivePortrait 启动器现可注册同一 CosyVoice 插件，组合方式见 [LivePortrait 调试说明](liveportrait.md)；实际模型联调仍需单独执行。

## 协议与边界

`POST /tts` 接收表单 `text`，输出裸 PCM16、小端、单声道、16kHz；响应头同时声明格式。插件不依赖网络分块边界，按 LiveTalking 的 `BaseTTS.chunk` 重组帧并补齐尾帧，保留事件元数据。重采样器保留跨模型音频块的状态。

单个模型实例串行使用；已有请求时返回 409，不积压推理任务。空文本返回 400，首音频前推理失败/无音频返回 502。首块发出后的错误会终止响应并记录日志，不能再修改 HTTP 状态码。

打断后插件停止向 Avatar 排队旧音频；已排入传输队列的数据遵循 LiveTalking 的清理行为。正在等待的 HTTP 读取有 60 秒超时；为确保固定上游版本完成线程和缓存清理，断开后服务会完成当前请求并丢弃剩余输出；此期间新请求返回 409。没有参考特征缓存，也不承诺多会话并发性能。

## 验证

测试需本地 LiveTalking 基线和 CosyVoice 环境中的 FastAPI/httpx；不加载权重：

~~~powershell
$env:DIGITAL_LIFE_LOCAL_ROOT = $localRoot
& "$localRoot/local_models/envs/cosyvoice/python.exe" -B -m unittest discover -s tests -v
~~~

两服务启动后，LiveTalking 环境可执行真实传输检查：

~~~powershell
& "$localRoot/local_models/envs/livetalking/python.exe" -B ./tests/smoke_cosyvoice_webrtc.py --base-url http://127.0.0.1:8013 --out ./local_models/results/cosyvoice-integration
~~~

测试检查解码音频非静音和视频帧，输出 WAV/JSON；不代替音质、口型同步、端到端性能评测。机器生成的输出留在忽略目录，不提交模型或素材。

## 后续事项

当前验收范围是正常启动、合成与播放。独立审查发现的异常恢复问题及其他扩展记录在 [CosyVoice 待办](archive/CosyVoice待办.md)，按用户要求留待后续实现。
