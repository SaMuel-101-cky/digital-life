const $ = id => document.getElementById(id);

const VIDEO_META = {
  flashhead_lite_realtime: {
    label: "FlashHead Lite 实时优化",
    mode: "流式交互",
    desc: "Windows · 512×512 · 原生视频分片 · 首轮预热和提前渲染",
  },
  fusion: {
    label: "LivePortrait + MuseTalk 融合",
    mode: "分段交互",
    desc: "LivePortrait 驱动头部与表情动作 + MuseTalk 嘴型融合去重影",
  },
  musetalk_realtime: {
    label: "MuseTalk 实时优化",
    mode: "流式交互",
    desc: "低延迟流式优化链路，支持内置官方 sun 或自定义人像底图",
  },
  wav2lip: {
    label: "Wav2Lip (256)",
    mode: "在线交互",
    desc: "轻量实时口型同步基线（256 分辨率）",
  },
  musetalk: {
    label: "MuseTalk",
    mode: "在线交互",
    desc: "高质量实时嘴型驱动模型",
  },
  liveportrait: {
    label: "LivePortrait",
    mode: "分段交互",
    desc: "单图生成自然头部动作与表情",
  },
  echomimic_v2: {
    label: "EchoMimic V2",
    mode: "分段交互",
    desc: "音频驱动扩散式表情与姿态生成",
  },
  flashhead_lite: {
    label: "SoulX-FlashHead Lite",
    mode: "分段交互",
    desc: "1.3B 轻量化 LTX VAE 驱动，原生微表情与头姿（512×512）",
  },
  flashhead_lite_inhale: {
    label: "SoulX-FlashHead Lite · 吸气打断",
    mode: "分段交互 · 吸气过渡",
    desc: "说话时点击打断或发送新消息，短暂吸气后回到待机。内置角色使用专用动作，自定义和合成照片使用轻微起伏。",
  },
  flashhead_pro: {
    label: "SoulX-FlashHead Pro",
    mode: "分段交互",
    desc: "1.3B Wan VAE 高画质微表情与头姿驱动（512×512，显存需求较高）",
  },
  ditto: {
    label: "Ditto-TalkingHead",
    mode: "分段交互",
    desc: "运动空间扩散头姿与口型驱动，身份保持稳健",
  },
};

const TTS_META = {
  cosyvoice: {
    label: "CosyVoice2",
    tag: "声音克隆",
    desc: "零样本声音克隆，需上传参考录音与对应文字",
    needsAudio: true,
    needsTranscript: true,
  },
  cosyvoice3: {
    label: "CosyVoice3 常规版",
    tag: "声音克隆",
    desc: "Fun-CosyVoice3-0.5B-2512 零样本声音克隆，需上传参考录音与对应文字",
    needsAudio: true,
    needsTranscript: true,
  },
  "gpt-sovits": {
    label: "GPT-SoVITS",
    tag: "声音克隆",
    desc: "声音克隆合成，需上传参考录音与对应文字",
    needsAudio: true,
    needsTranscript: true,
  },
  openvoice: {
    label: "OpenVoice V2 + MeloTTS",
    tag: "音色转换",
    desc: "MeloTTS 合成 + OpenVoice 音色克隆，需上传参考录音（文字可选）",
    needsAudio: true,
    needsTranscript: false,
  },
  edgetts: {
    label: "Edge TTS",
    tag: "固定音色",
    desc: "云端固定音色合成，无需参考录音与参考文字",
    needsAudio: false,
    needsTranscript: false,
  },
};

const PRESETS = [
  {id: "融合方案", label: "融合方案", video: "fusion", tts: "cosyvoice"},
  {id: "MuseTalk 实时优化", label: "MuseTalk 实时优化", video: "musetalk_realtime", tts: "cosyvoice"},
  {id: "E2E-01", label: "E2E-01 (Wav2Lip + Edge TTS)", video: "wav2lip", tts: "edgetts"},
  {id: "E2E-02", label: "E2E-02 (Wav2Lip + CosyVoice2)", video: "wav2lip", tts: "cosyvoice"},
  {id: "E2E-03", label: "E2E-03 (MuseTalk + CosyVoice2)", video: "musetalk", tts: "cosyvoice"},
  {id: "E2E-04", label: "E2E-04 (MuseTalk + GPT-SoVITS)", video: "musetalk", tts: "gpt-sovits"},
  {id: "E2E-05", label: "E2E-05 (LivePortrait + CosyVoice2)", video: "liveportrait", tts: "cosyvoice"},
  {id: "E2E-06", label: "E2E-06 (EchoMimic V2 + CosyVoice2)", video: "echomimic_v2", tts: "cosyvoice"},
  {id: "E2E-07", label: "E2E-07 (MuseTalk + OpenVoice V2 + MeloTTS)", video: "musetalk", tts: "openvoice"},
  {id: "E2E-19", label: "E2E-19 (FlashHead Lite + CosyVoice3)", video: "flashhead_lite", tts: "cosyvoice3"},
  {id: "E2E-19B", label: "E2E-19B (SoulX-FlashHead Lite + CosyVoice 3 · 吸气打断版)", video: "flashhead_lite_inhale", tts: "cosyvoice3"},
  {id: "E2E-20", label: "E2E-20 (FlashHead Pro + CosyVoice3)", video: "flashhead_pro", tts: "cosyvoice3"},
  {id: "FlashHead Lite 实时优化", label: "FlashHead Lite 实时优化 + CosyVoice3", video: "flashhead_lite_realtime", tts: "cosyvoice3"},
  {id: "E2E-21", label: "E2E-21 (Ditto + CosyVoice3)", video: "ditto", tts: "cosyvoice3"},
  {id: "自定义组合", label: "自定义组合", custom: true},
  {id: "离线回放", label: "离线回放", offline: true},
];

for (const preset of PRESETS) $("preset").add(new Option(preset.label, preset.id));

let peer, events, session, base, pending, timer, recorder;
let managed = false, starting = false, managedVoice;
let configuredLlm = "", runtimeConfig = null, serverState = null, demoCatalog = {};
const EXPECTED_CONTROLLER_VERSION = 12;
const urls = new Map();
let metrics = {};

const status = message => { $("status").textContent = message; };
const findPreset = id => PRESETS.find(p => p.id === id);
const findPresetByModules = (video, tts) => PRESETS.find(p => p.video === video && p.tts === tts);
const isOffline = () => $("preset").value === "离线回放";

function measure(name, value) {
  metrics[name] = value;
  renderMetrics();
}

function renderMetrics() {
  $("metrics").replaceChildren(...Object.entries(metrics).flatMap(([key, val]) => {
    const label = document.createElement("dt"), data = document.createElement("dd");
    label.textContent = key; data.textContent = val;
    return [label, data];
  }));
}

function fileURL(input, target, autoplay = false) {
  const file = $(input).files[0];
  if (!file) return;
  if (urls.has(target)) URL.revokeObjectURL(urls.get(target));
  const url = URL.createObjectURL(file);
  urls.set(target, url);
  $(target).src = url;
  $(target).hidden = false;
  if (autoplay) $(target).play().catch(() => {});
}

async function request(origin, route, payload) {
  const body = payload instanceof FormData ? payload : JSON.stringify(payload);
  const headers = payload instanceof FormData ? {} : {"Content-Type": "application/json"};
  const res = await fetch(origin + route, {method: payload === undefined ? "GET" : "POST",
    body, headers, signal: AbortSignal.timeout(30000)});
  const result = await res.json();
  if (!res.ok || (result.code !== undefined && result.code !== 0)) {
    throw new Error(result.msg || "HTTP " + res.status);
  }
  return result;
}
const post = (route, payload) => request(base, route, payload);

function updateRuntimeBadge() {
  const badge = $("runtimeBadge");
  if (!managed) {
    badge.className = "badge " + (peer ? "" : "idle");
    badge.textContent = peer ? "直连模式：已连接" : "直连模式：未连接";
    $("reconnect").hidden = true;
    $("stopChain").hidden = true;
    return;
  }
  if (serverState && serverState.controller_version !== EXPECTED_CONTROLLER_VERSION) {
    badge.className = "badge error";
    badge.textContent = "旧版控制器仍在运行，请重新双击 start_experiment.cmd 重启";
    $("reconnect").hidden = true;
    $("stopChain").hidden = false;
    $("stopChain").disabled = false;
    return;
  }
  const phase = serverState?.phase || "idle";
  $("stopChain").hidden = false;
  $("stopChain").disabled = phase === "idle" || phase === "error";
  $("reconnect").hidden = !(phase === "ready" && serverState?.origin && !peer && !isOffline());
  updateStartupLog(serverState);
  if (phase === "ready") {
    const vName = VIDEO_META[serverState.video_model]?.label || serverState.video_model || serverState.preset || "";
    const tName = TTS_META[serverState.tts]?.label || serverState.tts || "";
    badge.className = "badge";
    badge.textContent = `后台运行中：${[vName, tName].filter(Boolean).join(" + ")}`;
  } else if (phase === "starting") {
    badge.className = "badge starting";
    badge.textContent = `后台启动中：${serverState.stage || "准备服务"}`;
  } else if (phase === "error") {
    badge.className = "badge error";
    badge.textContent = "上次启动失败（未占显存）";
  } else {
    badge.className = "badge idle";
    badge.textContent = "后台未启动（未占显存）";
  }
}

function updateStartupLog(state) {
  const wrap = $("logWrap");
  if (!managed || !state) {
    wrap.hidden = true;
    return;
  }
  const hasLog = Boolean(state.log_tail || state.log_file);
  const show = state.phase === "starting" || state.phase === "error" || (state.phase === "ready" && hasLog);
  wrap.hidden = !show;
  if (!show) return;
  const tail = state.log_tail || "等待日志输出...";
  const lastLine = tail.split("\n").filter(Boolean).slice(-1)[0] || "";
  const preview = lastLine.length > 60 ? lastLine.slice(0, 60) + "…" : lastLine;
  $("logMeta").textContent = [state.log_file, preview].filter(Boolean).join(" · ");
  const box = $("startupLog");
  if (box.textContent !== tail) {
    box.textContent = tail;
    box.scrollTop = box.scrollHeight;
  }
  if (state.phase === "error") wrap.open = true;
}

function syncMaterialSourceOptions() {
  const select = $("materialSource");
  const current = select.value;
  const video = $("videoModel").value;
  const options = [];
  if (video === "musetalk_realtime") {
    options.push(["sun", "内置官方 sun（免上传素材）"]);
  }
  options.push(
    ["custom", "上传自定义素材（照片 / 音频 / 文字）"],
    ["P1", "内置男性示例 (P1)"],
    ["P2", "内置女性示例 (P2)"],
  );
  select.replaceChildren(...options.map(([value, text]) => new Option(text, value)));
  if (options.some(([value]) => value === current)) {
    select.value = current;
  } else {
    select.value = video === "musetalk_realtime" ? "sun" : video === "flashhead_lite_inhale" ? "P1" : "custom";
  }
}

function syncPresetFromModules() {
  if (isOffline()) return;
  const match = findPresetByModules($("videoModel").value, $("ttsModel").value);
  $("preset").value = match ? match.id : "自定义组合";
}

function refreshUI() {
  const offline = isOffline();
  const video = $("videoModel").value;
  const realtime = video === "musetalk_realtime";
  if (realtime) $("ttsModel").value = "cosyvoice";
  const inhale = video === "flashhead_lite_inhale";
  const liteLive = video === "flashhead_lite_realtime";
  $("liteStart").hidden = !liteLive;
  $("liteStart").disabled = starting;
  if (liteLive || inhale) $("ttsModel").value = "cosyvoice3";
  $("ttsModel").disabled = realtime || liteLive || inhale || starting;
  $("videoModel").disabled = starting;
  const tts = $("ttsModel").value;

  if (!offline) syncMaterialSourceOptions();
  const source = $("materialSource").value;

  const vMeta = VIDEO_META[video] || {};
  const tMeta = TTS_META[tts] || {};
  $("videoModeTag").textContent = vMeta.mode || "";
  const vDesc = realtime && source !== "sun"
    ? "自定义或示例人像先由 LivePortrait 生成动作底图，再经 MuseTalk 实时驱动"
    : (vMeta.desc || "");
  $("videoDesc").textContent = vDesc;
  $("videoDesc").title = vDesc;
  $("videoModel").title = vMeta.label || video;
  $("ttsTag").textContent = realtime ? "音色缓存优化" : (tMeta.tag || "");
  const tDesc = realtime
    ? "实时优化链路固定使用 CosyVoice2（FP16 音色缓存 + CUDA Graph）"
    : (tMeta.desc || "");
  $("ttsDesc").textContent = liteLive ? "CosyVoice3 · 音色缓存 · CUDA Graph · 首音设置在生成时生效" : tDesc;
  $("ttsDesc").title = $("ttsDesc").textContent;
  $("ttsModel").title = tMeta.label || tts;

  const llmName = runtimeConfig?.llm || configuredLlm || "由服务端配置";
  $("llmDisplay").textContent = llmName;
  $("llmDisplay").title = llmName;
  const llmDesc = runtimeConfig?.llm
    ? "当前连接的服务端实际对话模型"
    : (configuredLlm ? "读取自本机 eval/.env（E2E_MODEL）" : "连接服务后自动读取");
  $("llmDesc").textContent = llmDesc;
  $("llmDesc").title = llmDesc;

  $("modulePanel").hidden = offline;
  $("materialSection").hidden = offline;
  $("scenePanel").hidden = !managed || offline || source === "sun";
  syncScene();
  $("interactive").hidden = offline;
  $("capture").hidden = offline;
  $("offline").hidden = !offline;

  $("endpointLabel").hidden = managed || offline;
  $("connect").hidden = managed || offline;
  $("disconnect").hidden = offline;
  $("managedMaterials").hidden = !managed || offline;
  $("launchBar").hidden = !managed || offline;
  $("directTools").hidden = managed || offline;
  $("directPrepareWrap").hidden = managed;
  $("directReferenceWrap").hidden = managed;
  $("materialHelp").hidden = managed;

  if (!offline) {
    const showUploads = !managed || source === "custom";
    const showDemoPreview = managed && (source === "P1" || source === "P2");
    $("customUploads").hidden = !showUploads;
    $("photoField").hidden = !showUploads;
    $("audioField").hidden = !showUploads || (managed && !tMeta.needsAudio);
    $("transcriptField").hidden = !showUploads || (managed && !tMeta.needsTranscript);
    $("demoPreview").hidden = !showDemoPreview;
    if (showDemoPreview) {
      const info = demoCatalog[source];
      if (info?.available) {
        if ($("demoPortrait").dataset.src !== info.portrait_url) {
          $("demoPortrait").dataset.src = info.portrait_url;
          $("demoPortrait").src = info.portrait_url;
        }
        if ($("demoAudio").dataset.src !== info.audio_url) {
          $("demoAudio").dataset.src = info.audio_url;
          $("demoAudio").src = info.audio_url;
        }
        $("demoTranscript").textContent = info.transcript || "（无参考文字）";
        $("demoAudioBox").hidden = !tMeta.needsAudio;
        $("demoTextBox").hidden = !tMeta.needsTranscript;
      } else {
        $("demoPreview").hidden = true;
      }
    }
    $("geometryWrap").hidden = !managed || video !== "fusion";

    if (managed) {
      if (source === "sun") {
        $("sourceHint").textContent = "官方 sun 使用预制视频，可直接生成。要替换背景，请选择「上传自定义素材」或 P1、P2 示例。";
      } else if (source === "P1" || source === "P2") {
        const available = demoCatalog[source]?.available !== false;
        $("sourceHint").textContent = available
          ? `已加载本机内置${source === "P1" ? "男性" : "女性"}示例（下方可预览照片、录音和参考文字），确认后点击「生成数字人」。`
          : "未找到本机内置示例素材，请切换到「上传自定义素材」。";
      } else if (!tMeta.needsAudio) {
        $("sourceHint").textContent = "当前使用 Edge TTS 固定音色，仅需上传人物照片。";
      } else if (!tMeta.needsTranscript) {
        $("sourceHint").textContent = "请上传人物照片与参考录音（≤20秒）；参考文字非必需。";
      } else {
        $("sourceHint").textContent = "请确认人物照片、参考录音（≤20秒）及对应参考文字，确认后点击「生成数字人」。";
      }
      renderLaunchSummary();
    }
  }
  updateRuntimeBadge();
}

function renderLaunchSummary() {
  const video = $("videoModel").value;
  const tts = $("ttsModel").value;
  const source = $("materialSource").value;
  const sourceLabel = {sun: "官方 sun", custom: "自定义素材", P1: "男性示例 (P1)", P2: "女性示例 (P2)"}[source] || source;
  const chips = [
    ["方案", $("preset").value],
    ["视频", VIDEO_META[video]?.label || video],
    ["TTS", TTS_META[tts]?.label || tts],
    ["LLM", configuredLlm || "eval/.env 配置"],
    ["素材", sourceLabel],
  ];
  const nodes = chips.map(([title, value]) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    const label = document.createElement("b");
    label.textContent = title;
    chip.append(label, document.createTextNode(value));
    return chip;
  });
  if (serverState?.phase === "ready" &&
      (serverState.video_model !== video || serverState.tts !== tts)) {
    const warn = document.createElement("span");
    warn.className = "chip warn";
    warn.textContent = "与当前运行模块不同，点击「生成数字人」将切换服务";
    nodes.push(warn);
  }
  $("launchSummary").replaceChildren(...nodes);
}

function disconnect() {
  if (recorder?.state === "recording") recorder.stop();
  $("record").disabled = true;
  peer?.close(); events?.close(); clearInterval(timer);
  peer = events = session = pending = runtimeConfig = null;
  if ("本次连接吸气打断" in metrics) {
    delete metrics["打断动作"];
    delete metrics["本次连接吸气打断"];
    renderMetrics();
  }
  $("video").srcObject = null;
  $("send").disabled = $("interrupt").disabled = $("disconnect").disabled = $("applyReference").disabled = true;
  $("connect").disabled = false;
  refreshUI();
}

function onPresetChange() {
  const preset = findPreset($("preset").value);
  if (!preset) return;
  if (preset.offline) {
    disconnect();
    $("video").removeAttribute("src");
    $("video").load();
    metrics = {}; $("metrics").replaceChildren();
    refreshUI();
    status("请选择本地有声视频或评测记录 run.json");
    return;
  }
  if (!preset.custom) {
    $("videoModel").value = preset.video;
    $("ttsModel").value = preset.tts;
  }
  if (!managed) {
    disconnect();
    $("endpoint").value = localStorage.getItem("live-experiment:" + $("preset").value) || location.origin;
    status("请填写对应服务地址后点击连接");
  } else if (!peer && !starting) {
    status("已填充模块配置，确认素材后点击「生成数字人」启动后台服务");
  }
  refreshUI();
}

function onModuleChange() {
  if ($("videoModel").value === "flashhead_lite_realtime") $("ttsModel").value = "cosyvoice3";
  if ($("videoModel").value === "flashhead_lite_inhale") $("ttsModel").value = "cosyvoice3";
  if ($("videoModel").value === "musetalk_realtime") {
    $("ttsModel").value = "cosyvoice";
  }
  syncPresetFromModules();
  if (managed && !peer && !starting) {
    status("模块组合已更新，确认素材后点击「生成数字人」启动后台服务");
  }
  refreshUI();
}

async function connect() {
  disconnect();
  $("connect").disabled = true;
  $("disconnect").disabled = false;
  status("正在连接数字人画面...");
  const rtc = peer = new RTCPeerConnection();
  let previousEnergy, previousVideo;
  try {
    base = new URL($("endpoint").value).origin;
    const {data: config} = await request(base, "/experiment/capabilities");
    if (rtc !== peer) return;
    runtimeConfig = config;
    refreshUI();
    const stream = new MediaStream();
    $("video").srcObject = stream;
    rtc.ontrack = ({track}) => {
      stream.addTrack(track);
      $("record").disabled = !window.MediaRecorder || !stream.getAudioTracks().length || !stream.getVideoTracks().length;
      $("video").play().catch(() => {});
    };
    for (const kind of ["video", "audio"]) rtc.addTransceiver(kind, {direction: "recvonly"});
    await rtc.setLocalDescription(await rtc.createOffer());
    const deadline = performance.now() + 10000;
    while (rtc.iceGatheringState !== "complete" && performance.now() < deadline) {
      if (rtc !== peer) return;
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    if (rtc.iceGatheringState !== "complete") throw new Error("ICE 收集超时");
    if (rtc !== peer) return;
    const offer = rtc.localDescription.toJSON();
    if (!managed && $("avatar").value.trim()) offer.avatar = $("avatar").value.trim();
    const answer = await post("/offer", offer);
    if (rtc !== peer) return;
    if (!answer.sessionid) throw new Error("服务未建立会话");
    await rtc.setRemoteDescription(answer);
    if (rtc !== peer) return;
    session = String(answer.sessionid);
    if (managed) {
      $("home").href = base + "/";
      $("home").hidden = false;
    }
    localStorage.setItem("live-experiment:" + $("preset").value, base);
    events = new EventSource(base + "/sse?sessionid=" + encodeURIComponent(session));
    events.onopen = () => {
      status("数字人已就绪，可以开始交互");
      $("send").disabled = $("interrupt").disabled = false;
      $("applyReference").disabled = config.tts !== "cosyvoice";
      updateRuntimeBadge();
    };
    events.onerror = () => { if (rtc === peer) status("事件流中断，正在重连"); };
    events.onmessage = ({data}) => {
      let msg;
      try { msg = JSON.parse(data); } catch { return; }
      if (msg.event === "interrupt_inhale") {
        measure("本次连接吸气打断", msg.count + " 次");
        measure("打断动作", msg.source === "procedural" ? "轻微起伏" : msg.source + " 专用素材");
      }
      if ((msg.event === "chat_reply" || msg.event === "chat_error") &&
          (!pending || msg.request_id !== pending.id)) return;
      if (pending && msg.request_id && msg.request_id !== pending.id) return;
      if (msg.event === "stage_latency" && pending && Number.isFinite(msg.seconds)) {
        const label = {llm_first_text: "LLM 首字（服务端）", tts_first_pcm: "TTS 首包（合成请求）",
          server_first_tts_audio_frame: "服务端首段音频（从提问）",
          video_segment: "首段视频生成（含传输）"}[msg.stage];
        if (label && !pending[msg.stage]) {
          pending[msg.stage] = true;
          measure(label, msg.seconds.toFixed(2) + " 秒");
        }
        if (msg.stage === "server_first_tts_audio_frame") pending.serverAudio = msg.seconds;
        if (msg.stage === "server_first_reply_video_frame_queued") pending.serverVideo = msg.seconds;
        if (Number.isFinite(pending.serverAudio) && Number.isFinite(pending.serverVideo))
          measure("首音频到首视频就绪（服务端）", Math.max(0, pending.serverVideo - pending.serverAudio).toFixed(2) + " 秒");
      }
      if (msg.event === "chat_reply") $("reply").textContent = msg.text;
      if (msg.event === "chat_error") status("LLM 请求失败，请查看 LiveTalking 日志");
      if (msg.status === "cival_reply_video_frame" && pending && !pending.replyFrame) {
        pending.replyFrame = true;
        measure("首个回复视频帧事件", ((performance.now() - pending.time) / 1000).toFixed(2) + " 秒");
      }
      if (msg.status === "start" && pending && !pending.started) {
        pending.started = true;
        measure("首播报事件", ((performance.now() - pending.time) / 1000).toFixed(2) + " 秒");
        status("正在播报");
      }
      if (msg.status === "end") status("当前语音段播完");
    };
    let sampling = false;
    timer = setInterval(async () => {
      if (sampling) return;
      sampling = true;
      try {
        const stats = await rtc.getStats();
        if (rtc !== peer) return;
        for (const r of stats.values()) {
          if (r.type === "inbound-rtp" && r.kind === "video") {
            const elapsed = previousVideo ? (r.timestamp - previousVideo.timestamp) / 1000 : 0;
            const fallback = elapsed > 0 ? (r.framesDecoded - previousVideo.framesDecoded) / elapsed : NaN;
            const fps = Number.isFinite(r.framesPerSecond) ? r.framesPerSecond : fallback;
            if (Number.isFinite(fps) && fps >= 0) measure("接收帧率", fps.toFixed(1) + " FPS");
            previousVideo = r;
          }
          if (r.type === "inbound-rtp" && r.kind === "audio" && Number.isFinite(r.totalAudioEnergy)) {
            if (pending && !pending.audio && previousEnergy !== undefined &&
                r.totalAudioEnergy - previousEnergy > 0.00001) {
              pending.audio = true;
              measure("首非静音采样（约）", ((performance.now() - pending.time) / 1000).toFixed(2) + " 秒");
            }
            previousEnergy = r.totalAudioEnergy;
          }
        }
      } catch { /* The peer may close during sampling. */ }
      finally { sampling = false; }
    }, 1000);
  } catch (error) {
    if (peer === rtc) { disconnect(); status(error.message); }
  }
}

$("connect").onclick = connect;
$("reconnect").onclick = () => {
  if (serverState?.phase === "ready" && serverState.origin) {
    $("endpoint").value = serverState.origin;
    managedVoice = serverState.tts;
    connect();
  }
};
$("disconnect").onclick = () => {
  disconnect();
  status(managed && serverState?.phase === "ready"
    ? "已断开画面（后台服务仍在运行，可点「重新连接画面」或「停止服务」）"
    : "已断开");
};

$("record").onclick = () => {
  if (recorder?.state === "recording") { recorder.stop(); return; }
  try {
    const stream = $("video").srcObject;
    if (!stream) return;
    const options = MediaRecorder.isTypeSupported("video/mp4") ? {mimeType: "video/mp4"} : undefined;
    recorder = new MediaRecorder(stream, options);
    const chunks = [], current = recorder;
    current.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    current.onstop = () => {
      $("record").textContent = "开始录制";
      if (!chunks.length) return;
      const mime = current.mimeType || chunks[0].type;
      const link = $("download");
      if (urls.has("download")) URL.revokeObjectURL(urls.get("download"));
      const url = URL.createObjectURL(new Blob(chunks, {type: mime}));
      urls.set("download", url);
      link.href = url;
      link.download = "livetalking-" + Date.now() + (mime.includes("mp4") ? ".mp4" : ".webm");
      link.hidden = false;
    };
    current.onerror = () => status("浏览器录制失败");
    current.start(1000);
    $("record").textContent = "结束录制";
  } catch (error) { status(error.message); }
};

$("preset").onchange = onPresetChange;
$("videoModel").onchange = onModuleChange;
$("ttsModel").onchange = onModuleChange;
$("materialSource").onchange = refreshUI;

$("inputMode").onchange = () => {
  const audio = $("inputMode").value === "audio";
  $("driveLabel").hidden = !audio; $("message").hidden = audio;
};

async function sendInteraction() {
  const type = $("inputMode").value, text = $("message").value.trim();
  const audio = $("drive").files[0];
  if (type === "audio" ? !audio : !text) { status("请先输入文字或选择音频"); return; }
  const active = peer;
  const id = crypto.randomUUID();
  pending = {id, time: performance.now(), started: false};
  for (const name of ["LLM 首字（服务端）", "TTS 首包（合成请求）", "服务端首段音频（从提问）",
    "首音频到首视频就绪（服务端）", "首段视频生成（含传输）", "首播报事件",
    "首个回复视频帧事件", "首非静音采样（约）"])
    measure(name, "—");
  $("sent").textContent = type === "audio" ? audio.name : text;
  $("reply").textContent = "";
  status("请求已提交");
  try {
    if (type === "audio") {
      const form = new FormData();
      form.append("file", audio); form.append("sessionid", session);
      await post("/humanaudio", form);
    } else {
      await post("/human", {type, text, sessionid: session, request_id: id, interrupt: true});
    }
  } catch (e) { if (active === peer) status(e.message); }
}

$("send").onclick = sendInteraction;
$("message").addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !$("send").disabled) {
    event.preventDefault();
    sendInteraction();
  }
});

$("interrupt").onclick = async () => {
  try { await post("/interrupt_talk", {sessionid: session}); pending = null; status("已请求打断"); }
  catch (e) { status(e.message); }
};
const canvas = $("scenePreview");
let scenePortrait, sceneFile, foreground, backdrop, revision = 0;

function drawScene() {
  if (!foreground || !backdrop || canvas.hidden) return;
  const ctx = canvas.getContext("2d");
  const {width: w, height: h} = canvas;
  const blur = Number($("sceneBlur").value) * Math.max(w, h) / 1024;
  const pad = Math.ceil(blur * 3);
  const cover = Math.max((w + 2 * pad) / backdrop.width, (h + 2 * pad) / backdrop.height);
  const bw = backdrop.width * cover, bh = backdrop.height * cover;
  const crop = Number($("sceneCrop").value) / 100;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.filter = `blur(${blur}px)`;
  ctx.drawImage(backdrop, (w + 2 * pad - bw) * crop - pad, (h + 2 * pad - bh) * crop - pad, bw, bh);
  ctx.filter = "none";
  const scale = Number($("sceneScale").value) / 100;
  const x = Number($("sceneX").value) / 100;
  ctx.drawImage(foreground, w * ((1 - scale) / 2 + x), h * (1 - scale), w * scale, h * scale);
}

async function syncScene() {
  const source = $("materialSource").value;
  const portrait = source === "custom" ? $("portrait").files[0] : source;
  const file = $("scenePanel").hidden ? undefined : $("background").files[0];
  if (scenePortrait === portrait && sceneFile === file) return;
  const current = ++revision;
  if (scenePortrait !== portrait) {
    foreground?.close();
    foreground = null;
  }
  backdrop?.close();
  backdrop = null;
  scenePortrait = portrait;
  sceneFile = file;
  canvas.hidden = $("sceneControls").hidden = $("saveScene").hidden = true;
  $("clearScene").hidden = !file;
  const hint = $("sceneHint");
  hint.textContent = "";
  if (!file) return;
  if (!portrait) { hint.textContent = "请先选择人物照片"; return; }
  hint.textContent = "正在本机处理照片…";
  try {
    if (file.size > 20 * 1024 * 1024) throw new Error("背景照片请控制在 20 MB 以内");
    const bg = await createImageBitmap(file);
    if (current !== revision) { bg.close(); return; }
    backdrop = bg;
    if (!foreground) {
      const form = new FormData();
      form.append(source === "custom" ? "photo" : "demo", portrait);
      const res = await fetch("/controller/cutout", {method: "POST", body: form});
      if (!res.ok) throw new Error(res.status === 413 ? "人物照片不能超过 8 MB" : (await res.json()).error);
      const fg = await createImageBitmap(await res.blob());
      if (current !== revision) { fg.close(); return; }
      foreground = fg;
    }
    canvas.width = foreground.width;
    canvas.height = foreground.height;
    canvas.hidden = $("sceneControls").hidden = $("saveScene").hidden = false;
    drawScene();
    hint.textContent = "生成数字人将使用这张合成照";
  } catch (error) {
    if (current === revision) hint.textContent = error instanceof DOMException ? "无法读取照片，请使用 JPG 或 PNG" : error.message;
  }
}

$("portrait").onchange = () => { fileURL("portrait", "preview"); syncScene(); };
$("background").onchange = syncScene;
$("sceneControls").oninput = drawScene;
$("clearScene").onclick = () => {
  $("background").value = "";
  syncScene();
};
$("saveScene").onclick = () => {
  const link = document.createElement("a");
  link.download = "portrait-scene.png";
  link.href = canvas.toDataURL();
  link.click();
};
$("reference").onchange = () => fileURL("reference", "referencePlayer");
$("applyReference").onclick = async () => {
  const file = $("reference").files[0], transcript = $("transcript").value.trim();
  if (!file || !transcript) { status("请选择参考 WAV 并填写对应文本"); return; }
  const form = new FormData();
  form.append("file", file); form.append("transcript", transcript); form.append("sessionid", session);
  try { await post("/experiment/reference", form); status("参考音色已应用到当前会话"); }
  catch (error) { status(error.message); }
};
$("prepare").onclick = async () => {
  const file = $("portrait").files[0];
  if (!file) { status("请先选择照片"); return; }
  $("prepare").disabled = true;
  try {
    const origin = new URL($("endpoint").value).origin;
    const {data: config} = await request(origin, "/experiment/capabilities");
    if (!["musetalk", "wav2lip"].includes(config.model))
      throw new Error("此服务使用启动时配置的肖像，请选择 MuseTalk 或 Wav2Lip 服务");
    const avatar = "experiment_" + crypto.randomUUID().replaceAll("-", "");
    const form = new FormData();
    form.append("video_file", file); form.append("model", config.model); form.append("avatar_id", avatar);
    const {data} = await request(origin, "/api/avatar/task", form);
    const route = "/api/avatar/task/" + encodeURIComponent(data.task_id);
    status("头像准备中");
    for (let i = 0; i < 150; i++) {
      await new Promise(resolve => setTimeout(resolve, 2000));
      const {data: task} = await request(origin, route);
      if (task.status === "failed") throw new Error(task.error || "头像准备失败");
      if (task.status === "completed") {
        $("avatar").value = avatar;
        status("头像已就绪，连接服务后使用新头像");
        return;
      }
    }
    status("任务仍在运行，可在素材准备页查看进度");
  } catch (error) { status(error.message); }
  finally { $("prepare").disabled = false; }
};
$("movie").onchange = () => fileURL("movie", "video", true);
$("report").onchange = async () => {
  try {
    const report = JSON.parse(await $("report").files[0].text());
    if (report.experiment_metrics && typeof report.experiment_metrics === "object") {
      metrics = {}; $("metrics").replaceChildren();
      for (const [name, value] of Object.entries(report.experiment_metrics))
        if (typeof value === "string") measure(name, value);
      status("已加载实验台导出的指标");
      return;
    }
    const cm = report.client_metrics || report;
    const first = cm.metrics?.[0] || {};
    const values = [
      ["接收帧率", cm.session_received_video_fps, " FPS"],
      ["首音频等待", first.client_first_non_silent_audio_s, " 秒"],
      ["首回复视频帧", first.client_first_reply_video_frame_s, " 秒"],
      ["LLM 首字", first.llm_first_text_s, " 秒"],
      ["TTS 首包", first.tts_first_server_audio_s, " 秒"],
      ["视频生成", first.video_after_audio_s, " 秒"],
      ["GPU 峰值", report.gpu_sampling?.gpu_total_dedicated_peak_mib, " MiB"],
      ["打断恢复首音频", cm.interruptions?.[0]?.interrupt_to_first_audio_s, " 秒"],
    ];
    metrics = {}; $("metrics").replaceChildren();
    for (const [label, value, unit] of values) if (Number.isFinite(value)) measure(label, value.toFixed(2) + unit);
    status(Object.keys(metrics).length ? "已加载历史指标" : "记录中没有可显示的指标");
  } catch (e) { status("无法读取评测记录"); }
};
$("exportMetrics").onclick = () => {
  if (!Object.keys(metrics).length) { status("当前还没有指标"); return; }
  const video = $("videoModel").value, tts = $("ttsModel").value;
  const payload = {
    preset: $("preset").value,
    modules: {video: VIDEO_META[video]?.label || video, tts: TTS_META[tts]?.label || tts, llm: runtimeConfig?.llm || configuredLlm},
    captured_at: new Date().toISOString(),
    experiment_metrics: metrics,
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "livetalking-metrics.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
};
window.addEventListener("pagehide", disconnect);

async function controllerState() {
  const response = await fetch("/controller/state");
  if (!response.ok || !response.headers.get("content-type")?.includes("application/json"))
    throw new Error("实验控制器未运行");
  return response.json();
}

async function controllerCommand(action, body) {
  const reply = await fetch("/controller/" + action, {method: "POST", body});
  const data = await reply.json();
  if (!reply.ok) throw new Error(data.error || "控制器请求失败");
  return data;
}

function setBusy(busy) {
  starting = busy;
  $("startChain").disabled = busy;
  $("preset").disabled = busy;
  $("materialSource").disabled = busy;
  refreshUI();
}

async function waitForReady() {
  setBusy(true);
  try {
    while (starting) {
      const update = await controllerState();
      serverState = update;
      updateRuntimeBadge();
      if (update.phase === "error") throw new Error(update.error);
      if (update.phase === "idle") break;
      if (update.phase === "ready") {
        $("avatar").value = "";
        $("endpoint").value = update.origin;
        managedVoice = update.tts;
        await connect();
        break;
      }
      status("正在启动：" + (update.stage || "准备模块服务"));
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
  } finally {
    setBusy(false);
  }
}

function syncFromController(state) {
  if (state.video_model && VIDEO_META[state.video_model]) {
    $("videoModel").value = state.video_model;
  } else if (state.preset && findPreset(state.preset)?.video) {
    $("videoModel").value = findPreset(state.preset).video;
  }
  if (state.tts && TTS_META[state.tts]) {
    $("ttsModel").value = state.tts;
  } else if (state.preset && findPreset(state.preset)?.tts) {
    $("ttsModel").value = findPreset(state.preset).tts;
  }
  syncPresetFromModules();
  refreshUI();
}

// Initialize default selection (preset 0) before checking controller.
onPresetChange();

controllerState().then(state => {
  managed = true;
  serverState = state;
  configuredLlm = state.configured_llm || "";
  demoCatalog = state.demos || {};
  if (state.controller_version !== EXPECTED_CONTROLLER_VERSION) {
    refreshUI();
    status("检测到旧版后台控制器仍在运行，请重新双击 start_experiment.cmd 以自动更新重启控制器。");
  } else if (state.phase === "ready") {
    syncFromController(state);
    $("endpoint").value = state.origin;
    managedVoice = state.tts;
    connect();
  } else if (state.phase === "starting") {
    syncFromController(state);
    waitForReady().catch(error => status(error.message));
  } else {
    refreshUI();
    status("后台尚未启动（未占用显存）。请确认上方模块与素材后，点击「生成数字人」。");
  }
  setInterval(async () => {
    try {
      const update = await controllerState();
      serverState = update;
      if (update.configured_llm) configuredLlm = update.configured_llm;
      if (update.demos) demoCatalog = update.demos;
      updateRuntimeBadge();
      if (update.phase === "ready" && !$("interactive").hidden) {
        if (Number.isFinite(update.gpu_peak_mib))
          measure("本轮 GPU 显存峰值", update.gpu_peak_mib + " MiB");
        if (Number.isFinite(update.gpu_used_mib))
          measure("GPU 当前显存", update.gpu_used_mib + " MiB");
        if (Number.isFinite(update.gpu_utilization))
          measure("GPU 利用率", update.gpu_utilization + "%");
        const mouth = update.last_mouth_playback;
        if (mouth && mouth.speech_frames > 0 && Number.isFinite(mouth.fresh_frames)) {
          measure("上次会话新口型帧", mouth.fresh_frames + " / " + mouth.speech_frames);
          measure("上次会话错过播放的口型帧", String(mouth.late_frames));
        }
      }
    } catch { /* The controller may have been closed. */ }
  }, 2000);
}).catch(() => {
  status("当前为直连模式（未连接到本地实验控制器）。如需使用「生成数字人」自动启动模块，请双击 start_experiment.cmd 打开 http://127.0.0.1:18014/experiment.html。");
});

$("startChain").onclick = async () => {
  if (serverState && serverState.controller_version !== EXPECTED_CONTROLLER_VERSION) {
    status("旧版后台控制器仍在运行，请先重新双击 start_experiment.cmd 自动更新重启控制器。");
    return;
  }
  const video = $("videoModel").value;
  const tts = $("ttsModel").value;
  const tMeta = TTS_META[tts] || {};
  const source = $("materialSource").value;
  const image = $("portrait").files[0];
  const audio = $("reference").files[0];
  const transcript = $("transcript").value.trim();

  if (source === "custom") {
    if (!image) { status("请先上传人物照片，或在「人物素材来源」中选择内置示例"); return; }
    if (tMeta.needsAudio && !audio) { status(`当前语音模块（${tMeta.label}）需要上传参考录音`); return; }
    if (tMeta.needsTranscript && !transcript) { status(`当前语音模块（${tMeta.label}）需要填写参考录音文字`); return; }
  }

  const form = new FormData();
  form.append("preset", $("preset").value);
  form.append("video_model", video);
  form.append("tts_model", tts);
  if (video === "flashhead_lite_realtime") form.append("lite_start", $("liteStart").value);
  form.append("realtime_source", source === "sun" ? "sun" : "custom");
  form.append("demo", (source === "P1" || source === "P2") ? source : "");
  if (sceneFile && canvas.hidden) { status($("sceneHint").textContent); return; }
  if (source === "custom") {
    if (!sceneFile && image) form.append("photo", image);
    if (audio && tMeta.needsAudio) form.append("reference", audio);
    if (transcript && tMeta.needsTranscript) form.append("transcript", transcript);
  }
  if (video === "fusion") {
    form.append("geometry", $("geometry").value.trim());
  }

  disconnect();
  try {
    setBusy(true);
    if (sceneFile) {
      const png = await new Promise(resolve => canvas.toBlob(resolve));
      if (!png) throw new Error("合成照导出失败，请重新选择背景");
      form.append("photo", png, "portrait-scene.png");
    }
    status("正在提交配置并启动对应模块服务...");
    serverState = await controllerCommand("start", form);
    updateRuntimeBadge();
    await waitForReady();
  } catch (error) {
    status(error.message);
    setBusy(false);
  }
};

$("stopChain").onclick = async () => {
  try {
    disconnect();
    serverState = await controllerCommand("stop");
    $("home").hidden = true;
    refreshUI();
    status("后台模块服务已停止，显存已释放");
  } catch (error) { status(error.message); }
};
