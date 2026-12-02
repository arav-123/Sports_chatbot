const STORAGE_KEY = "sports_voice_assistant_cfg_v1";

const DEFAULT_STATE = {
  apiKey: "",
  model: "gemini-3.8-flash",
  engine: "gemini",
  selectedSport: null,
  voiceReplies: true,
  handsFree: false,
  ttsVoiceURI: "",
  ttsRate: 1.0,
  sttLang: "en-US",
  theme: "light",
  hasServerKey: false,
  history: [],
  ratings: {}, // msgId -> "up" | "down"
  lastBenchmark: null,
  customCases: []
};

function loadSavedState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_STATE };
    const parsed = JSON.parse(raw);
    return { ...DEFAULT_STATE, ...parsed, history: [], ratings: {} };
  } catch {
    return { ...DEFAULT_STATE };
  }
}

const state = loadSavedState();

function persistConfig() {
  const toSave = {
    apiKey: state.apiKey,
    model: state.model,
    engine: state.engine,
    voiceReplies: state.voiceReplies,
    ttsVoiceURI: state.ttsVoiceURI,
    ttsRate: state.ttsRate,
    sttLang: state.sttLang,
    theme: state.theme,
    customCases: state.customCases
  };
  localStorage.setItem(STORAGE_KEY, JSON.stringify(toSave));
}

// DOM Elements
const chatEl = document.getElementById("chat");
const qEl = document.getElementById("q");
const sendEl = document.getElementById("send");
const micEl = document.getElementById("mic");
const tabsEl = document.getElementById("tabs");
const engineSelect = document.getElementById("engine-select");
const modelBadge = document.getElementById("model-badge");
const apiBanner = document.getElementById("api-banner");
const voiceDot = document.getElementById("voice-dot");
const voiceStatusText = document.getElementById("voice-status-text");
const handsFreeBtn = document.getElementById("handsfree-btn");
const spkBtn = document.getElementById("spk-btn");
const stopSpkBtn = document.getElementById("stop-spk-btn");
const clrBtn = document.getElementById("clr-btn");
const headerAccuracyVal = document.getElementById("header-accuracy-val");

// Settings Modal Elements
const settingsModal = document.getElementById("settings-modal");
const apiKeyInput = document.getElementById("api-key-input");
const modelSelect = document.getElementById("model-select");
const modelStatus = document.getElementById("model-status");
const ttsVoiceSelect = document.getElementById("tts-voice-select");
const ttsRateInput = document.getElementById("tts-rate-input");
const ttsRateVal = document.getElementById("tts-rate-val");
const sttLangSelect = document.getElementById("stt-lang-select");
const themeSelect = document.getElementById("theme-select");

// Accuracy Modal Elements
const accuracyModal = document.getElementById("accuracy-modal");
const evalModeSelect = document.getElementById("eval-mode-select");
const evalLimitSelect = document.getElementById("eval-limit-select");
const evalProgress = document.getElementById("eval-progress");
const kpiAccuracy = document.getElementById("kpi-accuracy");
const kpiPassrate = document.getElementById("kpi-passrate");
const kpiConfidence = document.getElementById("kpi-confidence");
const kpiLatency = document.getElementById("kpi-latency");
const kpiSession = document.getElementById("kpi-session");
const kpiSessionSub = document.getElementById("kpi-session-sub");
const sportBreakdown = document.getElementById("sport-breakdown");
const evalResultsWrap = document.getElementById("eval-results-wrap");
const evalResultsBody = document.getElementById("eval-results-body");
const customCasesList = document.getElementById("custom-cases-list");

const SPORT_SUGGESTIONS = {
  cricket: ["How does DRS work in cricket?", "Compare Virat Kohli and Sachin Tendulkar", "Explain cricket powerplay rules", "Famous World Cup moments"],
  football: ["Explain the offside rule clearly", "Compare Messi and Cristiano Ronaldo", "How does Champions League format work?", "Best World Cup finals in history"],
  basketball: ["Explain NBA salary cap and draft", "Compare Michael Jordan and LeBron James", "How does the 24-second shot clock work?", "Famous NBA playoff records"],
  tennis: ["Explain tennis scoring and tiebreaks", "Who won the most Grand Slam titles?", "Difference between clay, grass, and hard courts"],
  motorsport: ["Explain Formula 1 pit stop and tire strategy", "How does F1 DRS and qualifying work?", "Most decorated Formula 1 drivers"]
};

const esc = (s) =>
  String(s || "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function formatMarkdownSafe(raw) {
  const lines = esc(raw).split(/\r?\n/);
  const out = [];
  let inList = false;

  const inline = (line) =>
    line
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");

  for (const line of lines) {
    const bullet = line.match(/^\s*[-*•]\s+(.+)$/);
    const numbered = line.match(/^\s*\d+\.\s+(.+)$/);
    const heading = line.match(/^\s*#{1,3}\s+(.+)$/);
    if (bullet || numbered) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${inline((bullet || numbered)[1])}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      if (heading) {
        out.push(`<p><strong>${inline(heading[1])}</strong></p>`);
      } else if (line.trim()) {
        out.push(`<p>${inline(line)}</p>`);
      }
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function applyTheme() {
  if (state.theme === "light" || state.theme === "dark") {
    document.documentElement.setAttribute("data-theme", state.theme);
  } else {
    document.documentElement.removeAttribute("data-theme");
  }
}

function updateEngineUI() {
  engineSelect.value = state.engine;
  modelBadge.textContent = state.engine === "gemini" ? state.model : "local-nlp-kb";
  const hasKey = Boolean(state.apiKey || state.hasServerKey);
  if (state.engine === "gemini" && !hasKey) {
    apiBanner.classList.remove("hidden");
  } else {
    apiBanner.classList.add("hidden");
  }
}

function updateSessionAccuracyUI() {
  const values = Object.values(state.ratings);
  const up = values.filter((v) => v === "up").length;
  const total = values.length;
  const sessionPct = total ? Math.round((up / total) * 100) : null;

  if (sessionPct !== null) {
    kpiSession.textContent = `${sessionPct}%`;
    kpiSessionSub.textContent = `${up} accurate out of ${total} rated`;
  } else {
    kpiSession.textContent = "—";
    kpiSessionSub.textContent = "0 ratings yet";
  }

  if (state.lastBenchmark) {
    headerAccuracyVal.textContent = `${state.lastBenchmark.accuracyPct}%`;
  } else if (sessionPct !== null) {
    headerAccuracyVal.textContent = `${sessionPct}% (session)`;
  } else {
    headerAccuracyVal.textContent = "Run Test";
  }
}

// ===== Voice Synthesis (Assistant Talks Back) =====
let isSpeaking = false;
let speechQueue = [];

function cleanTextForSpeech(text) {
  return String(text || "")
    .replace(/[*_`#]/g, "")
    .replace(/[\u{1F300}-\u{1FAFF}]/gu, "")
    .replace(/\s+/g, " ")
    .trim();
}

function splitIntoSpeechChunks(text) {
  const sentences = cleanTextForSpeech(text).match(/[^.!?]+[.!?]*/g) || [];
  const chunks = [];
  let buf = "";
  for (const s of sentences) {
    if ((buf + " " + s).trim().length > 180) {
      if (buf.trim()) chunks.push(buf.trim());
      buf = s;
    } else {
      buf = (buf + " " + s).trim();
    }
  }
  if (buf.trim()) chunks.push(buf.trim());
  return chunks.length ? chunks : [cleanTextForSpeech(text)];
}

function setVoiceStatus(mode, label) {
  voiceDot.className = "voice-dot" + (mode ? " " + mode : "");
  voiceStatusText.textContent = label;
}

function stopSpeaking() {
  speechQueue = [];
  isSpeaking = false;
  if (window.speechSynthesis) {
    window.speechSynthesis.cancel();
  }
  stopSpkBtn.classList.add("hidden");
  setVoiceStatus("", state.handsFree ? "Hands-Free ready — listening paused" : "Voice ready — tap 🎤 or enable Hands-Free");
}

function speakText(text, onDone) {
  if (!window.speechSynthesis || !state.voiceReplies) {
    if (onDone) onDone();
    return;
  }
  stopSpeaking();
  const chunks = splitIntoSpeechChunks(text);
  if (!chunks.length || !chunks[0]) {
    if (onDone) onDone();
    return;
  }

  const voices = window.speechSynthesis.getVoices();
  const chosenVoice = voices.find((v) => v.voiceURI === state.ttsVoiceURI) || voices.find((v) => v.lang.startsWith("en")) || null;

  speechQueue = chunks;
  isSpeaking = true;
  stopSpkBtn.classList.remove("hidden");
  setVoiceStatus("speaking", "🔊 Speaking reply…");

  const nextChunk = () => {
    if (!isSpeaking || speechQueue.length === 0) {
      isSpeaking = false;
      stopSpkBtn.classList.add("hidden");
      setVoiceStatus("", state.handsFree ? "Hands-Free: waiting to listen…" : "Voice ready — tap 🎤 or enable Hands-Free");
      if (onDone) onDone();
      return;
    }
    const chunk = speechQueue.shift();
    const utter = new SpeechSynthesisUtterance(chunk);
    if (chosenVoice) utter.voice = chosenVoice;
    utter.rate = Number(state.ttsRate) || 1.0;
    utter.lang = state.sttLang || "en-US";
    utter.onend = nextChunk;
    utter.onerror = () => {
      isSpeaking = false;
      stopSpkBtn.classList.add("hidden");
      if (onDone) onDone();
    };
    window.speechSynthesis.speak(utter);
  };

  nextChunk();
}

function populateTTSVoices() {
  if (!window.speechSynthesis) return;
  const voices = window.speechSynthesis.getVoices();
  ttsVoiceSelect.innerHTML = "";
  const def = document.createElement("option");
  def.value = "";
  def.textContent = "Default System Voice";
  ttsVoiceSelect.appendChild(def);
  for (const v of voices) {
    const opt = document.createElement("option");
    opt.value = v.voiceURI;
    opt.textContent = `${v.name} (${v.lang})`;
    if (v.voiceURI === state.ttsVoiceURI) opt.selected = true;
    ttsVoiceSelect.appendChild(opt);
  }
}

if (window.speechSynthesis) {
  populateTTSVoices();
  window.speechSynthesis.onvoiceschanged = populateTTSVoices;
}

// ===== Voice Recognition (Speech-to-Text) =====
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let isListening = false;

function startListening() {
  if (!SR) {
    appendBotMessage("Voice input isn’t supported in this browser. Please type your question or use Chrome/Edge.");
    state.handsFree = false;
    updateVoiceTogglesUI();
    return;
  }
  if (isListening) return;
  if (isSpeaking) stopSpeaking();

  try {
    recognition = new SR();
    recognition.lang = state.sttLang || "en-US";
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      isListening = true;
      micEl.classList.add("on");
      setVoiceStatus("listening", "🎤 Listening… speak your question");
    };

    recognition.onresult = (e) => {
      let interim = "";
      let finalText = "";
      let confidence = null;
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const res = e.results[i];
        if (res.isFinal) {
          finalText += res[0].transcript;
          if (typeof res[0].confidence === "number" && res[0].confidence > 0) {
            confidence = Math.round(res[0].confidence * 100);
          }
        } else {
          interim += res[0].transcript;
        }
      }
      if (interim) {
        qEl.value = interim;
        setVoiceStatus("listening", `🎤 Hearing: "${interim}"`);
      }
      if (finalText.trim()) {
        qEl.value = finalText.trim();
        ask(finalText.trim(), { sttConfidence: confidence });
      }
    };

    recognition.onerror = (e) => {
      isListening = false;
      micEl.classList.remove("on");
      recognition = null;
      if (e.error !== "aborted" && e.error !== "no-speech") {
        setVoiceStatus("", `Mic error (${e.error}) — check microphone permission`);
      } else if (state.handsFree && !isSpeaking) {
        setTimeout(() => {
          if (state.handsFree && !isListening && !isSpeaking) startListening();
        }, 400);
      }
    };

    recognition.onend = () => {
      isListening = false;
      micEl.classList.remove("on");
      recognition = null;
      if (!isSpeaking) {
        setVoiceStatus("", state.handsFree ? "Hands-Free ready" : "Voice ready — tap 🎤 or enable Hands-Free");
      }
    };

    recognition.start();
  } catch {
    isListening = false;
    micEl.classList.remove("on");
    recognition = null;
    setVoiceStatus("", "Could not start microphone.");
  }
}

function stopListening() {
  if (recognition) {
    try {
      recognition.stop();
    } catch {}
  }
  isListening = false;
  micEl.classList.remove("on");
}

micEl.onclick = () => {
  if (isListening) stopListening();
  else startListening();
};

function updateVoiceTogglesUI() {
  spkBtn.classList.toggle("on", state.voiceReplies);
  spkBtn.setAttribute("aria-pressed", String(state.voiceReplies));
  spkBtn.textContent = state.voiceReplies ? "🔊 Voice Replies: ON" : "🔇 Voice Replies: OFF";

  handsFreeBtn.classList.toggle("on", state.handsFree);
  handsFreeBtn.setAttribute("aria-pressed", String(state.handsFree));
  handsFreeBtn.textContent = state.handsFree ? "🎙️ Hands-Free: ON" : "🎙️ Hands-Free: OFF";
}

spkBtn.onclick = () => {
  state.voiceReplies = !state.voiceReplies;
  if (!state.voiceReplies) stopSpeaking();
  persistConfig();
  updateVoiceTogglesUI();
};

handsFreeBtn.onclick = () => {
  state.handsFree = !state.handsFree;
  if (state.handsFree) {
    state.voiceReplies = true;
    persistConfig();
    updateVoiceTogglesUI();
    startListening();
  } else {
    stopListening();
    updateVoiceTogglesUI();
    setVoiceStatus("", "Voice ready — tap 🎤 or enable Hands-Free");
  }
};

stopSpkBtn.onclick = stopSpeaking;

// ===== Chat UI =====
let msgCounter = 0;

function createBubble(html, isUser = false) {
  const d = document.createElement("div");
  d.className = "msg" + (isUser ? " me" : "");
  d.innerHTML = html;
  chatEl.appendChild(d);
  chatEl.scrollTop = chatEl.scrollHeight;
  return d;
}

function confidenceClass(pct) {
  if (pct >= 80) return "ok";
  if (pct >= 55) return "warn";
  return "bad";
}

function appendBotMessage(text, opts = {}) {
  const id = `msg-${++msgCounter}`;
  const d = createBubble("", false);

  const body = document.createElement("div");
  body.className = "msg-body";
  body.innerHTML = formatMarkdownSafe(text);
  d.appendChild(body);

  if (opts.notice) {
    const n = document.createElement("div");
    n.className = "meta";
    n.textContent = opts.notice;
    d.appendChild(n);
  }

  if (Array.isArray(opts.sources) && opts.sources.length) {
    const src = document.createElement("div");
    src.className = "meta src";
    src.innerHTML =
      "Source: " +
      opts.sources.map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.label)}</a>`).join("<br>");
    d.appendChild(src);
  }

  // Badges: Confidence, STT confidence, Model, Latency
  const badges = document.createElement("div");
  badges.className = "badges-row";
  if (typeof opts.confidence === "number") {
    const b = document.createElement("span");
    b.className = `badge ${confidenceClass(opts.confidence)}`;
    b.textContent = `Confidence: ${opts.confidence}%`;
    badges.appendChild(b);
  }
  if (typeof opts.sttConfidence === "number") {
    const b = document.createElement("span");
    b.className = `badge ${confidenceClass(opts.sttConfidence)}`;
    b.textContent = `Voice STT: ${opts.sttConfidence}%`;
    badges.appendChild(b);
  }
  if (opts.model) {
    const b = document.createElement("span");
    b.className = "badge";
    b.textContent = `${opts.model}${opts.latencyMs ? ` · ${opts.latencyMs}ms` : ""}`;
    badges.appendChild(b);
  }
  if (opts.sport || opts.intent) {
    const b = document.createElement("span");
    b.className = "badge";
    b.textContent = `${opts.sport || "general"} · ${opts.intent || "answer"}`;
    badges.appendChild(b);
  }
  if (badges.children.length) d.appendChild(badges);

  // Actions: Listen + Thumbs Up/Down for live accuracy tracking
  if (opts.trackRating !== false) {
    const actions = document.createElement("div");
    actions.className = "msg-actions";

    const listenBtn = document.createElement("button");
    listenBtn.className = "rate-btn";
    listenBtn.textContent = "🔊 Listen";
    listenBtn.onclick = () => speakText(text);
    actions.appendChild(listenBtn);

    const upBtn = document.createElement("button");
    upBtn.className = "rate-btn";
    upBtn.textContent = "👍 Accurate";
    const downBtn = document.createElement("button");
    downBtn.className = "rate-btn";
    downBtn.textContent = "👎 Inaccurate";

    const setRate = (val) => {
      state.ratings[id] = val;
      upBtn.classList.toggle("active-up", val === "up");
      downBtn.classList.toggle("active-down", val === "down");
      updateSessionAccuracyUI();
    };

    upBtn.onclick = () => setRate("up");
    downBtn.onclick = () => setRate("down");
    actions.appendChild(upBtn);
    actions.appendChild(downBtn);
    d.appendChild(actions);
  }

  if (Array.isArray(opts.suggestions) && opts.suggestions.length) {
    const sug = document.createElement("div");
    sug.className = "sug";
    opts.suggestions.forEach((s) => {
      const btn = document.createElement("button");
      btn.textContent = s;
      btn.onclick = () => ask(s);
      sug.appendChild(btn);
    });
    d.appendChild(sug);
  }

  chatEl.scrollTop = chatEl.scrollHeight;
  return d;
}

async function ask(text, meta = {}) {
  const clean = String(text || "").trim();
  if (!clean) return;

  createBubble(esc(clean), true);
  qEl.value = "";
  const pendingBubble = createBubble('<span class="dots"><span></span><span></span><span></span></span>');
  setVoiceStatus("", "⏳ Thinking…");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: clean,
        mode: state.engine,
        model: state.model,
        apiKey: state.apiKey,
        selectedSport: state.selectedSport,
        history: state.history.slice(-12),
        voiceMode: state.voiceReplies,
        allowLocalFallback: Boolean(meta.allowLocalFallback)
      })
    });
    const data = await res.json();
    pendingBubble.remove();

    if (!res.ok) {
      const errMsg = data.error || "Failed to reach backend.";
      const bubble = appendBotMessage(`⚠️ ${errMsg}`, { trackRating: false });
      if (data.needsApiKey) {
        const sug = document.createElement("div");
        sug.className = "sug";
        const keyBtn = document.createElement("button");
        keyBtn.textContent = "🔑 Add Gemini API Key";
        keyBtn.onclick = () => document.getElementById("open-settings").click();
        const localBtn = document.createElement("button");
        localBtn.textContent = "Use Offline Local KB for this question";
        localBtn.onclick = () => ask(clean, { ...meta, allowLocalFallback: true });
        sug.appendChild(keyBtn);
        sug.appendChild(localBtn);
        bubble.appendChild(sug);
      }
      setVoiceStatus("", data.needsApiKey ? "Add Gemini API key to start" : "Ready");
      return;
    }

    state.history.push({ role: "user", text: clean });
    state.history.push({ role: "model", text: data.text });

    appendBotMessage(data.text, {
      confidence: data.confidence,
      sttConfidence: meta.sttConfidence,
      model: data.model,
      latencyMs: data.latencyMs,
      sport: data.sport,
      intent: data.intent,
      sources: data.sources,
      suggestions: data.suggestions,
      notice: data.notice
    });

    speakText(data.text, () => {
      if (state.handsFree) {
        setTimeout(() => {
          if (state.handsFree && !isListening && !isSpeaking) startListening();
        }, 350);
      }
    });
  } catch (err) {
    pendingBubble.remove();
    const isOffline = /failed to fetch|networkerror|load failed/i.test(String(err?.message || ""));
    const msg = isOffline
      ? `Cannot reach the Python aiohttp server at ${window.location.origin}. Make sure app.py is running ("\\.venv\\Scripts\\python.exe app.py") and refresh this page.`
      : `Network error: ${err.message}`;
    appendBotMessage(`⚠️ ${msg}`, { trackRating: false });
    setVoiceStatus("", "Server unreachable — start app.py");
  }
}

// Sport Tabs
[
  ["all", "All sports"],
  ["cricket", "🏏 Cricket"],
  ["football", "⚽ Football"],
  ["basketball", "🏀 Basketball"],
  ["tennis", "🎾 Tennis"],
  ["motorsport", "🏎️ F1 & More"]
].forEach(([key, label]) => {
  const b = document.createElement("button");
  b.className = "tab";
  b.textContent = label;
  b.setAttribute("aria-pressed", key === "all" ? "true" : "false");
  b.onclick = () => {
    state.selectedSport = key === "all" ? null : key;
    [...tabsEl.children].forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    if (state.selectedSport) {
      appendBotMessage(`Switched focus to ${state.selectedSport}. What would you like to know?`, {
        suggestions: SPORT_SUGGESTIONS[state.selectedSport],
        trackRating: false
      });
    }
  };
  tabsEl.appendChild(b);
});

engineSelect.onchange = () => {
  state.engine = engineSelect.value;
  persistConfig();
  updateEngineUI();
};

sendEl.onclick = () => ask(qEl.value);
qEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter") ask(qEl.value);
});

clrBtn.onclick = () => {
  chatEl.innerHTML = "";
  state.history = [];
  stopSpeaking();
  welcome();
};

// ===== Modals =====
function openModal(id) {
  document.getElementById(id).classList.remove("hidden");
}
function closeModal(id) {
  document.getElementById(id).classList.add("hidden");
}

document.querySelectorAll(".close-btn").forEach((btn) => {
  btn.onclick = () => closeModal(btn.dataset.close);
});

document.getElementById("open-settings").onclick = () => {
  apiKeyInput.value = state.apiKey;
  ttsRateInput.value = String(state.ttsRate);
  ttsRateVal.textContent = `${state.ttsRate}x`;
  sttLangSelect.value = state.sttLang;
  themeSelect.value = state.theme;
  openModal("settings-modal");
};

document.getElementById("banner-add-key").onclick = () => {
  document.getElementById("open-settings").click();
};

document.getElementById("quick-connect-key").onclick = async () => {
  const quickInput = document.getElementById("quick-api-key");
  const key = quickInput.value.trim();
  if (!key) {
    quickInput.focus();
    return;
  }
  state.apiKey = key;
  state.engine = "gemini";
  persistConfig();
  updateEngineUI();
  await loadModels(key);
  appendBotMessage(
    `✅ Gemini API key connected! Using **${state.model}**. Ask me anything about any sport, player, match, rule, or strategy.`,
    { trackRating: false }
  );
};

document.getElementById("open-accuracy").onclick = () => {
  evalModeSelect.value = state.engine;
  renderCustomCases();
  updateSessionAccuracyUI();
  openModal("accuracy-modal");
};

document.getElementById("toggle-key-vis").onclick = () => {
  const isPass = apiKeyInput.type === "password";
  apiKeyInput.type = isPass ? "text" : "password";
  document.getElementById("toggle-key-vis").textContent = isPass ? "Hide" : "Show";
};

ttsRateInput.oninput = () => {
  ttsRateVal.textContent = `${Number(ttsRateInput.value).toFixed(2).replace(/\.00$/, ".0")}x`;
};

async function loadModels(apiKeyToUse) {
  modelStatus.textContent = "Loading available Gemini models…";
  try {
    const res = await fetch("/api/models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ apiKey: apiKeyToUse })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Could not fetch models");
    modelSelect.innerHTML = "";
    for (const m of data.models || []) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.displayName} (${m.id})`;
      if (m.id === state.model) opt.selected = true;
      modelSelect.appendChild(opt);
    }
    if (!modelSelect.value && data.models?.length) {
      modelSelect.value = data.models[0].id;
    }
    if (data.live && state.model === "gemini-2.5-flash" && data.models?.length) {
      state.model = data.models[0].id;
      modelSelect.value = state.model;
      persistConfig();
      updateEngineUI();
    }
    modelStatus.textContent = data.live
      ? `✅ Key verified! Found ${data.models.length} Gemini models.`
      : "Showing default Gemini free-tier models (add your key to verify live models).";
  } catch (err) {
    modelStatus.textContent = `❌ ${err.message}`;
  }
}

document.getElementById("refresh-models-btn").onclick = () => {
  loadModels(apiKeyInput.value.trim() || state.apiKey);
};

document.getElementById("save-settings-btn").onclick = () => {
  state.apiKey = apiKeyInput.value.trim();
  if (modelSelect.value) state.model = modelSelect.value;
  state.ttsVoiceURI = ttsVoiceSelect.value;
  state.ttsRate = Number(ttsRateInput.value) || 1.0;
  state.sttLang = sttLangSelect.value;
  state.theme = themeSelect.value;
  if (state.apiKey) state.engine = "gemini";
  persistConfig();
  applyTheme();
  updateEngineUI();
  closeModal("settings-modal");
};

document.getElementById("save-env-btn").onclick = async () => {
  const key = apiKeyInput.value.trim();
  if (!key) {
    modelStatus.textContent = "❌ Enter an API key first.";
    return;
  }
  try {
    const res = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ apiKey: key, model: modelSelect.value || state.model })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Save failed");
    state.hasServerKey = true;
    state.apiKey = key;
    persistConfig();
    updateEngineUI();
    modelStatus.textContent = "✅ Saved key to local .env file on your computer!";
  } catch (err) {
    modelStatus.textContent = `❌ ${err.message}`;
  }
};

// ===== Accuracy Benchmark & Custom Cases =====
function renderCustomCases() {
  if (!state.customCases.length) {
    customCasesList.textContent = "No custom test cases added yet.";
    return;
  }
  customCasesList.innerHTML = state.customCases
    .map(
      (c, i) =>
        `<div>• <strong>${esc(c.question)}</strong> (expected: ${esc(c.expectedAnswer)}) <button data-del-case="${i}" class="mini-btn ghost">Remove</button></div>`
    )
    .join("");
  customCasesList.querySelectorAll("[data-del-case]").forEach((btn) => {
    btn.onclick = () => {
      state.customCases.splice(Number(btn.dataset.delCase), 1);
      persistConfig();
      renderCustomCases();
    };
  });
}

document.getElementById("add-custom-case").onclick = () => {
  const qText = document.getElementById("custom-q").value.trim();
  const ansText = document.getElementById("custom-ans").value.trim();
  if (!qText || !ansText) return;
  const keywords = ansText
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  state.customCases.push({
    id: `custom-${Date.now()}`,
    sport: state.selectedSport || "general",
    question: qText,
    expectedAnswer: ansText,
    requiredGroups: keywords.map((k) => [k])
  });
  document.getElementById("custom-q").value = "";
  document.getElementById("custom-ans").value = "";
  persistConfig();
  renderCustomCases();
};

function renderEvaluationResults(data) {
  const s = data.summary;
  state.lastBenchmark = s;
  updateSessionAccuracyUI();

  kpiAccuracy.textContent = `${s.accuracyPct}%`;
  kpiPassrate.textContent = `${s.passed} / ${s.total} passed (${s.passRatePct}%) · ${data.model}`;
  kpiConfidence.textContent = `${s.avgConfidencePct}%`;
  kpiLatency.textContent = `Avg Latency: ${s.avgLatencyMs}ms`;

  sportBreakdown.classList.remove("hidden");
  sportBreakdown.innerHTML = Object.entries(s.bySport)
    .map(
      ([sport, info]) => `
      <div class="sport-card">
        <div><strong>${sport.toUpperCase()}</strong>: ${info.accuracyPct}%</div>
        <div class="help">${info.passed}/${info.total} passed</div>
        <div class="bar-track"><div class="bar-fill" style="width:${info.accuracyPct}%"></div></div>
      </div>`
    )
    .join("");

  evalResultsWrap.classList.remove("hidden");
  evalResultsBody.innerHTML = data.results
    .map((r) => {
      const pct = Math.round(r.score * 100);
      const cls = r.passed ? "ok" : pct >= 50 ? "warn" : "bad";
      return `
        <tr>
          <td>${esc(r.sport)}</td>
          <td>${esc(r.question)}</td>
          <td>${esc(r.expectedAnswer)}</td>
          <td>${esc(r.modelAnswer)}</td>
          <td>
            <span class="badge ${cls}">${pct}% (${r.passed ? "PASS" : "MISS"})</span>
            ${r.missing?.length ? `<div class="help">Missing: ${esc(r.missing.join(", "))}</div>` : ""}
          </td>
        </tr>`;
    })
    .join("");
}

document.getElementById("run-eval-btn").onclick = async () => {
  const mode = evalModeSelect.value;
  const limit = Number(evalLimitSelect.value) || 16;
  evalProgress.classList.remove("hidden");
  evalProgress.textContent = `Running ${limit}-question accuracy benchmark on ${mode === "gemini" ? state.model : "Local NLP"}…`;

  try {
    const res = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode,
        limit,
        model: state.model,
        apiKey: state.apiKey,
        customCases: state.customCases
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Evaluation failed");
    renderEvaluationResults(data);
  } catch (err) {
    alert(err.message);
  } finally {
    evalProgress.classList.add("hidden");
  }
};

// ===== Init =====
function welcome() {
  appendBotMessage(
    "👋 Welcome to **SportsGPT Voice Assistant**! Ask me *anything* about any sport worldwide (rules, player comparisons, match history, tactics, records, or training) — every question is answered by **Gemini AI** using your API key. Press **🎤** or enable **Hands-Free** to talk back and forth, and open **📊 Accuracy** to benchmark your model.",
    {
      suggestions: [
        "Compare Lionel Messi and Cristiano Ronaldo",
        "How does DRS work in cricket?",
        "Explain Formula 1 pit stop strategy",
        "Who won the 2024 ICC T20 World Cup?"
      ],
      trackRating: false
    }
  );
}

async function init() {
  applyTheme();
  updateVoiceTogglesUI();
  updateSessionAccuracyUI();
  welcome();

  try {
    const res = await fetch("/api/config");
    if (res.ok) {
      const cfg = await res.json();
      state.hasServerKey = Boolean(cfg.hasServerKey);
      if (!localStorage.getItem(STORAGE_KEY) && cfg.defaultModel) {
        state.model = cfg.defaultModel;
      }
    }
  } catch {}

  updateEngineUI();
  await loadModels(state.apiKey);
}

init();
