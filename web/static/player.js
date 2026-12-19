"use strict";

(() => {
  const el = id => document.getElementById(id);
  const play = el("play");
  const track = el("track");
  const guide = el("guide");
  const sound = el("sound");
  const seek = el("seek");
  const loop = el("loop");
  const loopStart = el("loop-start");
  const loopEnd = el("loop-end");
  const message = el("play-error");
  const embedded = el("embedded-sounds");
  const offline = Boolean(embedded);
  const measures = Array.from(document.querySelectorAll(".measure"));
  const bytesCache = new Map();
  const menu = document.querySelector(".download-menu");
  const label = text => { play.querySelector("span").textContent = text; };
  const format = ms => Math.floor(ms / 60000) + ":" + String(Math.floor(ms / 1000) % 60).padStart(2, "0");
  let api;
  let visibleTracks = [];
  let guideTrack = null;
  let guideOn = false;
  let generation = 0;
  let current = -1;
  let scriptUrl;
  let timeout;

  if (menu) {
    document.addEventListener("click", event => {
      if (!menu.contains(event.target) || event.target.closest(".menu a")) menu.open = false;
    });
    document.addEventListener("keydown", event => {
      if (event.key === "Escape" && menu.open) {
        menu.open = false;
        menu.querySelector("summary").focus();
      }
    });
  }
  el("print").onclick = () => {
    if (api?.playerState === 1) api.pause();
    window.print();
  };
  el("reload-player").onclick = () => window.location.reload();

  function rendering() {
    el("notation").setAttribute("aria-busy", "true");
    el("print").disabled = true;
  }

  function rendered() {
    // alphaTab lays out separate fixed-pixel SVG systems. A viewBox lets the print
    // stylesheet fit each whole system on paper without clipping the final bars.
    for (const svg of el("notation").querySelectorAll("svg.at-surface-svg")) {
      if (svg.hasAttribute("viewBox")) continue;
      const w = parseFloat(svg.getAttribute("width"));
      const h = parseFloat(svg.getAttribute("height"));
      if (w > 0 && h > 0) svg.setAttribute("viewBox", "0 0 " + w + " " + h);
    }
    el("notation").setAttribute("aria-busy", "false");
    el("print").disabled = false;
  }

  function failed(error) {
    clearTimeout(timeout);
    message.querySelector("span").textContent = "未能加载谱面或音源。请检查文件和浏览器的音频支持。";
    message.hidden = false;
    play.disabled = true;
    label("不可用");
    console.warn("无法播放吉他谱", error);
  }

  function isSoloTrack(item) {
    return Boolean(item && /指弹独奏|原版吉他/.test(item.name));
  }

  function updateGuideButton() {
    if (!guide) return;
    guide.hidden = !guideTrack;
    guide.setAttribute("aria-pressed", String(Boolean(guideTrack && guideOn)));
  }

  function selectTrack() {
    if (!api.score || !visibleTracks.length) return;
    const index = Math.min(visibleTracks.length - 1, Math.max(0, Number(track.value) || 0));
    const active = visibleTracks[index];
    const withGuide = Boolean(guideTrack && guideOn);
    api.score.tracks.forEach(item => {
      const playItem = item === active || (withGuide && item === guideTrack);
      api.changeTrackSolo([item], false);
      api.changeTrackMute([item], !playItem);
    });
    if (guideTrack) api.changeTrackVolume([guideTrack], 0.55);
  }

  async function getSound(kind) {
    if (!bytesCache.has(kind)) {
      if (offline) {
        const binary = atob(JSON.parse(embedded.textContent)[kind]);
        const data = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) data[i] = binary.charCodeAt(i);
        bytesCache.set(kind, data);
      } else {
        const file = kind === "steel" ? "studio_acoustic_steel_hd.sf2" : "studio_classical_nylon_hd.sf2";
        const response = await fetch("/soundfonts/" + file);
        if (!response.ok) throw new Error("音源下载失败");
        bytesCache.set(kind, new Uint8Array(await response.arrayBuffer()));
      }
    }
    return bytesCache.get(kind);
  }

  async function loadSound() {
    const request = ++generation;
    clearTimeout(timeout);
    timeout = setTimeout(() => failed("音源加载超时"), 30000);
    play.disabled = true;
    message.hidden = true;
    label("加载中");
    try {
      const data = await getSound(sound.value);
      if (request === generation) api.loadSoundFont(data.slice(), false);
    } catch (error) {
      if (request === generation) failed(error);
    }
  }

  function setPlaying(playing) {
    play.classList.toggle("playing", playing);
    play.setAttribute("aria-label", playing ? "暂停" : "播放");
    if (!play.disabled) label(playing ? "暂停" : "播放");
  }

  function ready() {
    clearTimeout(timeout);
    selectTrack();
    message.hidden = true;
    for (const button of [play, el("stop"), el("loop"), seek, ...measures]) button.disabled = false;
    setPlaying(api.playerState === 1);
  }

  function highlight(index) {
    if (index === current) return;
    measures[current]?.removeAttribute("aria-current");
    current = index;
    const target = measures[current];
    if (!target) return;
    target.setAttribute("aria-current", "true");
    const container = target.parentElement;
    const top = target.offsetTop - container.scrollTop;
    if (top < 0 || top + target.offsetHeight > container.clientHeight) container.scrollTop = target.offsetTop;
  }

  function barAtTick(tick) {
    const bars = api.score.masterBars;
    let low = 0, high = bars.length;
    while (low + 1 < high) {
      const middle = (low + high) >> 1;
      if (bars[middle].start <= tick) low = middle;
      else high = middle;
    }
    return low;
  }

  function showRange() {
    if (!api.score?.masterBars.length) return;
    const range = api.playbackRange;
    const first = range ? barAtTick(range.startTick) : 0;
    const last = range ? barAtTick(range.endTick) : api.score.masterBars.length - 1;
    loopStart.value = String(first);
    loopEnd.value = String(last);
    measures.forEach((button, i) => {
      button.classList.toggle("in-range", Boolean(api.isLooping && range && i >= first && i <= last));
    });
  }

  function changeRange(event) {
    if (Number(loopStart.value) > Number(loopEnd.value)) {
      if (event.target === loopStart) loopEnd.value = loopStart.value;
      else loopStart.value = loopEnd.value;
    }
    const bars = api.score.masterBars;
    const start = bars[Number(loopStart.value)];
    const end = bars[Number(loopEnd.value)];
    // alphaTab's end tick is inclusive. Stay one tick inside the final bar.
    api.playbackRange = { startTick: start.start, endTick: end.start + end.calculateDuration() - 1 };
    api.tickPosition = start.start;
    showRange();
  }

  function clearRange() {
    api.playbackRange = null;
    showRange();
  }

  function position(event) {
    if (event.endTime > 0) {
      seek.max = String(Math.round(event.endTime));
      el("total").textContent = format(event.endTime);
    }
    if (!seek.matches(":active")) seek.value = String(Math.round(event.currentTime));
    el("elapsed").textContent = format(event.currentTime);
    const bars = api.score?.masterBars;
    if (!bars?.length) return;
    // The exported arrangement is linear. MasterBar.start uses MIDI ticks.
    highlight(barAtTick(event.currentTick));
  }

  async function init() {
    const { AlphaTabApi, StaveProfile, PlayerOutputMode, ScrollMode } = window.alphaTab;
    if (offline) {
      const engine = new Blob([el("alphaTabSource").textContent], { type: "text/javascript" });
      scriptUrl = URL.createObjectURL(engine);
      // file: documents have an opaque origin. Load the embedded engine directly
      // instead of importing its blob URL from a second, unrelated blob worker.
      window.alphaTab.Environment.createWebWorker = () => new Worker(scriptUrl);
      window.alphaTab.Environment.createAudioWorklet = context => new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(context.audioWorklet.addModule(reader.result));
        reader.onerror = reject;
        reader.readAsDataURL(engine);
      });
      await document.fonts.load("34px alphaTab");
      window.alphaTab.Environment.bravuraFontChecker.checkForFontAvailability();
    } else {
      scriptUrl = new URL("/vendor/alphatab/alphaTab.min.js", location.href).href;
    }
    const compact = window.matchMedia("(max-width: 730px)");
    api = new AlphaTabApi(el("notation"), {
      core: {
        scriptFile: scriptUrl, fontDirectory: offline ? null : new URL("/vendor/alphatab/font/", location.href).href,
        useWorkers: !offline, enableLazyLoading: false,
      },
      display: { staveProfile: StaveProfile.Tab, scale: compact.matches ? 0.85 : 1, padding: [12, 24, 12, 24] },
      notation: {
        rhythmMode: "ShowWithBars", rhythmHeight: 22,
        elements: { scoreTitle: false, scoreSubTitle: false, guitarTuning: false, trackNames: false,
          effectLetRing: false, effectDynamics: false },
      },
      player: {
        enablePlayer: true, enableCursor: true, enableUserInteraction: true, scrollMode: ScrollMode.OffScreen,
        scrollOffsetY: -120,
        outputMode: window.isSecureContext && window.AudioWorkletNode
          ? PlayerOutputMode.WebAudioAudioWorklets : PlayerOutputMode.WebAudioScriptProcessor,
      },
    });
    api.error.on(failed);
    api.renderStarted.on(rendering);
    api.postRenderFinished.on(rendered);
    api.scoreLoaded.on(score => {
      visibleTracks = score.tracks.filter(item => item.name !== "__guide__");
      if (!visibleTracks.length) visibleTracks = score.tracks.slice();
      guideTrack = score.tracks.find(item => item.name === "__guide__") || null;
      track.replaceChildren(...visibleTracks.map((item, i) => {
        const text = item.name.split(/[（(\[]/)[0].trim() || ("音轨 " + (i + 1));
        return new Option(text, String(i));
      }));
      track.disabled = visibleTracks.length < 2;
      guideOn = Boolean(guideTrack && !isSoloTrack(visibleTracks[0]));
      updateGuideButton();
      for (const select of [loopStart, loopEnd]) {
        select.replaceChildren(...score.masterBars.map((_, i) => new Option(String(i + 1), String(i))));
      }
      showRange();
      el("total").textContent = format(score.masterBars.reduce((ms, bar) =>
        ms + bar.timeSignatureNumerator * (4 / bar.timeSignatureDenominator) * 60000 / score.tempo, 0));
      selectTrack();
    });
    api.playerReady.on(ready);
    api.midiLoaded.on(selectTrack);
    // alphaTab fires playerFinished on every loop. Only a state change pauses the controls.
    api.playerStateChanged.on(event => setPlaying(event.state === 1));
    api.playerPositionChanged.on(position);

    play.onclick = () => api.playPause();
    el("stop").onclick = () => { api.stop(); clearRange(); api.tickPosition = 0; };
    loop.onclick = () => {
      api.isLooping = !api.isLooping;
      loop.setAttribute("aria-pressed", String(api.isLooping));
      el("loop-range").hidden = !api.isLooping;
      if (!api.isLooping) clearRange();
      else showRange();
    };
    loopStart.onchange = loopEnd.onchange = changeRange;
    el("loop-all").onclick = clearRange;
    api.player?.playbackRangeChanged?.on(showRange);
    seek.oninput = () => {
      if (api.playbackRange) clearRange();
      api.timePosition = Number(seek.value);
    };
    el("speed").onchange = event => { api.playbackSpeed = Number(event.target.value); };
    sound.onchange = () => {
      if (api.playerState === 1) api.pause();
      loadSound();
    };
    track.onchange = () => {
      rendering();
      const active = visibleTracks[Number(track.value) || 0];
      if (active) {
        api.renderTracks([active]);
        guideOn = Boolean(guideTrack && !isSoloTrack(active));
        updateGuideButton();
      }
      selectTrack();
    };
    if (guide) {
      guide.onclick = () => {
        if (!guideTrack) return;
        guideOn = !guideOn;
        updateGuideButton();
        selectTrack();
      };
    }
    function render() {
      rendering();
      api.settings.display.scale = compact.matches ? 0.85 : 1;
      api.settings.display.staveProfile = el("stave").value === "tab" ? StaveProfile.Tab : StaveProfile.ScoreTab;
      api.updateSettings();
      api.render();
    }
    el("stave").onchange = render;
    compact.addEventListener("change", render);
    measures.forEach((button, i) => {
      button.onclick = () => {
        const bar = api.score?.masterBars[i];
        if (!bar) return;
        clearRange();
        api.tickPosition = bar.start;
        highlight(i);
      };
    });
    window.addEventListener("pagehide", event => {
      if (api.playerState === 1) api.pause();
      if (!event.persisted) {
        clearTimeout(timeout);
        api.destroy();
        if (offline) URL.revokeObjectURL(scriptUrl);
      }
    });
    api.tex(JSON.parse(el("score-data").textContent));
    loadSound();
  }

  init().catch(failed);
})();
