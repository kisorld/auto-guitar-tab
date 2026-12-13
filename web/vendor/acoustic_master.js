/**
 * Acoustic Guitar Studio Mastering & Wooden Room Ambience Bus for AlphaSynth (WebAudio).
 *
 * Ultra-lightweight (< 0.8 ms init, zero main-thread lag):
 *  1. Wooden Guitar Body Resonance & Anti-Aliasing Silk EQ
 *  2. Warm Wooden Studio Room Early-Reflections Convolver (fast recurrence, zero per-sample Math.exp)
 *  3. Transparent Soft-Knee Studio Mastering Limiter (prevents chord clipping)
 */
(function () {
  if (window.__ACOUSTIC_MASTER_INSTALLED__) return;
  window.__ACOUSTIC_MASTER_INSTALLED__ = true;

  const busMap = new WeakMap();
  const irCache = new Map();
  const origConnect = AudioNode.prototype.connect;
  let currentWetAmount = 0.17;

  function buildWoodenStudioIR(ctx) {
    const sr = ctx.sampleRate || 44100;
    if (irCache.has(sr)) return irCache.get(sr);

    const duration = 0.72;
    const len = Math.floor(sr * duration);
    const ir = ctx.createBuffer(2, len, sr);

    const earlyTaps = [
      [12.8, 0.34, 0.22],
      [17.9, -0.21, 0.33],
      [24.6, 0.26, -0.19],
      [32.4, -0.17, 0.24],
      [41.8, 0.19, 0.14],
      [53.5, -0.13, -0.17],
      [67.2, 0.11, -0.10]
    ];

    let seed = 20261213;
    const preDelaySamples = Math.floor(0.015 * sr);
    const kFast = Math.exp(-5.8 / sr);
    const kSlow = Math.exp(-2.9 / sr);
    const kAlphaDecay = Math.exp(-1.7 / sr);
    const twoPiOverSr = (2.0 * Math.PI) / sr;

    for (let ch = 0; ch < 2; ch++) {
      const data = ir.getChannelData(ch);
      for (let i = 0; i < earlyTaps.length; i++) {
        const tap = earlyTaps[i];
        const idx = Math.floor((tap[0] / 1000.0) * sr);
        if (idx < len) data[idx] += ch === 0 ? tap[1] : tap[2];
      }

      let envFast = 0.24;
      let envSlow = 0.08;
      let cutoff = 3600.0;
      let lpState = 0.0;

      for (let n = preDelaySamples; n < len; n++) {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        const white = (seed / 2147483648.0) - 1.0;
        const c = cutoff > 1100.0 ? cutoff : 1100.0;
        const w = c * twoPiOverSr;
        const alpha = w / (1.0 + w);
        lpState += alpha * (white - lpState);
        data[n] += lpState * (envFast + envSlow);

        envFast *= kFast;
        envSlow *= kSlow;
        cutoff *= kAlphaDecay;
      }

      let sumSq = 0.0;
      for (let n = 0; n < len; n++) sumSq += data[n] * data[n];
      const scale = 0.075 / (Math.sqrt(sumSq / len) + 1e-9);
      for (let n = 0; n < len; n++) data[n] *= scale;
    }

    irCache.set(sr, ir);
    return ir;
  }

  function getOrCreateMasterBus(ctx) {
    let bus = busMap.get(ctx);
    if (bus) return bus;

    const input = ctx.createGain();
    input.gain.value = 1.32;

    const airEq = ctx.createBiquadFilter();
    airEq.type = 'peaking';
    airEq.frequency.value = 115;
    airEq.Q.value = 1.05;
    airEq.gain.value = 1.3;

    const bodyEq = ctx.createBiquadFilter();
    bodyEq.type = 'peaking';
    bodyEq.frequency.value = 215;
    bodyEq.Q.value = 0.9;
    bodyEq.gain.value = 1.2;

    const silkEq = ctx.createBiquadFilter();
    silkEq.type = 'peaking';
    silkEq.frequency.value = 5400;
    silkEq.Q.value = 1.0;
    silkEq.gain.value = -1.4;

    const dryGain = ctx.createGain();
    dryGain.gain.value = 1.0 - currentWetAmount * 0.25;

    const wetGain = ctx.createGain();
    wetGain.gain.value = currentWetAmount;

    const convolver = ctx.createConvolver();
    convolver.buffer = buildWoodenStudioIR(ctx);

    const wetHp = ctx.createBiquadFilter();
    wetHp.type = 'highpass';
    wetHp.frequency.value = 135;
    wetHp.Q.value = 0.707;

    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -2.5;
    limiter.knee.value = 8.0;
    limiter.ratio.value = 6.0;
    limiter.attack.value = 0.003;
    limiter.release.value = 0.12;

    origConnect.call(input, airEq);
    origConnect.call(airEq, bodyEq);
    origConnect.call(bodyEq, silkEq);

    origConnect.call(silkEq, dryGain);
    origConnect.call(dryGain, limiter);

    origConnect.call(silkEq, wetHp);
    origConnect.call(wetHp, convolver);
    origConnect.call(convolver, wetGain);
    origConnect.call(wetGain, limiter);

    origConnect.call(limiter, ctx.destination);

    bus = { input, dryGain, wetGain, limiter };
    busMap.set(ctx, bus);
    return bus;
  }

  AudioNode.prototype.connect = function (destination, outputIndex, inputIndex) {
    const isSynthStreamNode =
      (typeof AudioWorkletNode !== 'undefined' && this instanceof AudioWorkletNode) ||
      (typeof ScriptProcessorNode !== 'undefined' && this instanceof ScriptProcessorNode);

    if (isSynthStreamNode && this.context && destination === this.context.destination) {
      const bus = getOrCreateMasterBus(this.context);
      return origConnect.call(this, bus.input, outputIndex || 0, 0);
    }
    if (arguments.length === 1) return origConnect.call(this, destination);
    if (arguments.length === 2) return origConnect.call(this, destination, outputIndex);
    return origConnect.call(this, destination, outputIndex, inputIndex);
  };

  window.setAcousticRoomAmbience = function (wetRatio) {
    currentWetAmount = Math.max(0.0, Math.min(0.45, Number(wetRatio) || 0));
  };
})();
