// Feed actual exported alphaTex through the vendored alphaTab parser and
// synthesizer. The sink is in memory, so CI needs no sound card or speakers.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const alphaTab = require("../web/vendor/alphatab/alphaTab.min.js");

class Event {
  on(fn) { this.notify = fn; }
}

function render(midiFile, soundFont) {
  let peak = 0, count = 0, energy = 0;
  const sink = {
    sampleRate: 44100, ready: new Event(), sampleRequest: new Event(), samplesPlayed: new Event(),
    open() { this.ready.notify(); },
    play() {}, pause() {}, activate() {}, destroy() {}, resetSamples() {},
    addSamples(samples) {
      for (const value of samples) {
        assert(Number.isFinite(value));
        peak = Math.max(peak, Math.abs(value));
        energy += value * value;
        count++;
      }
    },
  };
  const player = new alphaTab.synth.AlphaSynth(sink, 500);
  player.soundFontLoadFailed.on(error => { throw error; });
  player.midiLoadFailed.on(error => { throw error; });
  player.loadSoundFont(new Uint8Array(fs.readFileSync(soundFont)), false);
  player.loadMidiFile(midiFile);
  assert(player.isReadyForPlayback && player.play());
  // Advance the virtual audio device. A silent pickup can outlast the
  // synth buffer, so just requesting data never reaches the first note.
  for (let i = 0; i < 1000 && (peak <= 0.001 || count < 2 * sink.sampleRate); i++) {
    const before = count;
    sink.sampleRequest.notify();
    if (count > before) sink.samplesPlayed.notify((count - before) / 2);
  }
  player.destroy();
  const rms = Math.sqrt(energy / count);
  assert(peak > 0.001 && rms > 0.0001, "Synth output is silent");
  return { peak, rms };
}

const [, , input, expectedBars, sfDir, arrangedPath] = process.argv;
const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(new Uint8Array(fs.readFileSync(input)));
assert.equal(score.masterBars.length, Number(expectedBars));
const arranged = arrangedPath && JSON.parse(fs.readFileSync(arrangedPath, "utf8"));
const { BrushDown, BrushUp, ArpeggioDown, ArpeggioUp } = alphaTab.model.BrushType;
const brushes = { bd: BrushDown, bu: BrushUp, ad: ArpeggioDown, au: ArpeggioUp };
if (arranged) {
  assert.equal(score.tracks.length, arranged.tracks.length);
  for (const [i, bar] of arranged.meta.bar_specs.entries()) {
    if (bar.tempo) assert.equal(score.masterBars[i].tempoAutomation.value, bar.tempo);
  }
}
for (const [index, track] of score.tracks.entries()) {
  assert.equal(track.staves[0].bars.length, Number(expectedBars));
  let tick = 0;
  const played = [];
  const strokes = [];
  for (const bar of track.staves[0].bars) {
    const start = tick;
    for (const beat of bar.voices[0].beats) {
      if (beat.brushType) strokes.push([tick, beat.brushType]);
      for (const n of beat.notes) {
        // alphaTab numbers strings from low to high, opposite to alphaTex.
        if (!n.isTieDestination) played.push([tick, 7 - n.string, n.isDead ? "x" : n.fret]);
      }
      tick += beat.playbackDuration;
    }
    assert.equal(tick - start, bar.masterBar.calculateDuration(), "Wrong bar length in " + track.name + " #" + bar.index);
  }
  if (arranged) {
    assert.equal(track.staves[0].capo, arranged.meta.capo);
    const unit = 960 / arranged.meta.ticks_per_beat;
    const expected = arranged.tracks[index].events.flatMap(e => e.positions
      .filter(p => !p.tied_hold)
      .map(p => [e.start_tick * unit, p.string, p.dead ? "x" : p.fret]));
    const order = (a, b) => a[0] - b[0] || a[1] - b[1];
    assert.deepEqual(played.sort(order), expected.sort(order), track.name);
    const expectedStrokes = arranged.tracks[index].events
      .filter(e => e.brush_ticks > 0 && e.positions.filter(p => !p.dead && !p.tied_hold).length >= 2)
      .map(e => [e.start_tick * unit, brushes[e.brush_type] ?? BrushDown]);
    assert.deepEqual(strokes, expectedStrokes, track.name + " stroke directions");
  }
}
const file = new alphaTab.midi.MidiFile();
const handler = new alphaTab.midi.AlphaSynthMidiFileHandler(file);
new alphaTab.midi.MidiFileGenerator(score, new alphaTab.Settings(), handler).generate();
const fonts = fs.readdirSync(sfDir).filter(name => name.endsWith(".sf2"));
assert.equal(fonts.length, 2);
const values = fonts.map(font => render(file, path.join(sfDir, font)));
assert.notEqual(values[0].rms, values[1].rms);
console.log(JSON.stringify({ tracks: score.tracks.length, bars: score.masterBars.length, values }));
