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
  for (let i = 0; i < 50; i++) sink.sampleRequest.notify();
  player.destroy();
  const rms = Math.sqrt(energy / count);
  assert(peak > 0.001 && rms > 0.0001, "Synth output is silent");
  return { peak, rms };
}

const [, , input, expectedBars, sfDir] = process.argv;
const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(new Uint8Array(fs.readFileSync(input)));
assert.equal(score.masterBars.length, Number(expectedBars));
for (const track of score.tracks) {
  assert.equal(track.staves[0].bars.length, Number(expectedBars));
  for (const bar of track.staves[0].bars) {
    const ticks = bar.voices[0].beats.reduce((n, beat) => n + beat.playbackDuration, 0);
    assert.equal(ticks, bar.masterBar.calculateDuration(), "Wrong bar length in " + track.name + " #" + bar.index);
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
