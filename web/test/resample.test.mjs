// The resampler the microphone falls back on: level, stopband, timing, and streaming.
import assert from "node:assert/strict";
import { test } from "node:test";

import { Resampler } from "../src/resample.js";

const tone = (rate, hz, n) => Float32Array.from({ length: n }, (_, i) => 0.5 * Math.sin(2 * Math.PI * hz * i / rate));
const rms = (a, from = 0) => Math.sqrt(a.subarray(from).reduce((s, v) => s + v * v, 0) / (a.length - from));
const db = (a, b) => 20 * Math.log10(a / b + 1e-12);

function resample(rate, input, piece = input.length) {
  const r = new Resampler(rate), parts = [];
  for (let at = 0; at < input.length; at += piece) parts.push(r.process(input.subarray(at, at + piece)));
  parts.push(r.flush());
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  parts.reduce((at, p) => (out.set(p, at), at + p.length), 0);
  return out;
}

for (const rate of [48000, 44100, 32000, 22050, 96000]) {
  test(`${rate} Hz to 16 kHz keeps speech and removes what would fold back`, () => {
    for (const hz of [200, 1000, 3000, 6500]) {
      const x = tone(rate, hz, rate), y = resample(rate, x);
      assert.equal(Math.abs(y.length - 16000) <= 1, true, `${y.length} samples`);
      assert.equal(Math.abs(db(rms(y, 2000), rms(x))) < 0.2, true, `${hz} Hz level`);
    }
    for (const hz of [9000, 10500].filter((f) => f < rate / 2)) {
      assert.equal(db(rms(resample(rate, tone(rate, hz, rate)), 2000), 0.5 / Math.SQRT2) < -55, true, `${hz} Hz stopband`);
    }
  });
}

test("every output sample sits where it should", () => {
  for (const rate of [48000, 44100]) {
    const y = new Resampler(rate).process(tone(rate, 1000, rate));
    let worst = 0;
    for (let i = 400; i < y.length; i++) worst = Math.max(worst, Math.abs(y[i] - 0.5 * Math.sin(2 * Math.PI * 1000 * i / 16000)));
    assert.equal(worst < 1e-5, true, `${rate}: ${worst}`);
  }
});

test("pieces give what the whole gives", () => {
  const x = tone(44100, 440, 44100);
  assert.deepEqual(resample(44100, x, 777), resample(44100, x));
  assert.deepEqual(resample(8000, tone(8000, 440, 8000), 100).length, 16000);
});
