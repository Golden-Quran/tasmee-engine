// The WebAssembly build through its JavaScript API, in Node. Run `node build.mjs` first.
//
//   1. The C library's own checker tests (c/tests/test_checker.c), through tasmee.js.
//   2. Audio: the same session however it is cut up, and the same events from the SIMD module
//      and the one without.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, before, test } from "node:test";

import { CHUNK, RATE, Tasmee, decodeWav } from "../src/tasmee.js";

const repo = new URL("../../", import.meta.url);
const spans = JSON.parse(readFileSync(new URL("Sources/TasmeeEngine/Resources/tasmee/word_spans.json", repo), "utf8"));
const passage = (sura, from, to) => {
  let out = "";
  for (let a = from; a <= to; a++) out += spans[`${sura}:${a}`].p;
  return out;
};
const statuses = (ayah) => ayah.words.map((w) => w.status);

/** test_engine's made-up voice: integer arithmetic only, so the samples are the same everywhere. */
function voice(n) {
  const pcm = new Float32Array(n);
  let lcg = 12345;
  for (let i = 0; i < n; i++) {
    const t = i % 48000;
    let v = 0;
    if (t < 32000) {
      const pitch = 90 + (Math.floor(i / 4000) % 7) * 11;
      for (let h = 1; h <= 5; h++) {
        const phase = (i * h) % pitch;
        const tri = phase * 2 < pitch ? phase * 4 - pitch : 3 * pitch - phase * 4;
        v += Math.trunc(tri * 6000 / (pitch * h));
      }
      const env = t % 4000 < 400 ? t % 4000 : 400;
      v = Math.trunc(v * env / 400);
    }
    lcg = (Math.imul(lcg, 1664525) + 1013904223) >>> 0;
    v += (lcg >>> 24) - 128;
    pcm[i] = v / 32768;
  }
  return pcm;
}

let tasmee;
before(async () => { tasmee = await Tasmee.load(); });
after(() => tasmee.free());

test("loads the packaged files", () => {
  const gradle = readFileSync(new URL("android/tasmee/build.gradle.kts", repo), "utf8");
  assert.equal(tasmee.version, /"VERSION"\)\.orElse\("([^"]*)"\)/.exec(gradle)[1]);
  assert.equal(tasmee.version, JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")).version);
  assert.equal(tasmee.kernels, "simd128");
  assert.equal(tasmee.ayat, 6236);
  assert.equal(tasmee.readable(passage(114, 1, 1)).length > 0, true);
});

test("a reading as written is all correct", () => {
  const c = tasmee.checker(1);
  assert.equal(c.ayahs.length, 7);
  assert.equal(c.ayahs[0].words[0].expected, "بِسمِ");
  assert.equal(c.done, false);
  const before = c.ayahs;
  assert.equal(c.hear(passage(1, 1, 7)), true);
  assert.notEqual(c.ayahs, before);
  assert.equal(c.done, true);
  for (const ayah of c.ayahs) {
    assert.equal(ayah.complete, true);
    assert.deepEqual(statuses(ayah), ayah.words.map(() => "correct"));
    for (const w of ayah.words) assert.deepEqual([w.reason, w.heard, w.excluded], [null, "", false]);
  }
  // Done: nothing more is heard.
  assert.equal(c.hear(passage(1, 1, 7)), false);
  assert.equal(c.feed(new Float32Array(160)), false);
  c.free();
  assert.throws(() => c.done, /after free/);
  c.free();
});

test("a lazim madd cut short is a madd mistake", () => {
  const c = tasmee.checker(1);
  c.hear(passage(1, 1, 7).replace("ضضَاااااال", "ضضَااال"));
  const last = c.ayahs[6];
  assert.equal(last.words.length, 9);
  assert.deepEqual([last.words[8].status, last.words[8].reason], ["harakat", "madd"]);
  assert.deepEqual(statuses(last).slice(0, 8), Array(8).fill("correct"));
  c.free();
});

test("a ghunnah left out is a ghunnah mistake", () => {
  const span = spans["5:109"], points = Array.from(span.p);
  const at = points.join("").indexOf("نن", points.slice(0, span.cuts[10]).join("").length);
  const said = span.p.slice(0, at + 2) + "\u06E1" + span.p.slice(at + 2);       // the engine's sign of no ghunnah
  const c = tasmee.checker(5, 109, 109);
  c.hear(said);
  const words = c.ayahs[0].words;
  assert.deepEqual([words[11].status, words[11].reason], ["harakat", "ghunnah"]);
  assert.deepEqual([words[10].status, words[10].reason], ["correct", null]);
  c.free();
});

test("a stop with no qalqalah is a qalqalah mistake", () => {
  // 5:109 ends on the ب of الغيوب; the engine writes U+06E0 after it when it hears no release.
  const c = tasmee.checker(5, 109, 109);
  c.hear(spans["5:109"].p + "\u06E0");
  const words = c.ayahs[0].words;
  assert.deepEqual([words[14].status, words[14].reason], ["harakat", "qalqalah"]);
  assert.deepEqual([words[13].status, words[13].reason], ["correct", null]);
  c.free();
});

test("a wrong word says what was heard", () => {
  const c = tasmee.checker(114, 1, 1);
  c.hear(passage(114, 1, 1).replace("قُل", "كُل"));
  const words = c.ayahs[0].words;
  assert.equal(words.length, 4);
  assert.equal(words[0].status, "wrong");
  assert.match(words[0].heard, /ل/);
  assert.deepEqual(statuses(c.ayahs[0]).slice(1), ["correct", "correct", "correct"]);
  c.free();
});

test("the range defaults to the end of the sura", () => {
  let c = tasmee.checker(114);
  assert.deepEqual(c.ayahs.map((a) => a.number), [1, 2, 3, 4, 5, 6]);
  assert.equal(c.currentAyah, 0);
  c.free();
  c = tasmee.checker(114, 3, 4);
  assert.deepEqual(c.ayahs.map((a) => a.number), [3, 4]);
  c.free();
  assert.throws(() => tasmee.checker(115), RangeError);
});

test("a partial shows and does not commit", () => {
  const c = tasmee.checker(114, 1, 2, { lastWords: () => "ٱلۡجِنَّةِ" });
  assert.equal(c.hear(passage(114, 1, 1), false), true);
  assert.equal(c.done, false);
  assert.equal(c.hear(passage(114, 1, 1), true), true);
  assert.deepEqual(c.ayahs.map((a) => a.complete), [true, false]);
  assert.equal(c.currentAyah, 1);
  c.free();
});

test("the locator finds an ayah from what was heard", () => {
  const locator = tasmee.locator();
  assert.deepEqual(locator.locate(""), { kind: "listening" });
  const found = locator.locate(passage(112, 1, 2));
  assert.deepEqual([found.kind, found.sura, found.ayah, found.word], ["found", 112, 1, 0]);
  locator.free();
});

test("silence is heard as nothing", () => {
  const c = tasmee.checker(114, 1, 1);
  assert.equal(c.feed(new Float32Array(3 * RATE)), false);
  assert.equal(c.end(), false);
  assert.deepEqual(statuses(c.ayahs[0]), ["current", "pending", "pending", "pending"]);
  assert.deepEqual([c.error, c.done], ["", false]);
  assert.deepEqual(c.level, { level: 0, speech: false });
  c.free();
});

test("a silent microphone is reported, per microphone session", () => {
  const c = tasmee.checker(114, 1, 1);
  c.feed(new Float32Array(6 * RATE));
  c.end();
  c.feed(new Float32Array(10 * RATE - CHUNK));
  assert.equal(c.error, "");
  c.feed(new Int16Array(CHUNK));
  assert.equal(c.error, "mic-silent");
  c.free();
});

test("a session is the same however the audio arrives", () => {
  const pcm = voice(9 * RATE);
  const ints = Int16Array.from(pcm, (v) => v * 32768);        // exact: voice() made them of integers
  const sessions = [0, 1, 2].map((form) => {
    const c = tasmee.checker(1);
    if (form === 0) c.feed(pcm);
    else if (form === 1) for (let at = 0, step = 37; at < pcm.length; at += step, step = step * 7 % 4001 + 1) c.feed(pcm.subarray(at, at + step));
    else for (let at = 0; at < ints.length; at += 333) c.feed(ints.subarray(at, at + 333));
    c.end();
    assert.equal(c.error, "");
    const { level } = c.level;
    assert.equal(level >= 0 && level <= 1, true);
    const out = JSON.stringify(c.ayahs);
    c.free();
    return out;
  });
  assert.equal(sessions[1], sessions[0]);
  assert.equal(sessions[2], sessions[0]);
  assert.deepEqual(tasmee.check(pcm, 1).map((a) => a.number), [1, 2, 3, 4, 5, 6, 7]);
});

test("the module without SIMD hears the same", async () => {
  const plain = await Tasmee.load({ wasm: new URL("../dist/tasmee-nosimd.wasm", import.meta.url) });
  assert.equal(plain.kernels, "portable");
  const pcm = voice(6 * RATE);
  const hear = (t) => {
    const r = t.recognizer();
    const events = [...r.feed(pcm.subarray(0, 50000)), ...r.feed(pcm.subarray(50000)), ...r.end()];
    r.free();
    return events;
  };
  const simd = hear(tasmee), events = hear(plain);
  assert.equal(simd.some((e) => e.kind === "level" && e.speech), true);
  // Levels come from libm's log10 and may differ in the last bit; the text may not.
  const text = (list) => list.filter((e) => e.kind !== "level");
  assert.deepEqual(text(events), text(simd));
  assert.equal(events.length, simd.length);
  assert.deepEqual(plain.transcribe(pcm), tasmee.transcribe(pcm));
  plain.free();
  assert.throws(() => plain.checker(1), /after free/);
});

test("loads without the model, for transcripts only", async () => {
  const t = await Tasmee.load({ model: null });
  const c = t.checker(112);
  assert.equal(c.hear(passage(112, 1, 4)), true);
  assert.equal(c.done, true);
  assert.equal(c.feed(new Float32Array(RATE)), false);
  assert.throws(() => t.recognizer(), /without the model/);
  t.free();
  await assert.rejects(Tasmee.load({ model: new Uint8Array(64) }), /model\.tsm/);
  await assert.rejects(Tasmee.load({ model: null, spans: new TextEncoder().encode("{") }), /word_spans/);
});

test("decodeWav reads 16 kHz mono PCM16 and refuses the rest", () => {
  const wav = (rate, channels, samples) => {
    const b = new DataView(new ArrayBuffer(44 + 2 * samples.length));
    const tag = (at, s) => [...s].forEach((c, i) => b.setUint8(at + i, c.charCodeAt(0)));
    tag(0, "RIFF"); b.setUint32(4, 36 + 2 * samples.length, true); tag(8, "WAVE"); tag(12, "fmt ");
    b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, channels, true); b.setUint32(24, rate, true);
    b.setUint32(28, rate * channels * 2, true); b.setUint16(32, channels * 2, true); b.setUint16(34, 16, true);
    tag(36, "data"); b.setUint32(40, 2 * samples.length, true);
    samples.forEach((s, i) => b.setInt16(44 + 2 * i, s, true));
    return b.buffer;
  };
  assert.deepEqual([...decodeWav(wav(16000, 1, [16384, -32768, 0, 1]))], [0.5, -1, 0, 1 / 32768]);
  assert.throws(() => decodeWav(wav(44100, 1, [0])), /16 kHz mono/);
  assert.throws(() => decodeWav(wav(16000, 2, [0, 0])), /16 kHz mono/);
  assert.throws(() => decodeWav(new Uint8Array(20)), /not a WAV/);
});
