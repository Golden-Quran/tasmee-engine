// The demo page in a real browser (headless Chromium through Playwright): the worker, a WAV
// file, and the microphone, which Chromium plays from a file. Skipped where Playwright is not
// installed (`npm install --no-save playwright && npx playwright install chromium`).
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

import { serve } from "../demo/serve.mjs";

let chromium = null;
try {
  ({ chromium } = createRequire(import.meta.url)("playwright"));
} catch {
  // not installed: every test below is skipped
}
const skip = chromium ? false : "Playwright is not installed";

const RATE = 16000;
const spans = JSON.parse(readFileSync(new URL("../../Sources/TasmeeEngine/Resources/tasmee/word_spans.json", import.meta.url), "utf8"));

/** A buzz with pauses, as PCM16: not a recitation, only something for the voice gate to hear. The
 * pauses hold a faint room (-61 dBFS): the model gives nothing for the buzz, so the gate takes it for
 * the room's own noise until something quieter, but not silent, is heard. */
function buzz(seconds) {
  const pcm = new Int16Array(seconds * RATE);
  for (let i = 0; i < pcm.length; i++) {
    const t = i % 48000;
    pcm[i] = t < 32000 ? Math.round(6000 * Math.sign(Math.sin(2 * Math.PI * 110 * i / RATE)) * Math.min(1, (t % 4000) / 400)) : ((i * 7919) % 5 - 2) * 20;
  }
  return pcm;
}

function wav(pcm) {
  const b = Buffer.alloc(44 + 2 * pcm.length);
  b.write("RIFF", 0); b.writeUInt32LE(36 + 2 * pcm.length, 4); b.write("WAVEfmt ", 8);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(RATE, 24);
  b.writeUInt32LE(2 * RATE, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34);
  b.write("data", 36); b.writeUInt32LE(2 * pcm.length, 40);
  Buffer.from(pcm.buffer).copy(b, 44);
  return b;
}

let server, browser, page, dir, errors;

before(async () => {
  if (skip) return;
  dir = mkdtempSync(join(tmpdir(), "tasmee-web-"));
  writeFileSync(join(dir, "mic.wav"), wav(buzz(12)));
  server = await serve(0);
  browser = await chromium.launch({
    args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
           "--use-file-for-fake-audio-capture=" + join(dir, "mic.wav"), "--autoplay-policy=no-user-gesture-required"],
  });
  page = await browser.newPage();
  errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(() => document.getElementById("status").textContent === "Ready.", null, { timeout: 60000 });
});

after(async () => {
  await browser?.close();
  server?.close();
  if (dir) rmSync(dir, { recursive: true, force: true });
});

test("the page loads the engine in a worker and shows the passage", { skip }, async () => {
  assert.match(await page.textContent("#engine"), /Engine \d+\.\d+\.\d+, simd128 kernels/);
  assert.equal(await page.locator(".ayah").count(), 7);
  assert.equal(await page.locator(".ayah").first().locator(".word").first().textContent(), "بِسمِ");
  assert.equal(await page.locator(".word.current").count(), 1);
});

test("a transcript is graded through the worker", { skip }, async () => {
  const said = [1, 2, 3, 4, 5, 6, 7].map((a) => spans[`1:${a}`].p).join("").replace("ضضَاااااال", "ضضَااال");
  await page.evaluate((text) => window.tasmeeDemo.checker.hear(text), said);
  await page.waitForFunction(() => document.getElementById("status").textContent === "Complete.");
  assert.equal(await page.locator(".word.correct").count(), 28);
  assert.equal(await page.locator(".word.harakat").count(), 1);
  assert.equal(await page.locator(".word.harakat small").textContent(), "madd");
});

test("a WAV file is checked", { skip }, async () => {
  await page.setInputFiles("#file", { name: "buzz.wav", mimeType: "audio/wav", buffer: wav(buzz(4)) });
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Checked"));
  assert.equal(await page.locator(".ayah").count(), 7);
  await page.setInputFiles("#file", { name: "bad.wav", mimeType: "audio/wav", buffer: Buffer.from("not a wav file at all") });
  await page.waitForFunction(() => document.getElementById("status").classList.contains("error"));
  assert.match(await page.textContent("#status"), /not a WAV/);
});

test("the microphone is heard at 16 kHz", { skip }, async () => {
  await page.fill("#sura", "114");
  await page.click("#start");
  await page.waitForFunction(() => document.getElementById("status").textContent === "Listening…", null, { timeout: 20000 });
  assert.equal(await page.isDisabled("#start"), true);
  // What reaches the engine: count it for two seconds of wall clock.
  const heard = await page.evaluate(async () => {
    const checker = window.tasmeeDemo.checker, feed = checker.feed.bind(checker);
    let samples = 0, peak = 0;
    checker.feed = (s) => { samples += s.length; for (const v of s) peak = Math.max(peak, Math.abs(v)); feed(s); };
    await new Promise((r) => setTimeout(r, 2000));
    return { samples, peak };
  });
  assert.equal(heard.samples > 0.8 * 2 * RATE && heard.samples < 1.2 * 2 * RATE, true, `${heard.samples} samples in 2 s`);
  assert.equal(heard.peak > 0.05, true, `peak ${heard.peak}`);
  // The gate hears the buzz as a voice: the meter turns.
  await page.waitForFunction(() => document.getElementById("meter").classList.contains("speech"), null, { timeout: 15000 });
  await page.click("#stop");
  assert.equal(await page.textContent("#status"), "Stopped.");
  assert.equal(await page.isDisabled("#stop"), true);
  assert.equal(await page.evaluate(() => window.tasmeeDemo.checker.isRunning), false);
});

test("the page raised no errors", { skip }, () => {
  assert.deepEqual(errors, []);
});
