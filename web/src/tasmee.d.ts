/** A URL, a path (Node), a Response or the bytes themselves. */
export type Source = string | URL | Response | ArrayBuffer | ArrayBufferView;

/** 16 kHz mono: floats in -1..1, or PCM16. */
export type Audio = Float32Array | Int16Array | Float64Array | number[];

export const RATE: 16000;
/** The engine counts its rules in 100 ms chunks. */
export const CHUNK: 1600;
/** A whole recording is given this much silence first. */
export const LEAD_SECONDS: 1;

export type WordStatus = "pending" | "current" | "correct" | "harakat" | "wrong";
export type MistakeReason = "vowel" | "madd" | "ghunnah" | "qalqalah";

export interface Word {
  /** 0-based within its ayah, one per word of the mushaf. */
  index: number;
  /** The word as the span table writes it, readable Arabic. */
  expected: string;
  status: WordStatus;
  /** Of a "harakat" word; null for every other. */
  reason: MistakeReason | null;
  /** What was heard instead, readable Arabic; empty when the letters match. */
  heard: string;
  /** Before where the session started, mid-ayah. */
  excluded: boolean;
}

export interface Ayah {
  number: number;
  complete: boolean;
  words: Word[];
}

export type RecognizerEvent =
  | { kind: "partial"; text: string }
  | { kind: "final"; text: string }
  | { kind: "level"; level: number; speech: boolean }
  | { kind: "error"; reason: "mic-silent" | "engine-crashed" };

export type LocateResult =
  | { kind: "found"; sura: number; ayah: number; word: number; heardStart: number }
  | { kind: "listening" | "ambiguous" | "gave-up" };

export interface LoadOptions {
  /** tasmee.wasm; by default the one in this package's dist/. */
  wasm?: Source;
  /** tasmee-nosimd.wasm, taken by a browser without WebAssembly SIMD. */
  wasmNoSimd?: Source;
  /** model.tsm (25 MB). null loads none: transcripts can be graded, audio cannot be heard. */
  model?: Source | null;
  /** word_spans.json. */
  spans?: Source;
}

export interface CheckerOptions {
  /** The mushaf text of a word (the grader asks for each ayah's last only). */
  lastWords?: (ayahNumber: number, wordIndex: number) => string | null | undefined;
}

export class Checker {
  readonly sura: number;
  /** Audio as it arrives, any amount. Returns whether the session changed. */
  feed(audio: Audio): boolean;
  /** The audio is over: the open take is finished and judged. Audio fed later goes on with the passage. */
  end(): boolean;
  /** Grade a transcript in the phoneme script in place of audio. */
  hear(phonemes: string, final?: boolean): boolean;
  /** The session as it stands: a fresh array whenever it changed. */
  readonly ayahs: Ayah[];
  readonly done: boolean;
  /** The index, in ayahs, of the ayah the reciter is on. */
  readonly currentAyah: number;
  /** "", "mic-silent" or "engine-crashed". */
  readonly error: string;
  readonly level: { level: number; speech: boolean };
  free(): void;
}

export class Recognizer {
  feed(audio: Audio): RecognizerEvent[];
  end(): RecognizerEvent[];
  resetAyah(): void;
  free(): void;
}

export class Locator {
  /** Where in the mushaf what was heard (phoneme script) belongs. */
  locate(heard: string): LocateResult;
  free(): void;
}

export class Tasmee {
  static load(options?: LoadOptions): Promise<Tasmee>;
  readonly version: string;
  /** "simd128" or "portable". */
  readonly kernels: string;
  /** Ayat in the span table. */
  readonly ayat: number;
  readonly closed: boolean;
  /** Ayat first..last of a sura; last omitted or 0: to the end of the sura. */
  checker(sura: number, first?: number, last?: number, options?: CheckerOptions): Checker;
  recognizer(): Recognizer;
  locator(): Locator;
  /** Grade a whole recording. */
  check(audio: Audio, sura: number, first?: number, last?: number, options?: CheckerOptions): Ayah[];
  /** Every take heard in a whole recording, in the phoneme script. */
  transcribe(audio: Audio): string[];
  /** Phoneme script as readable Arabic. */
  readable(phonemes: string): string;
  free(): void;
}

/** The samples of a 16 kHz mono 16-bit WAV file; throws for any other. */
export function decodeWav(file: ArrayBuffer | Uint8Array): Float32Array;
