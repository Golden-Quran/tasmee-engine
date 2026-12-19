import type { Ayah, Source } from "./tasmee.js";

export type LiveError = "mic-unavailable" | "mic-silent" | "engine-crashed";

export interface LiveOptions {
  sura: number;
  first?: number;
  /** Omitted or 0: to the end of the sura. */
  last?: number;
  onProgress?: (ayahs: Ayah[], currentAyah: number) => void;
  onComplete?: (ayahs: Ayah[]) => void;
  onError?: (reason: LiveError, cause?: unknown) => void;
  /** The microphone is open. */
  onListening?: () => void;
  /** For a meter: 0..1, and whether a voice is heard. */
  onLevel?: (level: number, speech: boolean) => void;
  /** Where each file is served, when not next to the module. */
  files?: { wasm?: Source; wasmNoSimd?: Source; model?: Source; spans?: Source };
  /** A Worker already running worker.js, to share between checkers. */
  worker?: Worker;
  /** Where mic-worklet.js is served. */
  worklet?: string | URL;
  deviceId?: string;
}

export class LiveChecker {
  static create(options: LiveOptions): Promise<LiveChecker>;
  ayahs: Ayah[];
  currentAyah: number;
  done: boolean;
  readonly isRunning: boolean;
  engine: { version: string; kernels: string } | null;
  /** Open the microphone. Call it from a click or a key press. */
  start(): Promise<void>;
  /** Close the microphone; the last take is finished, graded and reported. */
  stop(): void;
  /** Audio from elsewhere: 16 kHz mono. */
  feed(samples: Float32Array): void;
  /** The audio fed by hand is over. */
  end(): Promise<Ayah[]>;
  hear(phonemes: string, final?: boolean): void;
  release(): void;
}
