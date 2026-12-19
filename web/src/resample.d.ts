/** A stream from one sample rate to another (16 kHz by default). */
export class Resampler {
  constructor(from: number, to?: number);
  process(input: Float32Array): Float32Array;
  flush(): Float32Array;
}
