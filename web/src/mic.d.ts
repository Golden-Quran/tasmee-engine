export const RATE: 16000;

export interface Microphone {
  /** The device's own rate; the samples handed over are always 16 kHz. */
  deviceRate: number;
  close(): void;
}

/** Opens the microphone with voice processing off and hands over 16 kHz mono audio. */
export function openMicrophone(
  onSamples: (samples: Float32Array) => void,
  options?: { deviceId?: string; worklet?: string | URL },
): Promise<Microphone>;
