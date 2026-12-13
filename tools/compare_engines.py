#!/usr/bin/env python3
"""v0.1 (sherpa-onnx) against the C engine on the EveryAyah test audio.

    tools/fetch_everyayah.sh
    python3 tools/compare_engines.py model.int8.onnx tokens.txt model.tsm path/to/tsm_decode [--no-simd]

Every ayah file is decoded the way the engine decodes a take: the audio, one second of
silence, end of input. Prints, for both engines, the phoneme error rate against the
expected phonemes (Tests/fixtures/phonemes.txt), and how often the two token strings differ.
The first file's features are also compared with kaldi-native-fbank's.

Needs sherpa-onnx, kaldi-native-fbank and numpy. A verification tool: nothing ships.
"""
import glob
import os
import subprocess
import sys
import time
import wave

import numpy as np


def read_wav(path):
    w = wave.open(path)
    return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def edits(a, b):
    """Levenshtein distance between two strings."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = row
    return prev[-1]


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    onnx_path, tokens_path, tsm_path, decoder = sys.argv[1:5]
    flags = sys.argv[5:]
    root = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(root, 'data', 'everyayah', '*', '*.wav')))
    assert files, 'run tools/fetch_everyayah.sh first'
    expected = dict(line.rstrip('\n').split('\t') for line in open(os.path.join(root, '..', 'Tests', 'fixtures', 'phonemes.txt'), encoding='utf-8'))

    # Features, first file.
    import kaldi_native_fbank as knf
    o = knf.FbankOptions()
    o.frame_opts.dither = 0
    o.frame_opts.snip_edges = False
    o.frame_opts.samp_freq = 16000
    o.mel_opts.num_bins = 80
    o.mel_opts.low_freq = 20
    o.mel_opts.high_freq = -400
    fb = knf.OnlineFbank(o)
    fb.accept_waveform(16000, read_wav(files[0]).tolist())
    fb.input_finished()
    ref = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
    tmp = tsm_path + '.features.tmp'
    subprocess.run([decoder, tsm_path, '--features', tmp, files[0]], check=True, capture_output=True)
    got = np.fromfile(tmp, np.float32).reshape(-1, 80)
    os.remove(tmp)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    d = np.abs(got - ref)
    loud = ref > -10          # away from the floor, where the log does not magnify rounding
    print(f'features, {len(ref)} frames of {os.path.basename(files[0])}: max |diff| {d.max():.3g} '
          f'(mean {d.mean():.3g}; max {d[loud].max():.3g} where the energy is above e^-10)')

    # sherpa-onnx as v0.1 configured it.
    import sherpa_onnx
    rec = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
        tokens=tokens_path, model=onnx_path, num_threads=1, sample_rate=16000, feature_dim=80,
        decoding_method='greedy_search', enable_endpoint_detection=False)

    def sherpa(gain):
        out = {}
        for path in files:
            s = rec.create_stream()
            s.accept_waveform(16000, read_wav(path) * gain)
            s.accept_waveform(16000, np.zeros(16000, np.float32))
            s.input_finished()
            while rec.is_ready(s):
                rec.decode_stream(s)
            out[path] = ''.join(rec.get_result_all(s).tokens) if hasattr(rec, 'get_result_all') else rec.get_result(s)
        return out

    seconds = sum(len(read_wav(path)) for path in files) / 16000
    t0 = time.time()
    old = sherpa(np.float32(1))
    t_old = time.time() - t0
    # The same engine on the same audio one float step quieter (gain 1 - 2^-24): how much of a
    # difference is this model's own sensitivity to the last bit.
    quieter = sherpa(np.nextafter(np.float32(1), np.float32(0)))
    noise_files = sum(old[p] != quieter[p] for p in files)
    noise_edits = sum(edits(old[p], quieter[p]) for p in files if old[p] != quieter[p])

    t0 = time.time()
    new = {}
    for i in range(0, len(files), 100):
        out = subprocess.run([decoder, tsm_path] + flags + files[i:i + 100], check=True, capture_output=True, text=True).stdout
        for line in out.splitlines():
            path, toks, _, _ = line.split('\t')
            new[path] = toks
    t_new = time.time() - t0

    err_old = err_new = ref_len = differ = between = 0
    for path in files:
        name = os.path.basename(path)
        key = f'{int(name[:3])}:{int(name[3:6])}'
        want = expected[key]
        ref_len += len(want)
        err_old += edits(old[path], want)
        err_new += edits(new[path], want)
        if old[path] != new[path]:
            differ += 1
            between += edits(old[path], new[path])
            if differ <= 5:
                print(f'  differs: {key} {os.path.basename(os.path.dirname(path))}\n    v0.1 {old[path]}\n    C    {new[path]}')
    total = sum(len(v) for v in old.values())
    print(f'{len(files)} ayah files, {seconds / 60:.1f} minutes, {ref_len} expected tokens')
    print(f'phoneme error rate against the expected text: v0.1 (sherpa-onnx) {100 * err_old / ref_len:.3f}%   C engine {100 * err_new / ref_len:.3f}%')
    print(f'token strings that differ between the two: {differ} of {len(files)} files; {between} token edits of {total} ({100 * between / total:.4f}%)')
    print(f'for scale, sherpa-onnx {sherpa_onnx.__version__} against itself with the audio one float step quieter: '
          f'{noise_files} of {len(files)} files; {noise_edits} token edits ({100 * noise_edits / total:.4f}%)')
    print(f'decode time: sherpa-onnx {t_old:.1f} s (real-time factor {t_old / seconds:.4f}), C engine {t_new:.1f} s ({t_new / seconds:.4f}), one thread each')
    return 0


if __name__ == '__main__':
    sys.exit(main())
