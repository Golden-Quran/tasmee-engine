#!/usr/bin/env python3
"""Reference tensors from onnxruntime for c/tools/tsm_verify.

    python3 tools/verify_model.py model.int8.onnx model.tsm audio.wav reference.bin [chunks]

Runs the first `chunks` (default 6) streaming chunks of a 16 kHz mono wav through onnxruntime,
exactly as sherpa-onnx feeds the model (kaldi-native-fbank features, 77-frame chunks every 64
frames, caches carried over), and writes the value of every tensor the C engine has, per chunk.
model.tsm.map.json (written by convert_model.py) says which ONNX tensor each C tensor is.

Needs onnx, onnxruntime, numpy and kaldi-native-fbank. A verification tool: nothing ships.
"""
import json
import struct
import sys
import wave

import kaldi_native_fbank as knf
import numpy as np
import onnx
import onnxruntime as ort

import onnx_numpy as on


def features(samples):
    o = knf.FbankOptions()
    o.frame_opts.dither = 0
    o.frame_opts.snip_edges = False
    o.frame_opts.samp_freq = 16000
    o.mel_opts.num_bins = 80
    o.mel_opts.low_freq = 20
    o.mel_opts.high_freq = -400
    fb = knf.OnlineFbank(o)
    fb.accept_waveform(16000, samples.tolist())
    fb.input_finished()
    return np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])


def read_wav(path):
    w = wave.open(path)
    assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, 'need 16 kHz mono PCM16'
    return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    onnx_path, tsm_path, wav_path, out_path = sys.argv[1:5]
    n_chunks = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    mapping = json.load(open(tsm_path + '.map.json'))
    model = onnx.load(onnx_path)
    on.fix_batch(model)
    inputs = {i.name for i in model.graph.input}
    outputs = [o.name for o in model.graph.output]
    extra = set(mapping['tensors']) - inputs - set(outputs)
    for pair in mapping['quant'].values():
        extra.update(pair)
    for name in sorted(extra):
        model.graph.output.append(onnx.helper.make_empty_tensor_value_info(name))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL   # keep every tensor
    session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
    names = [o.name for o in session.get_outputs()]

    feats = features(read_wav(wav_path))
    feeds = on.zero_inputs(model)
    chunks = []
    done = 0
    while done + 77 < len(feats) and len(chunks) < n_chunks:
        feeds['x'] = feats[done:done + 77][None]
        values = dict(zip(names, session.run(None, feeds)))
        values.update(feeds)
        chunks.append(values)
        feeds = {k: v for k, v in feeds.items()}
        for name in outputs:
            if name.startswith('new_'):
                feeds[name[4:]] = values[name]
        done += 64
    assert chunks, 'audio shorter than one chunk'

    with open(out_path, 'wb') as f:
        f.write(b'TSMR' + struct.pack('<I', len(chunks)))
        for values in chunks:
            f.write(struct.pack('<I', len(mapping['tensors'])))
            for name, tid in mapping['tensors'].items():
                v = np.ascontiguousarray(values[name])
                scale, zero = 0.0, 0
                if name in mapping['quant']:
                    scale = float(values[mapping['quant'][name][0]])
                    zero = int(values[mapping['quant'][name][1]])
                    assert v.dtype == np.uint8
                else:
                    assert v.dtype == np.float32, (name, v.dtype)
                data = v.tobytes()
                f.write(struct.pack('<iIfi', tid, len(data), scale, zero) + data + b'\0' * (-len(data) % 4))
    print(f'{len(chunks)} chunks, {len(mapping["tensors"])} tensors each -> {out_path}')


if __name__ == '__main__':
    main()
