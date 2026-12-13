# Changelog

## 0.1.0

First public release.

- Android library (`com.github.Golden-Quran.tasmee-engine:tasmee`, with the model as `:tasmee-model`) and Swift package (`TasmeeEngine`).
- Streaming phoneme recognition with sherpa-onnx; model `users-e27` (zipformer2 CTC, 47 tokens).
- Word-by-word grader: correct / wrong / harakat, repeats, ayah-to-ayah chaining, carry-over
  between takes, ayah locator for starting anywhere.
- `TasmeeChecker`: mic, recognizer and grader behind one class.
- Phonemizer and table builder in `tools/`.
