# Tasmee example

Pick a passage, press Start and recite: each word turns green (correct), amber (a vowel, a
madd, a ghunnah or a qalqalah, with the reason) or red (another word, with what was heard). One screen,
`lib/main.dart`, over `package:tasmee` and the `record` plugin for the microphone.

The engine's files are not in this directory in git. Put them there first:

```bash
cd ..                                 # flutter/tasmee
dart run tool/example_assets.dart     # model.tsm and word_spans.json into example/assets/tasmee
cd example
flutter run                           # -d linux, windows, macos, chrome, or a phone
```

For the web, build the WebAssembly modules (`node web/build.mjs` in the repository, needs the
Emscripten SDK) before `example_assets.dart`.
