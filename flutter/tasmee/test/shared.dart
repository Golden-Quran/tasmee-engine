// The tests every platform runs: c/tests/test_checker.c through the Dart API, the audio
// plumbing, and the live checker. native_test.dart and web_test.dart supply the files.
import 'dart:typed_data';

import 'package:tasmee/tasmee.dart';
import 'package:test/test.dart';

import 'support.dart';

typedef Files = ({Uint8List spans, Uint8List model, Uint8List? wasm, Uint8List? wasmNoSimd});

void sharedTests(Future<Files> Function() read, {required Set<String> kernels}) {
  late Files files;
  late Tasmee tasmee;

  setUpAll(() async {
    files = await read();
    tasmee = await Tasmee.load(spans: files.spans, model: files.model, wasm: files.wasm, wasmNoSimd: files.wasmNoSimd);
  });
  tearDownAll(() => tasmee.dispose());

  List<WordStatus> statuses(Ayah ayah) => [for (final w in ayah.words) w.status];

  test('loads', () {
    expect(tasmee.version, matches(RegExp(r'^\d+\.\d+\.\d+$')));
    expect(kernels, contains(tasmee.kernels));
    expect(tasmee.ayat, 6236);
    expect(tasmee.readable(passage(files.spans, 114, 1, 1)), isNotEmpty);
  });

  test('a reading as written is all correct', () {
    final c = tasmee.checker(1);
    expect(c.ayahs, hasLength(7));
    expect(c.ayahs[0].words[0].expected, 'بِسمِ');
    expect(c.done, isFalse);
    final before = c.ayahs;
    expect(identical(c.ayahs, before), isTrue);
    expect(c.hear(passage(files.spans, 1, 1, 7)), isTrue);
    expect(identical(c.ayahs, before), isFalse);
    expect(c.done, isTrue);
    for (final ayah in c.ayahs) {
      expect(ayah.complete, isTrue);
      expect(statuses(ayah), everyElement(WordStatus.correct));
      for (final w in ayah.words) {
        expect((w.reason, w.heard, w.excluded), (null, '', false));
      }
    }
    // Done: nothing more is heard.
    expect(c.hear(passage(files.spans, 1, 1, 7)), isFalse);
    expect(c.feed(Float32List(160)), isFalse);
    c.dispose();
    expect(() => c.done, throwsStateError);
    c.dispose();
  });

  test('a lazim madd cut short is a madd mistake', () {
    final c = tasmee.checker(1);
    c.hear(passage(files.spans, 1, 1, 7).replaceFirst('ضضَاااااال', 'ضضَااال'));
    final last = c.ayahs[6];
    expect(last.words, hasLength(9));
    expect((last.words[8].status, last.words[8].reason), (WordStatus.harakat, MistakeReason.madd));
    expect(statuses(last).sublist(0, 8), everyElement(WordStatus.correct));
    c.dispose();
  });

  test('a ghunnah left out is a ghunnah mistake', () {
    final row = span(files.spans, 5, 109);
    final p = row['p'] as String, cuts = (row['cuts'] as List).cast<int>();
    final at = p.indexOf('نن', cuts[10]); // every character here is one UTF-16 unit
    final c = tasmee.checker(5, first: 109, last: 109);
    c.hear('${p.substring(0, at + 2)}\u06E1${p.substring(at + 2)}'); // the engine's sign of no ghunnah
    final words = c.ayahs[0].words;
    expect((words[11].status, words[11].reason), (WordStatus.harakat, MistakeReason.ghunnah));
    expect((words[10].status, words[10].reason), (WordStatus.correct, null));
    c.dispose();
  });

  test('a stop with no qalqalah is a qalqalah mistake', () {
    // 5:109 ends on the ب of الغيوب; the engine writes U+06E0 after it when it hears no release.
    final c = tasmee.checker(5, first: 109, last: 109);
    c.hear('${span(files.spans, 5, 109)['p']}\u06E0');
    final words = c.ayahs[0].words;
    expect((words[14].status, words[14].reason), (WordStatus.harakat, MistakeReason.qalqalah));
    expect((words[13].status, words[13].reason), (WordStatus.correct, null));
    c.dispose();
  });

  test('a wrong word says what was heard', () {
    final c = tasmee.checker(114, last: 1);
    c.hear(passage(files.spans, 114, 1, 1).replaceFirst('قُل', 'كُل'));
    final words = c.ayahs[0].words;
    expect(words, hasLength(4));
    expect(words[0].status, WordStatus.wrong);
    expect(words[0].heard, contains('ل'));
    expect(statuses(c.ayahs[0]).sublist(1), everyElement(WordStatus.correct));
    c.dispose();
  });

  test('the range defaults to the end of the sura', () {
    var c = tasmee.checker(114);
    expect([for (final a in c.ayahs) a.number], [1, 2, 3, 4, 5, 6]);
    expect(c.currentAyah, 0);
    expect(c.sura, 114);
    c.dispose();
    c = tasmee.checker(114, first: 3, last: 4);
    expect([for (final a in c.ayahs) a.number], [3, 4]);
    c.dispose();
    expect(() => tasmee.checker(115), throwsA(isA<TasmeeException>()));
  });

  test('a partial shows and does not commit', () {
    final c = tasmee.checker(114, last: 2, lastWords: (ayah, word) => 'ٱلۡجِنَّةِ');
    expect(c.hear(passage(files.spans, 114, 1, 1), isFinal: false), isTrue);
    expect(c.done, isFalse);
    expect(c.hear(passage(files.spans, 114, 1, 1)), isTrue);
    expect([for (final a in c.ayahs) a.complete], [true, false]);
    expect(c.currentAyah, 1);
    c.dispose();
  });

  test('the locator finds an ayah from what was heard', () {
    final locator = tasmee.locator();
    expect(locator.locate('').kind, LocateKind.listening);
    final found = locator.locate(passage(files.spans, 112, 1, 2));
    expect((found.kind, found.sura, found.ayah, found.word), (LocateKind.found, 112, 1, 0));
    locator.dispose();
  });

  test('silence is heard as nothing, and a silent microphone is reported', () {
    final c = tasmee.checker(114, last: 1);
    expect(c.feed(Float32List(3 * sampleRate)), isFalse);
    expect(c.end(), isFalse);
    expect(statuses(c.ayahs[0]), [WordStatus.current, WordStatus.pending, WordStatus.pending, WordStatus.pending]);
    expect((c.error, c.done, c.level), ('', false, (level: 0.0, speech: false)));
    // A new microphone session: ten seconds of it, not seven.
    c.feed(Float32List(10 * sampleRate - chunkSamples));
    expect(c.error, '');
    c.feedPcm16(Int16List(chunkSamples));
    expect(c.error, 'mic-silent');
    c.dispose();
  });

  test('a session is the same however the audio arrives', () {
    final pcm = voice(9 * sampleRate);
    final ints = Int16List.fromList([for (final v in pcm) (v * 32768).round()]); // exact: voice() made them of integers
    final sessions = <List<Ayah>>[];
    for (var form = 0; form < 3; form++) {
      final c = tasmee.checker(1);
      if (form == 0) {
        c.feed(pcm);
      } else if (form == 1) {
        for (var at = 0, step = 37; at < pcm.length; at += step, step = step * 7 % 4001 + 1) {
          c.feed(Float32List.sublistView(pcm, at, at + step > pcm.length ? pcm.length : at + step));
        }
      } else {
        for (var at = 0; at < ints.length; at += 333) {
          c.feedPcm16(Int16List.sublistView(ints, at, at + 333 > ints.length ? ints.length : at + 333));
        }
      }
      c.end();
      expect(c.error, '');
      expect(c.level.level, inInclusiveRange(0, 1));
      sessions.add(c.ayahs);
      c.dispose();
    }
    expect(sessions[1], sessions[0]);
    expect(sessions[2], sessions[0]);
    expect([for (final a in tasmee.check(pcm, 1)) a.number], [1, 2, 3, 4, 5, 6, 7]);
  });

  test('the recognizer hears a voice', () {
    final pcm = voice(6 * sampleRate);
    final r = tasmee.recognizer();
    final events = [...r.feed(Float32List.sublistView(pcm, 0, 50000)), ...r.feed(Float32List.sublistView(pcm, 50000)), ...r.end()];
    expect(events.whereType<LevelEvent>().any((e) => e.speech), isTrue);
    expect(events.whereType<ErrorEvent>(), isEmpty);
    r.resetAyah();
    r.dispose();
    expect(() => r.feed(pcm), throwsStateError);
    // Deterministic: the same audio is the same takes.
    expect(tasmee.transcribe(pcm), tasmee.transcribe(pcm));
  });

  test('loads without the model, for transcripts only', () async {
    final t = await Tasmee.load(spans: files.spans, wasm: files.wasm, wasmNoSimd: files.wasmNoSimd);
    final c = t.checker(112);
    expect(c.hear(passage(files.spans, 112, 1, 4)), isTrue);
    expect(c.done, isTrue);
    expect(c.feed(Float32List(sampleRate)), isFalse);
    expect(() => t.recognizer(), throwsStateError);
    t.dispose();
    expect(() => t.checker(1), throwsStateError);
    expect(() => c.done, throwsStateError);
    c.dispose();
    await expectLater(
      Tasmee.load(spans: files.spans, model: Uint8List(64), wasm: files.wasm),
      throwsA(isA<TasmeeException>().having((e) => e.message, 'message', contains('model.tsm'))),
    );
    await expectLater(
      Tasmee.load(spans: Uint8List.fromList('{'.codeUnits), wasm: files.wasm),
      throwsA(isA<TasmeeException>().having((e) => e.message, 'message', contains('word_spans'))),
    );
  });

  test('decodeWav reads 16 kHz mono PCM16 and refuses the rest', () {
    Uint8List wav(int rate, int channels, List<int> samples) {
      final b = ByteData(44 + 2 * samples.length);
      void tag(int at, String s) => s.codeUnits.asMap().forEach((i, c) => b.setUint8(at + i, c));
      tag(0, 'RIFF');
      b.setUint32(4, 36 + 2 * samples.length, Endian.little);
      tag(8, 'WAVEfmt ');
      b.setUint32(16, 16, Endian.little);
      b.setUint16(20, 1, Endian.little);
      b.setUint16(22, channels, Endian.little);
      b.setUint32(24, rate, Endian.little);
      b.setUint32(28, rate * channels * 2, Endian.little);
      b.setUint16(32, channels * 2, Endian.little);
      b.setUint16(34, 16, Endian.little);
      tag(36, 'data');
      b.setUint32(40, 2 * samples.length, Endian.little);
      samples.asMap().forEach((i, s) => b.setInt16(44 + 2 * i, s, Endian.little));
      return b.buffer.asUint8List();
    }

    expect(decodeWav(wav(16000, 1, [16384, -32768, 0, 1])), [0.5, -1, 0, 1 / 32768]);
    expect(pcm16ToFloat(Int16List.fromList([16384, -32768])), [0.5, -1]);
    expect(() => decodeWav(wav(44100, 1, [0])), throwsFormatException);
    expect(() => decodeWav(wav(16000, 2, [0, 0])), throwsFormatException);
    expect(() => decodeWav(Uint8List(20)), throwsFormatException);
  });

  group('live', () {
    late LiveTasmee live;

    setUpAll(() async {
      live = await LiveTasmee.start(spans: files.spans, model: files.model, wasm: files.wasm, wasmNoSimd: files.wasmNoSimd);
    });
    tearDownAll(() => live.close());

    test('starts with the engine this platform has', () {
      expect(live.version, tasmee.version);
      expect(live.kernels, tasmee.kernels);
    });

    test('grades a transcript and reports it', () async {
      final checker = await live.checker(1, last: 7);
      expect(checker.state.ayahs, hasLength(7));
      expect(checker.state.done, isFalse);
      final reported = <LiveState>[];
      final listening = checker.states.listen(reported.add);
      final state = await checker.hear(passage(files.spans, 1, 1, 7).replaceFirst('ضضَاااااال', 'ضضَااال'));
      expect(state.done, isTrue);
      expect(state.ayahs[6].words[8].reason, MistakeReason.madd);
      expect(identical(checker.state, state), isTrue);
      await Future<void>.delayed(Duration.zero);
      expect(reported, hasLength(1));
      await listening.cancel();
      await checker.close();
      expect(identical(await checker.end(), state), isTrue); // closed: nothing more happens
    });

    test('hears audio as the engine on this thread does', () async {
      final pcm = voice(9 * sampleRate);
      final direct = tasmee.checker(1);
      direct
        ..feed(pcm)
        ..end();
      final checker = await live.checker(1);
      final before = checker.state.ayahs;
      var states = 0;
      checker.states.listen((_) => states++);
      for (var at = 0; at < pcm.length; at += 800) {
        checker.feed(Float32List.sublistView(pcm, at, at + 800));
      }
      final state = await checker.end();
      await pumpEventQueue(); // the stream delivers after the future does
      expect(state.ayahs, direct.ayahs);
      expect(state.error, '');
      expect(states, pcm.length ~/ 800 + 1);
      // Unchanged grading keeps the list a widget is already showing.
      if (direct.ayahs == before) expect(identical(state.ayahs, before), isTrue);
      direct.dispose();
      await checker.close();
    });

    test('refuses ayat that do not exist', () async {
      await expectLater(live.checker(115), throwsA(anything));
      final still = await live.checker(114);
      expect(still.state.ayahs, hasLength(6));
      await still.close();
    });
  });
}
