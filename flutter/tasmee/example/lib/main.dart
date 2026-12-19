// Recite a passage and see each word marked as it is heard: package:tasmee in a Flutter app.
//
// The engine's files are not in this directory in git. From flutter/tasmee:
//
//     dart run tool/example_assets.dart        (after `node web/build.mjs`, for the web)
import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:record/record.dart';
import 'package:tasmee/tasmee.dart';

void main() => runApp(const TasmeeExampleApp());

/// The engine from this app's assets: loaded once, off the UI thread.
Future<LiveTasmee> loadFromAssets() async {
  Future<Uint8List> asset(String name) async {
    final data = await rootBundle.load('assets/tasmee/$name');
    return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
  }

  return LiveTasmee.start(
    spans: await asset('word_spans.json'),
    model: await asset('model.tsm'),
    // Native platforms run the library built into the app; the web needs the module.
    wasm: kIsWeb ? await asset('tasmee.wasm') : null,
    wasmNoSimd: kIsWeb ? await asset('tasmee-nosimd.wasm') : null,
  );
}

/// The microphone as the engine wants it: 16 kHz mono PCM16, with voice processing off (the
/// model was trained on unprocessed recitation). Returns null when it may not be used.
Future<Stream<Int16List>?> openMicrophone(AudioRecorder recorder) async {
  if (!await recorder.hasPermission()) return null;
  final bytes = await recorder.startStream(const RecordConfig(
    encoder: AudioEncoder.pcm16bits,
    sampleRate: sampleRate,
    numChannels: 1,
    autoGain: false,
    echoCancel: false,
    noiseSuppress: false,
  ));
  // A buffer may end in the middle of a sample: the odd byte waits for the next.
  int? odd;
  return bytes.map((chunk) {
    final all = BytesBuilder(copy: false);
    if (odd != null) all.addByte(odd!);
    all.add(chunk);
    final joined = all.takeBytes();
    odd = joined.length.isOdd ? joined.last : null;
    return ByteData.sublistView(joined).buffer.asInt16List(joined.offsetInBytes, joined.length ~/ 2).sublist(0);
  });
}

/// What the screen shows, and the engine, checker and microphone behind it.
class PassageController extends ChangeNotifier {
  PassageController({this.load = loadFromAssets});

  /// Where the engine comes from: the app's assets, or a test's own files.
  final Future<LiveTasmee> Function() load;
  AudioRecorder? _recorder;          // made when the microphone is first asked for
  LiveTasmee? _tasmee;
  LiveChecker? checker;
  StreamSubscription<LiveState>? _states;
  StreamSubscription<Int16List>? _mic;

  LiveState state = const LiveState(ayahs: []);
  String status = 'Loading the engine…';
  bool failed = false;
  bool listening = false;
  String engine = '';

  bool get ready => checker != null;

  /// Loads the engine on first use, and opens ayat [first]..[last] of [sura].
  Future<void> open(int sura, {int first = 1, int? last}) async {
    await stop();
    try {
      final tasmee = _tasmee ??= await load();
      engine = 'Engine ${tasmee.version}, ${tasmee.kernels} kernels';
      await _states?.cancel();
      await checker?.close();
      final opened = checker = await tasmee.checker(sura, first: first, last: last);
      state = opened.state;
      _states = opened.states.listen(_onState);
      _say('Ready.');
    } catch (e) {
      checker = null;
      _say(_tasmee == null ? 'The engine could not be loaded: $e' : 'No such ayat in sura $sura.', error: true);
    }
  }

  Future<void> start() async {
    final checker = this.checker;
    if (checker == null || listening || state.done) return;
    final microphone = await openMicrophone(_recorder ??= AudioRecorder());
    if (microphone == null) return _say('The microphone may not be used. Allow it for this app.', error: true);
    listening = true;
    _mic = microphone.listen(checker.feedPcm16, onError: (Object e) => _micFailed());
    _say('Listening…');
  }

  /// Closes the microphone; the last take is finished and graded.
  Future<void> stop() async {
    if (!listening) return;
    listening = false;
    await _mic?.cancel();
    _mic = null;
    await _recorder?.stop();
    await checker?.end();
    if (!state.done && !failed) _say('Stopped.');
  }

  void _micFailed() {
    stop();
    _say('The microphone stopped.', error: true);
  }

  void _onState(LiveState next) {
    state = next;
    if (next.error == 'mic-silent' && listening) {
      stop();
      return _say('The microphone is giving only silence. Check that it is not muted.', error: true);
    }
    if (next.done && listening) {
      stop();
      return _say('Complete.');
    }
    notifyListeners();
  }

  void _say(String text, {bool error = false}) {
    status = text;
    failed = error;
    notifyListeners();
  }

  @override
  void dispose() {
    _mic?.cancel();
    _states?.cancel();
    _recorder?.dispose();
    _tasmee?.close();
    super.dispose();
  }
}

class TasmeeExampleApp extends StatelessWidget {
  const TasmeeExampleApp({super.key, this.controller});

  /// For tests: a controller with its own way to load the engine.
  final PassageController? controller;

  @override
  Widget build(BuildContext context) {
    const seed = Color(0xFF7A5A12);
    return MaterialApp(
      title: 'Tasmee',
      theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: seed)),
      darkTheme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: seed, brightness: Brightness.dark)),
      home: PassageScreen(controller: controller),
    );
  }
}

class PassageScreen extends StatefulWidget {
  const PassageScreen({super.key, this.controller});

  final PassageController? controller;

  @override
  State<PassageScreen> createState() => _PassageScreenState();
}

class _PassageScreenState extends State<PassageScreen> {
  late final PassageController _controller = widget.controller ?? PassageController();
  final _sura = TextEditingController(text: '1');
  final _first = TextEditingController(text: '1');
  final _last = TextEditingController();

  @override
  void initState() {
    super.initState();
    _open();
  }

  @override
  void dispose() {
    if (widget.controller == null) _controller.dispose();
    _sura.dispose();
    _first.dispose();
    _last.dispose();
    super.dispose();
  }

  Future<void> _open() =>
      _controller.open(int.tryParse(_sura.text) ?? 1, first: int.tryParse(_first.text) ?? 1, last: int.tryParse(_last.text));

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: _controller,
      builder: (context, _) {
        final scheme = Theme.of(context).colorScheme;
        final state = _controller.state;
        return Scaffold(
          appBar: AppBar(title: const Text('Tasmee')),
          body: SafeArea(
            child: ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    _Number(label: 'Sura', controller: _sura, onSubmitted: _open),
                    _Number(label: 'From ayah', controller: _first, onSubmitted: _open),
                    _Number(label: 'To ayah', controller: _last, hint: 'end', onSubmitted: _open),
                    OutlinedButton(onPressed: _controller.listening ? null : _open, child: const Text('Open')),
                    FilledButton.icon(
                      onPressed: !_controller.ready || state.done
                          ? null
                          : (_controller.listening ? _controller.stop : _controller.start),
                      icon: Icon(_controller.listening ? Icons.stop : Icons.mic),
                      label: Text(_controller.listening ? 'Stop' : 'Start reciting'),
                    ),
                  ],
                ),
                const SizedBox(height: 16),
                Text(
                  _controller.status,
                  key: const Key('status'),
                  style: TextStyle(color: _controller.failed ? scheme.error : scheme.onSurfaceVariant),
                ),
                const SizedBox(height: 8),
                LinearProgressIndicator(
                  value: _controller.listening ? state.level : 0,
                  color: state.speech ? scheme.primary : scheme.outline,
                  semanticsLabel: 'Microphone level',
                ),
                const SizedBox(height: 16),
                for (final (index, ayah) in state.ayahs.indexed)
                  _AyahCard(ayah: ayah, current: index == state.currentAyah && !ayah.complete),
                const SizedBox(height: 16),
                Text(_controller.engine, style: Theme.of(context).textTheme.bodySmall),
              ],
            ),
          ),
        );
      },
    );
  }
}

class _Number extends StatelessWidget {
  const _Number({required this.label, required this.controller, required this.onSubmitted, this.hint});

  final String label;
  final String? hint;
  final TextEditingController controller;
  final VoidCallback onSubmitted;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: 110,
      child: TextField(
        controller: controller,
        keyboardType: TextInputType.number,
        inputFormatters: [FilteringTextInputFormatter.digitsOnly],
        decoration: InputDecoration(labelText: label, hintText: hint, border: const OutlineInputBorder(), isDense: true),
        onSubmitted: (_) => onSubmitted(),
      ),
    );
  }
}

class _AyahCard extends StatelessWidget {
  const _AyahCard({required this.ayah, required this.current});

  final Ayah ayah;
  final bool current;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Card(
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(12),
        side: BorderSide(color: current ? scheme.primary : scheme.outlineVariant),
      ),
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Directionality(
          textDirection: TextDirection.rtl,
          child: Wrap(
            spacing: 6,
            runSpacing: 8,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              for (final word in ayah.words) _WordChip(word: word),
              Text('${ayah.number}', style: Theme.of(context).textTheme.labelSmall),
            ],
          ),
        ),
      ),
    );
  }
}

class _WordChip extends StatelessWidget {
  const _WordChip({required this.word});

  final Word word;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final dark = scheme.brightness == Brightness.dark;
    // Green, amber and red, each with a background that keeps its text readable in both themes.
    final (Color ink, Color? fill) = switch (word.status) {
      WordStatus.pending => (scheme.onSurfaceVariant, null),
      WordStatus.current => (scheme.onSurface, null),
      WordStatus.correct => dark ? (const Color(0xFF7FD3A4), const Color(0xFF173224)) : (const Color(0xFF1F7A4D), const Color(0xFFE3F3E9)),
      WordStatus.harakat => dark ? (const Color(0xFFF0C35A), const Color(0xFF3A2D0C)) : (const Color(0xFF8A5A00), const Color(0xFFFDEFC8)),
      WordStatus.wrong => dark ? (const Color(0xFFF29A92), const Color(0xFF3D1A17)) : (const Color(0xFFA3261F), const Color(0xFFFBE1DD)),
    };
    final note = word.status == WordStatus.wrong ? word.heard : word.reason?.name ?? '';
    return Semantics(
      label: '${word.expected}: ${word.status.name}${note.isEmpty ? '' : ', $note'}',
      excludeSemantics: true,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
        decoration: BoxDecoration(
          color: fill,
          borderRadius: BorderRadius.circular(8),
          border: word.status == WordStatus.current ? Border.all(color: scheme.primary, width: 2) : null,
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(word.expected, style: TextStyle(fontSize: 26, height: 1.8, color: ink)),
            if (note.isNotEmpty) ...[
              const SizedBox(width: 6),
              Text(note, style: TextStyle(fontSize: 12, color: ink)),
            ],
          ],
        ),
      ),
    );
  }
}
