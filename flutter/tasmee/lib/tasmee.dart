/// Tasmee (التسميع): hear a Quran recitation and mark its mistakes word by word, offline.
///
/// ```dart
/// final tasmee = await Tasmee.load(model: modelBytes, spans: spansBytes);
/// final checker = tasmee.checker(1);                  // al-Fatiha, every ayah
/// if (checker.feedPcm16(chunk)) show(checker.ayahs);  // 16 kHz mono, as it arrives
/// checker.end();
/// ```
///
/// In an app use [LiveTasmee], which does the same work off the UI thread.
library;

export 'src/api.dart';
export 'src/live.dart';
export 'src/types.dart';
