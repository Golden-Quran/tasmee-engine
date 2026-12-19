// What the tests on every platform share: the made-up voice and the span table as JSON.
import 'dart:convert';
import 'dart:typed_data';

/// c/tests/test_engine.c's made-up voice: integer arithmetic only, so the samples are the
/// same everywhere. Not a recitation, only something the engine hears.
Float32List voice(int n) {
  final pcm = Float32List(n);
  var lcg = 12345;
  for (var i = 0; i < n; i++) {
    final t = i % 48000;
    var v = 0;
    if (t < 32000) {
      final pitch = 90 + (i ~/ 4000 % 7) * 11;
      for (var h = 1; h <= 5; h++) {
        final phase = i * h % pitch;
        final tri = phase * 2 < pitch ? phase * 4 - pitch : 3 * pitch - phase * 4;
        v += (tri * 6000 / (pitch * h)).truncate();
      }
      final env = t % 4000 < 400 ? t % 4000 : 400;
      v = (v * env / 400).truncate();
    }
    lcg = (lcg * 1664525 + 1013904223) & 0xFFFFFFFF;
    v += (lcg >> 24) - 128;
    pcm[i] = v / 32768;
  }
  return pcm;
}

/// The table's phonemes of ayat [from]..[to], one after another.
String passage(Uint8List spans, int sura, int from, int to) {
  final table = jsonDecode(utf8.decode(spans)) as Map<String, dynamic>;
  return [for (var a = from; a <= to; a++) (table['$sura:$a'] as Map<String, dynamic>)['p'] as String].join();
}

Map<String, dynamic> span(Uint8List spans, int sura, int ayah) =>
    (jsonDecode(utf8.decode(spans)) as Map<String, dynamic>)['$sura:$ayah'] as Map<String, dynamic>;
