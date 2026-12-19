// The example screen over the real engine (built by package:tasmee's hook), with the
// repository's own model and span table in place of the app's assets.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:tasmee/tasmee.dart';

import 'package:tasmee_example/main.dart';

const _repo = '../../..';

/// The engine works in an isolate, in real time, and a widget test's clock is not real: give
/// it real time in slices, and the widgets a frame after each, until [done].
Future<void> settle(WidgetTester tester, bool Function() done) async {
  for (var i = 0; i < 1500 && !done(); i++) {
    await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 20)));
    await tester.pump();
  }
  expect(done(), isTrue, reason: 'the engine did not answer');
  await tester.pump();          // what the last slice changed, drawn
}

void main() {
  testWidgets('opens a passage, grades a transcript and shows it', (tester) async {
    final spans = File('$_repo/Sources/TasmeeEngine/Resources/tasmee/word_spans.json').readAsBytesSync();
    final model = File('$_repo/Sources/TasmeeEngine/Model/tasmee/model.tsm').readAsBytesSync();
    final controller = PassageController(load: () => LiveTasmee.start(spans: spans, model: model));
    await tester.pumpWidget(TasmeeExampleApp(controller: controller));
    expect(find.text('Loading the engine…'), findsOneWidget);

    await settle(tester, () => controller.ready || controller.failed);
    expect(controller.failed, isFalse, reason: controller.status);
    expect(find.text('Ready.'), findsOneWidget);
    expect(find.text('بِسمِ'), findsOneWidget);
    expect(controller.engine, startsWith('Engine '));
    expect(controller.state.ayahs, hasLength(7));

    // The whole sura as a transcript, with one madd held short.
    final table = jsonDecode(utf8.decode(spans)) as Map<String, dynamic>;
    final said = [for (var a = 1; a <= 7; a++) (table['1:$a'] as Map<String, dynamic>)['p'] as String].join();
    unawaited(controller.checker!.hear(said.replaceFirst('ضضَاااااال', 'ضضَااال')));
    await settle(tester, () => controller.state.done);
    expect(find.byIcon(Icons.mic), findsOneWidget);
    // The short madd is in the last ayah, further down the list than the window is tall.
    final list = find.descendant(of: find.byType(ListView), matching: find.byType(Scrollable)).first;
    await tester.scrollUntilVisible(find.text('madd'), 200, scrollable: list);
    expect(find.text('madd'), findsOneWidget);

    unawaited(controller.open(115));
    await settle(tester, () => controller.failed);
    expect(controller.status, 'No such ayat in sura 115.');
    expect(controller.ready, isFalse);

    await tester.pumpWidget(const SizedBox());
    // Stopping the engine waits for its isolate: in real time too.
    await tester.runAsync(() async => controller.dispose());
  });
}
