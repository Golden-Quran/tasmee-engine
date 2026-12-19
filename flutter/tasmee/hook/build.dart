// Builds the C engine (../../c) into this package's native library, for whichever platform
// the app is being built for. Dart and Flutter run this themselves.
import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:hooks/hooks.dart';
import 'package:logging/logging.dart';
import 'package:native_toolchain_c/native_toolchain_c.dart';

void main(List<String> args) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) return;
    final engine = Directory.fromUri(input.packageRoot.resolve('../../c/src/'));
    if (!engine.existsSync()) {
      throw StateError('${engine.path} is missing: package:tasmee builds the C engine of the '
          'tasmee-engine repository, so depend on it by git (path: flutter/tasmee) or by path.');
    }
    final sources = [
      for (final file in engine.listSync().whereType<File>())
        if (file.path.endsWith('.c')) '../../c/src/${file.uri.pathSegments.last}',
    ]..sort();
    final windows = input.config.code.targetOS == OS.windows;
    final builder = CBuilder.library(
      name: 'tasmee',
      assetName: 'src/native/bindings.dart',
      sources: sources,
      includes: ['../../c/include', '../../c/src'],
      std: 'c11',
      defines: {
        '_DEFAULT_SOURCE': null,
        // The public functions are exported and everything else stays inside (tasmee.h).
        'TSM_SHARED': null,
        'TSM_BUILD': null,
        if (windows) '_CRT_SECURE_NO_WARNINGS': null,
      },
      // As c/CMakeLists.txt builds it: no fused multiply-add the code did not ask for. The
      // engine's results are pinned bit for bit (c/tests/test_engine.c).
      flags: windows ? ['/fp:precise', '/utf-8'] : ['-ffp-contract=off', '-fvisibility=hidden'],
      libraries: [if (!windows) 'm'],
    );
    await builder.run(
      input: input,
      output: output,
      logger: Logger('')
        ..level = Level.WARNING
        ..onRecord.listen((record) => stderr.writeln(record.message)),
    );
  });
}
