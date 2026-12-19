// The functions of c/include/tasmee.h this package calls, and the structures it reads. The
// library itself is built by hook/build.dart, which names this file as the asset to bind to.
// ignore_for_file: non_constant_identifier_names
import 'dart:ffi';

import 'package:ffi/ffi.dart';

typedef Cps = Pointer<Uint32>; // tsm_cp *: Unicode code points

final class TsmBuf extends Struct {
  external Cps p;
  @Int()
  external int n;
  @Int()
  external int cap;
}

final class TsmEvent extends Struct {
  @Int()
  external int kind; // 0 partial, 1 final, 2 level, 3 error
  external Cps text;
  @Int()
  external int n;
  @Float()
  external double level;
  @Bool()
  external bool speech;
  external Pointer<Utf8> reason;
}

final class TsmWord extends Struct {
  @Int()
  external int status;
  @Int()
  external int reason;
  @Bool()
  external bool excluded;
  @Bool()
  external bool taEnd;
  external Cps spoken;
  @Int()
  external int spokenLen;
}

final class TsmAyah extends Struct {
  @Int()
  external int number;
  @Bool()
  external bool complete;
  external Pointer<TsmWord> words;
  @Int()
  external int nWords;
}

final class TsmSession extends Struct {
  external Pointer<TsmAyah> ayahs;
  @Int()
  external int n;
}

final class TsmLocateResult extends Struct {
  @Int()
  external int kind; // 0 found, 1 listening, 2 ambiguous, 3 gave up
  @Int()
  external int sura;
  @Int()
  external int ayah;
  @Int()
  external int word;
  @Int()
  external int heardStart;
}

typedef Handle = Pointer<Void>;
typedef FreeFunction = NativeFunction<Void Function(Handle)>;

@Native<Pointer<Utf8> Function()>()
external Pointer<Utf8> tsm_version();

@Native<Pointer<Utf8> Function()>()
external Pointer<Utf8> tsm_kernels();

@Native<Void Function(Pointer<TsmBuf>)>()
external void tsm_buf_free(Pointer<TsmBuf> buf);

@Native<Void Function(Cps, Int, Pointer<TsmBuf>)>()
external void tsm_text_readable(Cps phonemes, int n, Pointer<TsmBuf> out);

@Native<Handle Function(Pointer<Void>, Size, Int, Pointer<Pointer<Utf8>>)>()
external Handle tsm_model_from_memory(Pointer<Void> data, int bytes, int copy, Pointer<Pointer<Utf8>> error);

@Native<Handle Function(Pointer<Utf8>, Pointer<Pointer<Utf8>>)>()
external Handle tsm_model_load(Pointer<Utf8> path, Pointer<Pointer<Utf8>> error);

@Native<Void Function(Handle)>()
external void tsm_model_free(Handle model);

@Native<Handle Function(Pointer<Utf8>, Size)>()
external Handle tsm_table_parse(Pointer<Utf8> json, int bytes);

@Native<Void Function(Handle)>()
external void tsm_table_free(Handle table);

@Native<Int Function(Handle)>()
external int tsm_table_size(Handle table);

@Native<Handle Function(Handle)>()
external Handle tsm_engine_new(Handle model);

@Native<Void Function(Handle)>()
external void tsm_engine_free(Handle engine);

@Native<Void Function(Handle, Pointer<Float>, Size)>()
external void tsm_engine_feed(Handle engine, Pointer<Float> samples, int n);

@Native<Void Function(Handle)>()
external void tsm_engine_end(Handle engine);

@Native<Void Function(Handle)>()
external void tsm_engine_reset_ayah(Handle engine);

@Native<Bool Function(Handle, Pointer<TsmEvent>)>()
external bool tsm_engine_poll(Handle engine, Pointer<TsmEvent> out);

@Native<Handle Function(Handle, Handle, Int, Int, Int)>()
external Handle tsm_checker_new(Handle model, Handle table, int sura, int first, int last);

@Native<Void Function(Handle)>()
external void tsm_checker_free(Handle checker);

@Native<Void Function(Handle, Int, Cps, Int)>()
external void tsm_checker_set_last_word(Handle checker, int ayahIndex, Cps mushafText, int n);

@Native<Bool Function(Handle, Pointer<Float>, Size)>()
external bool tsm_checker_feed(Handle checker, Pointer<Float> samples, int n);

@Native<Bool Function(Handle, Pointer<Int16>, Size)>()
external bool tsm_checker_feed_pcm16(Handle checker, Pointer<Int16> samples, int n);

@Native<Bool Function(Handle)>()
external bool tsm_checker_end(Handle checker);

@Native<Bool Function(Handle, Cps, Int, Bool)>()
external bool tsm_checker_hear(Handle checker, Cps phonemes, int n, bool isFinal);

@Native<Pointer<TsmSession> Function(Handle)>()
external Pointer<TsmSession> tsm_checker_session(Handle checker);

@Native<Bool Function(Handle)>()
external bool tsm_checker_done(Handle checker);

@Native<Int Function(Handle)>()
external int tsm_checker_current_ayah(Handle checker);

@Native<Pointer<Utf8> Function(Handle)>()
external Pointer<Utf8> tsm_checker_error(Handle checker);

@Native<Float Function(Handle, Pointer<Bool>)>()
external double tsm_checker_level(Handle checker, Pointer<Bool> speech);

@Native<Cps Function(Handle, Int, Int, Pointer<Int>)>()
external Cps tsm_checker_expected(Handle checker, int ayahIndex, int wordIndex, Pointer<Int> n);

@Native<Handle Function(Handle)>()
external Handle tsm_locator_from_table(Handle table);

@Native<Void Function(Handle)>()
external void tsm_locator_free(Handle locator);

@Native<TsmLocateResult Function(Handle, Cps, Int)>()
external TsmLocateResult tsm_locator_locate(Handle locator, Cps heard, int n);
