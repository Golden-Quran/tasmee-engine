/// What the engine reports: plain values, the same on every platform.
library;

/// Where a word of the passage stands.
enum WordStatus {
  /// Not reached yet.
  pending,

  /// The word the reciter is on.
  current,

  /// Said as written.
  correct,

  /// The letters are right; a vowel, a madd, a ghunnah or a qalqalah is not ([Word.reason]).
  harakat,

  /// Another word was said ([Word.heard]), or it was skipped.
  wrong,
}

/// Why a word is [WordStatus.harakat]. The first that holds.
enum MistakeReason {
  /// A wrong short vowel.
  vowel,

  /// A madd not said, or a muttasil or lazim madd cut short.
  madd,

  /// A doubled noon or meem, or a hidden noon (ikhfa), said with no ghunnah.
  ghunnah,

  /// A stop on ق ط ب ج or د said with no qalqalah.
  qalqalah;

  /// The reason for the C library's number (TSM_REASON_*); null for none, and for one a
  /// newer engine added that this package does not know.
  static MistakeReason? of(int code) => code > 0 && code <= values.length ? values[code - 1] : null;
}

/// One word of the mushaf and its verdict.
final class Word {
  /// 0-based within its ayah.
  final int index;

  /// The word as the span table writes it, readable Arabic.
  final String expected;
  final WordStatus status;

  /// Of a [WordStatus.harakat] word; null for every other.
  final MistakeReason? reason;

  /// What was heard instead, readable Arabic; empty when the letters match.
  final String heard;

  /// Before where the session started, mid-ayah.
  final bool excluded;

  const Word({
    required this.index,
    required this.expected,
    required this.status,
    this.reason,
    this.heard = '',
    this.excluded = false,
  });

  @override
  bool operator ==(Object other) =>
      other is Word &&
      other.index == index &&
      other.expected == expected &&
      other.status == status &&
      other.reason == reason &&
      other.heard == heard &&
      other.excluded == excluded;

  @override
  int get hashCode => Object.hash(index, expected, status, reason, heard, excluded);

  @override
  String toString() =>
      'Word($index $expected ${status.name}${reason == null ? '' : ' ${reason!.name}'}${heard.isEmpty ? '' : ' heard $heard'})';
}

/// One ayah of the passage.
final class Ayah {
  final int number;
  final bool complete;
  final List<Word> words;

  const Ayah({required this.number, required this.complete, required this.words});

  @override
  bool operator ==(Object other) {
    if (other is! Ayah || other.number != number || other.complete != complete || other.words.length != words.length) {
      return false;
    }
    for (var i = 0; i < words.length; i++) {
      if (other.words[i] != words[i]) return false;
    }
    return true;
  }

  @override
  int get hashCode => Object.hash(number, complete, Object.hashAll(words));

  @override
  String toString() => 'Ayah($number${complete ? ' complete' : ''} $words)';
}

/// What a [Recognizer] reports as it hears.
sealed class RecognizerEvent {
  const RecognizerEvent();
}

/// The open take so far, in the phoneme script. Cumulative: each replaces the last.
final class PartialEvent extends RecognizerEvent {
  final String text;
  const PartialEvent(this.text);

  @override
  String toString() => 'partial: $text';
}

/// A finished take, or the part an ayah reset cut off.
final class FinalEvent extends RecognizerEvent {
  final String text;
  const FinalEvent(this.text);

  @override
  String toString() => 'final: $text';
}

/// For a meter: 0..1, and whether the gate hears a voice.
final class LevelEvent extends RecognizerEvent {
  final double level;
  final bool speech;
  const LevelEvent(this.level, this.speech);

  @override
  String toString() => 'level: ${level.toStringAsFixed(2)}${speech ? ' speech' : ''}';
}

/// "mic-silent" (ten seconds of near-silence from the start: a capture problem) or
/// "engine-crashed" (out of memory).
final class ErrorEvent extends RecognizerEvent {
  final String reason;
  const ErrorEvent(this.reason);

  @override
  String toString() => 'error: $reason';
}

enum LocateKind {
  /// The recitation begins at [LocateResult.word] of [LocateResult.sura]:[LocateResult.ayah].
  found,

  /// Not enough heard yet; ask again with more.
  listening,

  /// It fits closely in more than one place.
  ambiguous,

  /// As much has been heard as is ever searched.
  gaveUp,
}

/// Where in the mushaf a recitation is.
final class LocateResult {
  final LocateKind kind;

  /// [LocateKind.found] only; 0 otherwise. [word] is 0-based, and [heardStart] is the index in
  /// the whitespace-free heard text at which the recitation begins.
  final int sura, ayah, word, heardStart;

  const LocateResult(this.kind, {this.sura = 0, this.ayah = 0, this.word = 0, this.heardStart = 0});

  @override
  String toString() => kind == LocateKind.found ? 'found $sura:$ayah word $word' : kind.name;
}

/// The engine refused something: a damaged model or table, ayat that do not exist, a platform
/// it cannot run on.
final class TasmeeException implements Exception {
  final String message;
  const TasmeeException(this.message);

  @override
  String toString() => 'TasmeeException: $message';
}
