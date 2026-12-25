"""Tasmee from Python: hear a Quran recitation and mark its mistakes, word by word.

    import tasmee

    for ayah in tasmee.check("recitation.wav", sura=1):
        for word in ayah.words:
            print(ayah.number, word.index + 1, word.expected, word.status, word.reason, word.heard)

Audio is 16 kHz mono: a WAV file of 16-bit samples, raw PCM16 bytes, or floats in -1..1
(a list, an array.array, a NumPy array). The engine is the library's C code, called through
ctypes; the model and the span table come with the package.
"""
import array
import ctypes
import importlib.machinery
import os
import wave
from ctypes import POINTER, Structure, c_bool, c_char_p, c_float, c_int, c_int16, c_size_t, c_uint32, c_void_p
from dataclasses import dataclass, field
from typing import Callable, List, Optional

__all__ = ["Model", "Recognizer", "Checker", "Ayah", "Word", "Event", "check", "transcribe", "readable",
           "__version__"]

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.normpath(os.path.join(_HERE, "..", ".."))
RATE = 16000
CHUNK = RATE // 10        # the engine counts its rules in 100 ms chunks, as a microphone delivers them
SETTLE_CHUNKS = 4         # a partial that stays unchanged this long has its tail judged (the apps: 350 ms)
# A whole recording is given a second of silence first: one cut right at the first sound gives
# the voice gate no room noise to measure (a microphone always does), and it hears the opening as quiet.
LEAD_SECONDS = 1


def _version():
    try:
        from ._version import version
        return version
    except ImportError:   # a checkout: the version the Android build gives the library
        import re
        with open(os.path.join(_REPO, "android", "tasmee", "build.gradle.kts")) as f:
            return re.search(r'"VERSION"\)\.orElse\("([^"]*)"\)', f.read()).group(1)


__version__ = _version()


def _data(name, *repo_path):
    """A file the package carries, or in a checkout the repository's own copy."""
    for path in (os.path.join(_HERE, "data", name), os.path.join(_REPO, *repo_path, name)):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(name + " is missing from the tasmee package")


# ---- the C library ----------------------------------------------------------------------------

_cp_p = POINTER(c_uint32)


class _Buf(Structure):
    _fields_ = [("p", _cp_p), ("n", c_int), ("cap", c_int)]


class _Event(Structure):
    _fields_ = [("kind", c_int), ("text", _cp_p), ("n", c_int), ("level", c_float), ("speech", c_bool),
                ("reason", c_char_p)]


class _Span(Structure):
    _fields_ = [("phonemes", _cp_p), ("n", c_int), ("cuts", POINTER(c_int)), ("n_cuts", c_int)]


class _Word(Structure):
    _fields_ = [("status", c_int), ("reason", c_int), ("excluded", c_bool), ("ta_end", c_bool),
                ("spoken", _cp_p), ("spoken_len", c_int)]


class _Ayah(Structure):
    _fields_ = [("number", c_int), ("complete", c_bool), ("words", POINTER(_Word)), ("n_words", c_int)]


class _Session(Structure):
    _fields_ = [("ayahs", POINTER(_Ayah)), ("n", c_int)]


_session_p = POINTER(_Session)


def _open_library():
    names = ["_native" + s for s in importlib.machinery.EXTENSION_SUFFIXES]
    paths = [os.environ.get("TASMEE_LIBRARY", "")] + [os.path.join(_HERE, n) for n in names]
    for path in paths:
        if path and os.path.exists(path):
            return ctypes.CDLL(path)
    raise ImportError("the tasmee C library is not built: pip install the package, or run "
                      "`python setup.py build_ext --inplace` in the repository")


_lib = _open_library()


def _sig(name, restype, *argtypes):
    f = getattr(_lib, name)
    f.restype, f.argtypes = restype, list(argtypes)


_sig("tsm_model_load", c_void_p, c_char_p, POINTER(c_char_p))
_sig("tsm_model_free", None, c_void_p)
_sig("tsm_engine_new", c_void_p, c_void_p)
_sig("tsm_engine_free", None, c_void_p)
_sig("tsm_engine_feed", None, c_void_p, POINTER(c_float), c_size_t)
_sig("tsm_engine_end", None, c_void_p)
_sig("tsm_engine_reset_ayah", None, c_void_p)
_sig("tsm_engine_poll", c_bool, c_void_p, POINTER(_Event))
_sig("tsm_policy_pcm16_to_float", None, POINTER(c_int16), c_int, POINTER(c_float))
_sig("tsm_table_parse", c_void_p, c_char_p, c_size_t)
_sig("tsm_table_get", c_bool, c_void_p, c_int, c_int, POINTER(_Span))
_sig("tsm_text_readable", None, _cp_p, c_int, POINTER(_Buf))
_sig("tsm_text_ends_in_ta_marbuta", c_bool, _cp_p, c_int)
_sig("tsm_buf_free", None, POINTER(_Buf))
_sig("tsm_session_of", _session_p, c_void_p, c_void_p, c_int, c_int, c_int)
_sig("tsm_session_copy", _session_p, _session_p)
_sig("tsm_session_free", None, _session_p)
_sig("tsm_session_all_complete", c_bool, _session_p)
_sig("tsm_session_current_ayah_index", c_int, _session_p)
_sig("tsm_lane_new", c_void_p, c_void_p, c_void_p)
_sig("tsm_lane_free", None, c_void_p)
_sig("tsm_lane_reset", None, c_void_p)
_sig("tsm_lane_judge", c_int, c_void_p, _session_p, c_int, _cp_p, c_int, c_bool, c_bool)
_TABLE_SPANS = ctypes.cast(_lib.tsm_table_spans, c_void_p)   # a tsm_spans_fn; its ctx is the table

_GRADED = 2                                                  # TSM_OUTCOME_GRADED
_STATUS = ("pending", "current", "correct", "harakat", "wrong")
_REASON = (None, "vowel", "madd", "ghunnah", "qalqalah")
_KIND = ("partial", "final", "level", "error")


def _cps(text):
    """str -> (code points for C, count)."""
    return (c_uint32 * max(len(text), 1))(*map(ord, text)), len(text)


def _str(p, n):
    return "".join(map(chr, p[:n])) if n > 0 else ""


def readable(phonemes: str) -> str:
    """The phoneme script (what the model writes, and the span table) as Arabic a reciter can read."""
    buf = _Buf()
    _lib.tsm_text_readable(*_cps(phonemes), ctypes.byref(buf))
    try:
        return _str(buf.p, buf.n)
    finally:
        _lib.tsm_buf_free(ctypes.byref(buf))


_table_handle = None


def _table():
    """The span table: every ayah's phonemes and where each word ends. Parsed once, kept."""
    global _table_handle
    if _table_handle is None:
        with open(_data("word_spans.json", "Sources", "TasmeeEngine", "Resources", "tasmee"), "rb") as f:
            json = f.read()
        _table_handle = _lib.tsm_table_parse(json, len(json))
        if not _table_handle:
            raise ValueError("word_spans.json is damaged")
    return _table_handle


def _span(sura, ayah):
    s = _Span()
    if not _lib.tsm_table_get(_table(), sura, ayah, ctypes.byref(s)):
        return None
    return _str(s.phonemes, s.n), list(s.cuts[:s.n_cuts])


# ---- audio ------------------------------------------------------------------------------------

def _pcm16(data) -> array.array:
    ints = array.array("h")
    ints.frombytes(bytes(data))
    out = array.array("f", bytes(4 * len(ints)))
    if ints:
        _lib.tsm_policy_pcm16_to_float(ctypes.cast(ints.buffer_info()[0], POINTER(c_int16)), len(ints),
                                       ctypes.cast(out.buffer_info()[0], POINTER(c_float)))
    return out


def _read_wav(path) -> array.array:
    with wave.open(os.fspath(path), "rb") as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16 kHz mono 16-bit WAV, got {w.getframerate()} Hz, "
                             f"{w.getnchannels()} channel(s), {8 * w.getsampwidth()}-bit "
                             f"(ffmpeg -i in -ar 16000 -ac 1 -c:a pcm_s16le out.wav)")
        return _pcm16(w.readframes(w.getnframes()))


def _floats(audio) -> array.array:
    """Any audio the API takes, as float32 samples."""
    if isinstance(audio, (str, os.PathLike)):
        return _read_wav(audio)
    if isinstance(audio, (bytes, bytearray)):
        return _pcm16(audio)
    if hasattr(audio, "astype"):                       # NumPy, without importing it
        if str(audio.dtype) == "int16":
            return _pcm16(audio.tobytes())
        audio = audio.astype("float32").tobytes()
        out = array.array("f")
        out.frombytes(audio)
        return out
    if isinstance(audio, array.array) and audio.typecode == "h":
        return _pcm16(audio.tobytes())
    return array.array("f", audio)


# ---- the model and the recognizer -------------------------------------------------------------

class Model:
    """The recognizer's weights (model.tsm). Load once; any number of recognizers can share it."""

    def __init__(self, path: Optional[str] = None):
        path = path or _data("model.tsm", "Sources", "TasmeeEngine", "Model", "tasmee")
        error = c_char_p()
        self._p = _lib.tsm_model_load(os.fsencode(path), ctypes.byref(error))
        if not self._p:
            raise ValueError(f"{path}: {error.value.decode() if error.value else 'cannot load the model'}")

    def __del__(self):
        if getattr(self, "_p", None):
            _lib.tsm_model_free(self._p)
            self._p = None


_default_model = None


def _model(model):
    global _default_model
    if model is not None:
        return model
    if _default_model is None:
        _default_model = Model()
    return _default_model


@dataclass
class Event:
    kind: str             # "partial", "final", "level" or "error"
    text: str = ""        # partial: the open take so far; final: a finished take (phoneme script)
    level: float = 0.0    # level: 0..1
    speech: bool = False  # level: whether the gate hears a voice
    reason: str = ""      # error: "mic-silent" or "engine-crashed"


class Recognizer:
    """The model and its take rules over a stream of audio. A take opens on the first audio and
    ends after about a second of quiet once the model has stopped writing; its text then
    arrives as a final. While it is open every change arrives as a cumulative partial."""

    def __init__(self, model: Optional[Model] = None):
        self._model = _model(model)                    # outlives the engine
        self._p = _lib.tsm_engine_new(self._model._p)
        if not self._p:
            raise MemoryError("tsm_engine_new")
        self._left = array.array("f")

    def __del__(self):
        if getattr(self, "_p", None):
            _lib.tsm_engine_free(self._p)
            self._p = None

    def feed(self, audio) -> List[Event]:
        """Any amount of audio; the engine is given it 100 ms at a time."""
        return [e for _ in self._chunks(audio) for e in self._poll()]

    def end(self) -> List[Event]:
        """The audio is over: the open take, if any, is finished as a final."""
        if self._left:
            self._feed(self._left, 0, len(self._left))
            self._left = array.array("f")
        events = self._poll()
        _lib.tsm_engine_end(self._p)
        return events + self._poll()

    def reset_ayah(self):
        """The reciter moved on to the next ayah: the take is cut at its next pause."""
        _lib.tsm_engine_reset_ayah(self._p)

    def _chunks(self, audio):
        """Feeds every whole chunk of the audio held so far, yielding after each."""
        samples = self._left + _floats(audio)
        self._left = array.array("f")      # all of it is in `samples` now: end() must not feed it again
        at = 0
        while len(samples) - at >= CHUNK:
            self._feed(samples, at, CHUNK)
            at += CHUNK
            yield
        self._left = samples[at:]

    def _feed(self, samples, at, n):
        base = samples.buffer_info()[0] + at * samples.itemsize
        _lib.tsm_engine_feed(self._p, ctypes.cast(base, POINTER(c_float)), n)

    def _poll(self) -> List[Event]:
        out, ev = [], _Event()
        while _lib.tsm_engine_poll(self._p, ctypes.byref(ev)):
            kind = _KIND[ev.kind]
            if kind == "error" and ev.reason == b"engine-crashed":
                raise MemoryError("the Tasmee engine ran out of memory")
            out.append(Event(kind, _str(ev.text, ev.n) if kind in ("partial", "final") else "", ev.level,
                             ev.speech, ev.reason.decode() if kind == "error" and ev.reason else ""))
        return out


def _lead():
    return array.array("f", bytes(4 * RATE * LEAD_SECONDS))


def transcribe(audio, model: Optional[Model] = None) -> List[str]:
    """Every take heard in a whole recording, in the phoneme script (readable() turns one into Arabic)."""
    r = Recognizer(model)
    events = r.feed(_lead()) + r.feed(audio) + r.end()
    # A final that began in quiet starts with the engine's sign of it (TSM_HEAD_HEARD): word to the grader, not text.
    return [e.text.removeprefix("\u06df") for e in events if e.kind == "final"]


# ---- grading ----------------------------------------------------------------------------------

@dataclass
class Word:
    index: int            # 0-based within its ayah, one per word of the mushaf
    expected: str         # the word as the span table writes it, readable Arabic
    status: str           # "pending", "current", "correct", "harakat" or "wrong"
    reason: Optional[str] = None   # of a "harakat" word: "vowel", "madd", "ghunnah" or "qalqalah"
    heard: str = ""       # what was heard instead, readable Arabic (empty when the letters match)
    excluded: bool = False


@dataclass
class Ayah:
    number: int
    complete: bool
    words: List[Word] = field(default_factory=list)


class Checker:
    """A recitation of ayat first..last of a sura, graded as it is heard: the apps' TasmeeChecker.

    Feed audio as it arrives (feed) and finish with end(); ayahs is the session as it stands,
    done is true once every ayah is complete. hear() grades a transcript in the phoneme script
    instead of audio. `text(ayah, word_index)` may give a word's mushaf text: the grader reads
    it only to know that an ayah's last word ends in a ta marbuta, which is stopped on with a ha.
    """

    def __init__(self, sura: int, first: int = 1, last: Optional[int] = None, model: Optional[Model] = None,
                 text: Optional[Callable[[int, int], str]] = None):
        last = last if last is not None else self._last_ayah(sura, first)
        self.sura = sura
        self._committed = _lib.tsm_session_of(_TABLE_SPANS, _table(), sura, first, last)
        if not self._committed or self._committed.contents.n == 0:
            raise ValueError(f"no ayat {sura}:{first}-{last} in the span table")
        session = self._committed.contents
        self._expected = {}
        for a in range(session.n):
            ayah = session.ayahs[a]
            phonemes, cuts = _span(sura, ayah.number)
            self._expected[ayah.number] = [readable(phonemes[a0:a1]) for a0, a1 in zip([0] + cuts, cuts)]
            if text and ayah.n_words:
                mushaf = text(ayah.number, ayah.n_words - 1)
                ayah.words[ayah.n_words - 1].ta_end = _lib.tsm_text_ends_in_ta_marbuta(*_cps(mushaf))
        self._lane = _lib.tsm_lane_new(_TABLE_SPANS, _table())
        self._model = model
        self._recognizer = None
        self._shown = self._snapshot(self._committed)
        self._last_reset = 0
        self._pending = ""
        self._settle = -1
        self.done = False
        self._finish = None      # a session a partial completed, while the take's final is to come
        self._ending = False     # the recognizer is being ended: no take is left to finish
        self.error = ""          # "mic-silent": ten seconds of near-silence from the start

    @staticmethod
    def _last_ayah(sura, first):
        last = first
        while _span(sura, last + 1):
            last += 1
        return last

    def __del__(self):
        if getattr(self, "_lane", None):
            _lib.tsm_lane_free(self._lane)
            self._lane = None
        for name in ("_committed", "_finish"):
            if getattr(self, name, None):
                _lib.tsm_session_free(getattr(self, name))
                setattr(self, name, None)

    @property
    def ayahs(self) -> List[Ayah]:
        return self._shown

    def feed(self, audio) -> List[Ayah]:
        if self.done:              # nothing is listening any more: the audio would only queue up
            return self._shown
        if self._recognizer is None:
            self._recognizer = Recognizer(self._model)
            _lib.tsm_lane_reset(self._lane)
        r = self._recognizer
        for _ in r._chunks(audio):
            if self.done:
                break
            self._events(r._poll())
        return self._shown

    def end(self) -> List[Ayah]:
        if self._recognizer is not None and not self.done:
            self._ending = True
            self._events(self._recognizer.end())
        return self._shown

    def hear(self, phonemes: str, final: bool = True) -> List[Ayah]:
        """Grade a transcript (a partial or a final) as the audio's text would be graded."""
        self._judge(phonemes, final, final)
        return self._shown

    def _events(self, events):
        reset = False
        for e in events:
            if e.kind == "partial":
                self._pending = e.text
                reset |= self._judge(e.text, False, False)
                self._settle = SETTLE_CHUNKS if e.text.strip() else -1
            elif e.kind == "final":
                self._settle = -1
                self._pending = ""
                reset |= self._judge(e.text, True, True)
            elif e.kind == "error":
                self.error = e.reason
        if self._settle == 0 and self._pending:
            reset |= self._judge(self._pending, False, True)
        if self._settle >= 0:
            self._settle -= 1
        if self._finish:
            # A partial completed the session. A madd or ghunnah is measured in finals only, so
            # the open take is finished and its final judged, from the last committed session,
            # before the session is done; the partial's verdicts stand if the final grades nothing.
            complete, self._finish = self._finish, None
            shown = self._shown
            self._ending = True
            self._events(self._recognizer.end())
            if self.done:
                _lib.tsm_session_free(complete)
            else:
                _lib.tsm_session_free(self._committed)
                self._committed, self._shown, self.done = complete, shown, True
        elif reset and not self.done:
            self._recognizer.reset_ayah()

    def _judge(self, text, final, tail) -> bool:
        """Returns whether the reciter reached a new ayah (the recognizer's take is then cut)."""
        if self.done:
            return False
        s = _lib.tsm_session_copy(self._committed)
        cps, n = _cps(text)
        if _lib.tsm_lane_judge(self._lane, s, self.sura, cps, n, final, tail) != _GRADED:
            _lib.tsm_session_free(s)
            return False
        self._shown = self._snapshot(s)
        current = _lib.tsm_session_current_ayah_index(s)
        complete = _lib.tsm_session_all_complete(s)
        if complete and not final and self._recognizer is not None and not self._ending:
            if self._finish:
                _lib.tsm_session_free(self._finish)
            self._finish = s
        elif final or complete:
            _lib.tsm_session_free(self._committed)
            self._committed = s
            self.done = complete
        else:
            _lib.tsm_session_free(s)
        # For an ayah the reciter is about to begin: one they are already inside (the lane wrote
        # off the ayah before it) has no pause coming, and the cut would fall inside a word.
        if current > self._last_reset and self._shown[current].words[0].status in ("pending", "current"):
            self._last_reset = current
            return True
        return False

    def _snapshot(self, s) -> List[Ayah]:
        out = []
        for a in range(s.contents.n):
            ayah = s.contents.ayahs[a]
            expected = self._expected[ayah.number]
            words = []
            for i in range(ayah.n_words):
                w = ayah.words[i]
                words.append(Word(i, expected[i], _STATUS[w.status], _REASON[w.reason] if w.status == 3 else None,
                                  _str(w.spoken, w.spoken_len), w.excluded))
            out.append(Ayah(ayah.number, ayah.complete, words))
        return out


def check(audio, sura: int, first: int = 1, last: Optional[int] = None, model: Optional[Model] = None,
          text: Optional[Callable[[int, int], str]] = None) -> List[Ayah]:
    """Grade a whole recording of ayat first..last (default: to the end of the sura). For audio
    as it arrives, from a microphone say, use a Checker."""
    c = Checker(sura, first, last, model, text)
    c.feed(_lead())
    c.feed(audio)
    return c.end()
