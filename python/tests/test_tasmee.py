"""python -m unittest discover -s python/tests   (with the package installed: pip install .)"""
import array
import os
import tempfile
import unittest
import wave

import tasmee

REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH = os.path.join(REPO, "tools", "data", "bench")      # tools/fetch_bench.sh


def table(sura, ayah):
    return tasmee._span(sura, ayah)[0]


def statuses(ayahs):
    return [[w.status for w in a.words] for a in ayahs]


class TextTest(unittest.TestCase):
    def test_readable_matches_the_shared_vectors(self):
        # The T records of the grader vectors, which C, Kotlin and Swift are checked against.
        with open(os.path.join(REPO, "c", "tests", "fixtures", "grader_vectors.txt"), encoding="utf-8") as f:
            lines = f.read().split("\n")
        pairs = [(lines[i][2:], lines[i + 1][2:]) for i in range(len(lines) - 1) if lines[i].startswith("T\t")]
        self.assertGreater(len(pairs), 200)
        for phonemes, want in pairs:
            self.assertEqual(want, tasmee.readable(phonemes), phonemes)


class GradeTest(unittest.TestCase):
    def test_a_reading_as_written_is_all_correct(self):
        c = tasmee.Checker(1)
        c.hear("".join(table(1, a) for a in range(1, 8)))
        self.assertTrue(c.done)
        self.assertEqual(7, len(c.ayahs))
        self.assertTrue(all(w.status == "correct" for a in c.ayahs for w in a.words))
        self.assertEqual("بِسمِ", c.ayahs[0].words[0].expected)

    def test_a_lazim_madd_cut_short_is_a_madd_mistake(self):
        said = "".join(table(1, a) for a in range(1, 8)).replace("ضضَاااااال", "ضضَااال")
        last = tasmee.Checker(1).hear(said)[-1]
        self.assertEqual(("harakat", "madd"), (last.words[8].status, last.words[8].reason))
        self.assertEqual(["correct"] * 8, [w.status for w in last.words[:8]])

    def test_a_ghunnah_left_out_is_a_ghunnah_mistake(self):
        # 5:109 as written, but for the engine's sign of no ghunnah after the noon of إِنَّكَ, word 11.
        p = table(5, 109)
        at = p.index("نن", tasmee._span(5, 109)[1][10])
        ayah = tasmee.Checker(5, 109, 109).hear(p[:at + 2] + "ۡ" + p[at + 2:])[0]
        self.assertEqual(("harakat", "ghunnah"), (ayah.words[11].status, ayah.words[11].reason))
        self.assertEqual(("correct", None), (ayah.words[10].status, ayah.words[10].reason))

    def test_a_wrong_word_says_what_was_heard(self):
        ayah = tasmee.Checker(114, 1, 1).hear(table(114, 1).replace("قُل", "كُل"))[0]
        self.assertEqual("wrong", ayah.words[0].status)
        self.assertIn("ل", ayah.words[0].heard)
        self.assertEqual(["correct"] * 3, [w.status for w in ayah.words[1:]])

    def test_the_range_defaults_to_the_end_of_the_sura(self):
        self.assertEqual(list(range(1, 7)), [a.number for a in tasmee.Checker(114).ayahs])
        self.assertEqual([3, 4], [a.number for a in tasmee.Checker(114, 3, 4).ayahs])
        with self.assertRaises(ValueError):
            tasmee.Checker(115)


class AudioTest(unittest.TestCase):
    def test_silence_is_heard_as_nothing(self):
        quiet = [0.0] * 48000
        self.assertEqual([], tasmee.transcribe(quiet))
        self.assertEqual([["current"] + ["pending"] * 3], statuses(tasmee.check(bytes(96000), 114, 1, 1)))

    def test_a_wav_must_be_16_khz_mono(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.wav")
            with wave.open(path, "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(44100)
                w.writeframes(bytes(8820))
            with self.assertRaises(ValueError):
                tasmee.transcribe(path)

    @unittest.skipUnless(os.path.isdir(BENCH), "no bench clips (tools/fetch_bench.sh)")
    def test_a_reciter_heard_right(self):
        clip = os.path.join(BENCH, "Hudhaify_128kbps", "114001.wav")
        self.assertEqual([["correct"] * 4], statuses(tasmee.check(clip, 114, 1, 1)))
        self.assertEqual([table(114, 1)], tasmee.transcribe(clip))

    @unittest.skipUnless(os.path.isdir(BENCH), "no bench clips (tools/fetch_bench.sh)")
    def test_audio_in_any_form_and_any_pieces_is_the_same(self):
        clip = os.path.join(BENCH, "Ali_Jaber_64kbps", "001002.wav")
        with wave.open(clip) as w:
            pcm = w.readframes(w.getnframes())
        floats = tasmee._read_wav(clip)
        whole = statuses(tasmee.check(clip, 1, 2, 2))
        self.assertEqual(whole, statuses(tasmee.check(pcm, 1, 2, 2)))
        self.assertEqual(whole, statuses(tasmee.check(list(floats), 1, 2, 2)))
        c = tasmee.Checker(1, 2, 2)
        for at in range(0, len(floats), 333):          # pieces that are not 100 ms
            c.feed(floats[at:at + 333])
        self.assertEqual(whole, statuses(c.end()))


if __name__ == "__main__":
    unittest.main()
