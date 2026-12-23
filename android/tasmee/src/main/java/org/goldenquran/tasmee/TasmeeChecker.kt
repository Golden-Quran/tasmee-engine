package org.goldenquran.tasmee

import android.content.Context
import android.os.Handler
import android.os.Looper

/**
 * The whole checker for one passage: [TasmeeEngine] listening, [TasmeePhonemeLane] grading,
 * and what joins them. Everything is called and reported on the main thread.
 *
 *     val checker = TasmeeChecker(context, sura = 1, TrackedSession.of(context, 1, 1, 7).snapshot(),
 *         object : TasmeeChecker.Listener {
 *             override fun onProgress(ayahs: List<TrackedAyah>, currentAyah: Int) = render(ayahs)
 *             override fun onComplete(ayahs: List<TrackedAyah>) = showResult(ayahs)
 *         })
 *     checker.start()   // after RECORD_AUDIO is granted
 *     ...
 *     checker.release()
 *
 * Every hypothesis is graded on a copy of the committed baseline: a partial may still be
 * rewritten, so only a final moves the baseline on. A partial that stops growing for
 * [TAIL_SETTLE_MS] has its last word judged early (shown if right, held back if not), so the
 * page keeps up with the voice. Each new ayah gets a fresh recognizer stream.
 */
class TasmeeChecker(
    context: Context,
    private val sura: Int,
    ayahs: List<TrackedAyah>,
    private val listener: Listener,
    private val lane: TasmeePhonemeLane = TasmeePhonemeLane(context.applicationContext),
) {
    interface Listener {
        /** The grades changed. [currentAyah] indexes [ayahs]. */
        fun onProgress(ayahs: List<TrackedAyah>, currentAyah: Int)

        /** Every word of every ayah has a verdict. The engine has stopped. */
        fun onComplete(ayahs: List<TrackedAyah>)

        fun onError(message: String) {}

        /** The mic is open and the model is loaded. */
        fun onListening() {}

        /** Mic level 0..1 and whether the speech gate hears a voice, about ten times a second. */
        fun onLevel(level: Float, speech: Boolean) {}
    }

    private val main = Handler(Looper.getMainLooper())
    private var committed: List<TrackedAyah> = ayahs
    private var lastResetAyah = 0
    /** The ayah number the engine was last told to expect. */
    private var expecting = 0
    private var pendingPartial = ""
    private var done = false

    /** What a partial completed, while the take's own final is still to come; see [judge]. */
    private var finishing: List<TrackedAyah>? = null

    private val engine = TasmeeEngine(
        context.applicationContext,
        onPartial = ::onPartial,
        onFinal = ::onFinal,
        onError = { listener.onError(it) },
        onListening = { listener.onListening() },
        onLevel = { level, speech -> listener.onLevel(level, speech) },
    )

    /** The grades as they stand. */
    val ayahs: List<TrackedAyah> get() = committed

    val isRunning: Boolean get() = engine.isRunning

    /** Load the model ahead of [start] (a few seconds on a mid-range phone). */
    fun prepare() = engine.prepare()

    /** Open the mic and listen. Needs RECORD_AUDIO. */
    fun start() {
        if (done) return
        lane.reset()
        expect(TrackedSession(committed).currentAyahIndex())
        engine.start()
    }

    /** Close the mic. What was still being heard arrives as one last final, and is graded. */
    fun stop() {
        main.removeCallbacks(settle)
        engine.stop()
    }

    private val finishWait = Runnable { finishing?.let(::complete) }

    /** Stream a 16 kHz mono PCM16 wav through the engine instead of the mic (tests, demos). */
    fun feedTestWav(path: String) {
        if (done) return
        lane.reset()
        expect(TrackedSession(committed).currentAyahIndex())
        engine.feedTestWav(path)
    }

    private fun expect(index: Int) {
        val number = committed.getOrNull(index)?.ayahNumber ?: return
        if (number == expecting) return
        expecting = number
        engine.expect(sura, number)
    }

    fun release() {
        main.removeCallbacks(settle)
        main.removeCallbacks(finishWait)
        engine.release()
    }

    private fun onPartial(text: String) {
        if (finishing != null) return
        pendingPartial = text
        judge(text, isFinal = false, judgeTail = false)
        main.removeCallbacks(settle)
        if (text.isNotBlank()) main.postDelayed(settle, TAIL_SETTLE_MS)
    }

    private val settle = Runnable { judge(pendingPartial, isFinal = false, judgeTail = true) }

    private fun onFinal(text: String) {
        main.removeCallbacks(settle)
        pendingPartial = ""
        judge(text, isFinal = true, judgeTail = true)
        // The take's final did not complete the session: the partial's verdicts stand.
        finishing?.let(::complete)
    }

    private fun judge(text: String, isFinal: Boolean, judgeTail: Boolean) {
        if (done) return
        val session = TrackedSession(committed)
        if (lane.judge(session, sura, text, isFinal, judgeTail) != TasmeePhonemeLane.Outcome.GRADED) return
        val now = session.snapshot()
        val current = session.currentAyahIndex()
        if (isFinal) committed = now
        listener.onProgress(now, current)
        if (session.allComplete && !isFinal) {
            // A partial completed the session. A madd or ghunnah is measured in finals only:
            // close the mic, and complete on the take's final, judged from the committed session.
            if (finishing == null) {
                stop()
                main.postDelayed(finishWait, FINISH_WAIT_MS)
            }
            finishing = now
            return
        }
        if (session.allComplete) return complete(now)
        expect(current)
        // A fresh stream per ayah, once: the index only moves forward. For an ayah the reciter
        // is about to begin: one they are already inside (the lane wrote off the ayah before
        // it) has no pause coming, and the cut would fall inside a word.
        if (current > lastResetAyah && now[current].firstUnjudgedIndex <= 0) {
            lastResetAyah = current
            engine.resetStream()
        }
    }

    private fun complete(ayahs: List<TrackedAyah>) {
        main.removeCallbacks(finishWait)
        finishing = null
        committed = ayahs
        done = true
        stop()
        listener.onComplete(ayahs)
    }

    companion object {
        /** How long a partial must stay unchanged before its last word is judged. */
        const val TAIL_SETTLE_MS = 350L

        /** How long a session a partial completed waits for the take's final. */
        const val FINISH_WAIT_MS = 1500L
    }
}
