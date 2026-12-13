package org.goldenquran.tasmee

import android.util.Log
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Collects what the phoneme recognizer hears before a sura is chosen and asks
 * [TasmeeAyahLocator] where it is, one search at a time.
 *
 * Text arrives as the engine's cumulative partials, cut into segments by its
 * endpoints: every final closes a segment and the next partial starts empty.
 * The heard text is all closed segments plus the open one, so a reciter who
 * pauses for breath before the place is clear loses nothing.
 *
 * Callbacks arrive on the main thread; searches run on [Dispatchers.Default]
 * and are conflated — a partial that lands while one runs only marks the
 * buffer dirty, and the next search takes everything heard by then.
 *
 * A reciter who stops before the place is clear — one ayah that opens
 * several, a few words the recognizer garbled — is not left listening for
 * ever: once nothing new has been heard for [quietMillis], the detection
 * ends as [TasmeeAyahLocator.Result.GaveUp] so the screen can say so.
 */
class TasmeeAutoDetector(
    private val scope: CoroutineScope,
    private val locator: suspend () -> TasmeeAyahLocator?,
    /** The heard text changed; for the live feedback line. */
    private val onHeard: (String) -> Unit,
    /** Whether what was heard fits several places, so the reciter should go on. */
    private val onAmbiguous: (Boolean) -> Unit,
    private val onResult: (TasmeeAyahLocator.Result) -> Unit,
    private val quietMillis: Long = QUIET_MILLIS,
    private val io: CoroutineDispatcher = Dispatchers.IO,
    private val work: CoroutineDispatcher = Dispatchers.Default,
) {
    /**
     * What a session started from a detection is handed: [final] is heard
     * text from closed segments to grade at once (null if none), [partial]
     * the open segment, and [dropPrefix] how many of its leading characters
     * came before the recitation and must not be graded.
     */
    class HandOff(val final: String?, val partial: String, val dropPrefix: Int)

    private val closed = StringBuilder()
    private var open = ""
    private var job: Job? = null
    private var quietJob: Job? = null
    private var dirty = false
    private var done = false
    private var ambiguous = false

    fun reset() {
        job?.cancel()
        job = null
        quietJob?.cancel()
        quietJob = null
        ambiguous = false
        closed.setLength(0)
        open = ""
        dirty = false
        done = false
    }

    fun onPartial(text: String) {
        open = text.filterNot { it.isWhitespace() }
        changed()
    }

    fun onFinal(text: String) {
        closed.append(text.filterNot { it.isWhitespace() })
        open = ""
        changed()
    }

    /**
     * Split everything heard at [heardStart] (an index into the text the hit
     * was found in, which has only grown since) for the session to grade.
     */
    fun handOff(heardStart: Int): HandOff {
        val closedText = closed.toString()
        val final = closedText.takeIf { heardStart < it.length }?.substring(heardStart)
        return HandOff(final, open, (heardStart - closedText.length).coerceAtLeast(0))
    }

    private fun heard(): String = closed.toString() + open

    private fun changed() {
        if (done) return
        val heard = heard()
        onHeard(heard)
        if (heard.isNotEmpty()) armQuiet()
        if (job?.isActive == true) {
            dirty = true
            return
        }
        search(heard)
    }

    /** (Re)start the quiet clock: heard text that stops changing for [quietMillis] ends the detection. */
    private fun armQuiet() {
        quietJob?.cancel()
        quietJob = scope.launch {
            delay(quietMillis)
            // A search still running may yet find the place; let it finish.
            job?.join()
            finish(TasmeeAyahLocator.Result.GaveUp)
        }
    }

    private fun search(heard: String = heard()) {
        dirty = false
        job = scope.launch {
            val loc = withContext(io) { locator() } ?: return@launch
            val started = System.nanoTime()
            val result = withContext(work) { loc.locate(heard) }
            if (Tasmee.debugLogging) {
                Log.d(TAG, "locate ${heard.length} chars in ${(System.nanoTime() - started) / 1_000_000} ms: $result")
            }
            if (done) return@launch
            when (result) {
                TasmeeAyahLocator.Result.Listening, TasmeeAyahLocator.Result.Ambiguous -> {
                    setAmbiguous(result == TasmeeAyahLocator.Result.Ambiguous)
                    if (dirty) search()
                }
                else -> finish(result)
            }
        }
    }

    private fun setAmbiguous(value: Boolean) {
        if (ambiguous == value) return
        ambiguous = value
        onAmbiguous(value)
    }

    private fun finish(result: TasmeeAyahLocator.Result) {
        if (done) return
        done = true
        quietJob?.cancel()
        setAmbiguous(false)
        onResult(result)
    }

    private companion object {
        const val TAG = "TasmeeDetect"

        /**
         * Nothing new heard for this long ends a detection that has not
         * found the place. Longer than any breath between ayat (the
         * engine's endpoint fires after about one second of quiet), short
         * enough that a reciter who has stopped is not left waiting.
         */
        const val QUIET_MILLIS = 6_000L
    }
}
