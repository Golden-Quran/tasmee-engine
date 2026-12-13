package org.goldenquran.tasmee

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineStream
import com.k2fsa.sherpa.onnx.OnlineZipformer2CtcModelConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Tasmee's recognizer: our own phoneme model (tasmee-asr run 4: a streaming zipformer2 CTC, 47
 * one-character tokens, 16 kHz), run by sherpa-onnx straight out of the APK's assets
 * (assets/tasmee). Cumulative partials in the span table's phoneme script ([TasmeeScript]) go
 * to [TasmeePhonemeLane] as they are; a final at each endpoint; and an ayah reset posts the
 * segment up to the next pause between two consonants as a final and goes on from there.
 *
 * A take is one sherpa stream. It ends at [ENDPOINT_CHUNKS] of quiet after text, by the energy
 * gate and not by CTC blanks: a held madd is one token and then blanks, but it is loud. The end
 * pads [TAIL_SECONDS] of silence before input_finished, as the model was measured (per_eval.py).
 * The next take opens on the very next chunk, so it hears the reciter's onset from the quiet
 * before it; a pre-roll replaying the last chunks gave the tail of the take
 * just ended back as a stray ن.
 *
 * The mic loop never waits for the model: chunks go through [Channel.UNLIMITED] to one decoder
 * coroutine, which owns every stream and all take state.
 */
class TasmeeEngine(
    private val context: Context,
    private val onPartial: (String) -> Unit,
    private val onFinal: (String) -> Unit,
    private val onError: (String) -> Unit,
    private val onListening: () -> Unit,
    onLevel: (level: Float, speech: Boolean) -> Unit,
) {

    companion object {
        private const val TAG = "TasmeeEngine"
        private const val RATE = 16000
        private const val CHUNK = RATE / 10
        private const val TAIL_SECONDS = 1.0f

        /** Chunks the gate calls quiet after text that end a take: it needs 4 to call it, so ~1 s. */
        private const val ENDPOINT_CHUNKS = 6

        /** Quiet chunks with no text after which an empty take is dropped (it only holds the room). */
        private const val IDLE_CHUNKS = 30

        /** Gap between two consonant tokens that may be a pause between words, for an ayah reset. */
        private const val CUT_GAP_SEC = 0.2f

        /**
         * The recognizer as tasmee-asr's per_eval.py ran it when its error rates were measured:
         * one thread, greedy, no endpointing of its own. Read from the APK (stored, not deflated).
         */
        fun recognizer(context: Context): OnlineRecognizer = OnlineRecognizer(
            assetManager = context.assets,
            config = OnlineRecognizerConfig(
                featConfig = FeatureConfig(sampleRate = RATE, featureDim = 80),
                modelConfig = OnlineModelConfig(
                    zipformer2Ctc = OnlineZipformer2CtcModelConfig(model = "tasmee/model.int8.onnx"),
                    tokens = "tasmee/tokens.txt",
                    numThreads = 1,
                ),
                enableEndpoint = false,
                decodingMethod = "greedy_search",
            ),
        )
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    @OptIn(ExperimentalCoroutinesApi::class)
    private val decoder = Dispatchers.Default.limitedParallelism(1)
    private val main = Handler(Looper.getMainLooper())

    @Volatile private var running = false
    private var source: Job? = null
    private var decoding: Job? = null
    private var prepareJob: Job? = null

    // Decoder-owned from here down.
    private var recognizer: OnlineRecognizer? = null
    private var loadFailed = false
    private var stream: OnlineStream? = null
    private val levels = TasmeeLevelTracker(TasmeeSpeechGate(), MainThreadLevelPoster(onLevel))
    private var quiet = 0
    private var cutAt = 0
    private var tokenCount = 0
    private var resetFloor = 0
    private var resetPending = false
    private var posted = ""

    val isRunning: Boolean get() = running

    private fun load(): OnlineRecognizer? {
        recognizer?.let { return it }
        if (loadFailed) return null
        val t0 = SystemClock.elapsedRealtime()
        return runCatching { recognizer(context) }
            .onFailure { Log.e(TAG, "model load failed", it); loadFailed = true }
            .getOrNull()
            ?.also { recognizer = it; Log.i(TAG, "model loaded in ${SystemClock.elapsedRealtime() - t0} ms") }
    }

    fun prepare() {
        if (prepareJob != null) return
        prepareJob = scope.launch(decoder) { load() }
    }

    fun start() {
        if (running) return
        listen { send ->
            val mic = TasmeeMic.open(RATE) ?: return@listen fail("mic-unavailable")
            val reader = TasmeeMicReader.start(mic) ?: return@listen fail("mic-unavailable")
            if (mic.rate != RATE) Log.w(TAG, "mic at ${mic.rate} Hz; the model wants $RATE")
            main.post(onListening)
            try {
                while (isActive && running) {
                    val n = reader.read()
                    if (n < 0) return@listen fail("mic-unavailable")
                    // The reader reuses its buffer: the decoder gets a copy.
                    if (n > 0) send(reader.chunk(n).copyOf(n))
                }
            } finally {
                reader.close()
            }
        }
    }

    fun feedTestWav(path: String) {
        stop()
        listen { send ->
            val samples = TasmeeMic.readPcm16Wav(path)
            Log.i(TAG, "feeding ${samples.size / RATE.toFloat()} s from $path")
            main.post(onListening)
            val t0 = SystemClock.elapsedRealtime()
            var i = 0
            while (i < samples.size && isActive && running) {
                val end = minOf(i + CHUNK, samples.size)
                send(samples.copyOfRange(i, end))
                i = end
                delay(t0 + i * 1000L / RATE - SystemClock.elapsedRealtime())
            }
            running = false
        }
    }

    /** One audio source into a fresh queue; the decoder ends the take when the source closes it. */
    private fun listen(produce: suspend CoroutineScope.(send: (FloatArray) -> Unit) -> Unit) {
        running = true
        val queue = Channel<FloatArray>(Channel.UNLIMITED)
        val lastSource = source
        val lastDecoding = decoding
        decoding = scope.launch(decoder) {
            lastDecoding?.join()
            val rec = load() ?: return@launch fail("model-load-failed")
            for (chunk in queue) feed(rec, chunk)
            endTake(rec)
        }
        source = scope.launch(Dispatchers.IO) {
            // One AudioRecord at a time.
            lastSource?.join()
            try {
                produce { queue.trySend(it) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                Log.e(TAG, "audio source failed", e)
                fail("engine-crashed")
            } finally {
                queue.close()
            }
        }
    }

    private fun fail(reason: String) {
        running = false
        main.post { onError(reason) }
    }

    fun stop() {
        running = false
        source?.cancel()
    }

    fun resetStream() {
        if (!running) return
        scope.launch(decoder) {
            // A take with no text yet started after the final that finished the ayah (an
            // endpoint): it already begins on the next ayah, and a cut would split its first word.
            if (posted.isEmpty()) return@launch
            // The text that finished the ayah is already decoded: the cut goes after it.
            if (!resetPending) resetFloor = tokenCount
            resetPending = true
        }
    }

    fun release() {
        stop()
        scope.launch(decoder) {
            decoding?.join()
            stream?.release()
            stream = null
            recognizer?.release()
            recognizer = null
            scope.cancel()
        }
    }

    private fun feed(rec: OnlineRecognizer, chunk: FloatArray) {
        val reading = levels.track(chunk)
        if (levels.takeReportDue(RATE) && levels.micGaveUp(RATE) && running) return fail("mic-silent")
        val s = stream ?: rec.createStream().also { fresh ->
            stream = fresh
            cutAt = 0
            tokenCount = 0
            resetFloor = 0
            resetPending = false
            posted = ""
        }
        s.acceptWaveform(chunk, RATE)
        while (rec.isReady(s)) rec.decode(s)

        val result = rec.getResult(s)
        val tokens = result.tokens
        tokenCount = tokens.size
        if (resetPending) cut(tokens, result.timestamps)
        val text = text(tokens, cutAt, tokens.size)
        if (text != posted) {
            posted = text
            Log.d(TAG, "partial: $text")
            main.post { onPartial(text) }
        }
        quiet = if (reading.speech) 0 else quiet + 1
        if (text.isNotEmpty() && quiet >= ENDPOINT_CHUNKS) {
            Log.d(TAG, "endpoint")
            endTake(rec)
        } else if (tokens.isEmpty() && quiet >= IDLE_CHUNKS) {
            s.release()
            stream = null
        }
    }

    /** The ayah reset: a final up to the latest pause between two consonants since it was asked. */
    private fun cut(tokens: Array<String>, times: FloatArray) {
        val at = (tokens.size - 1 downTo maxOf(cutAt + 1, resetFloor)).firstOrNull {
            times[it] - times[it - 1] >= CUT_GAP_SEC &&
                TasmeeScript.isConsonant(tokens[it - 1]) && TasmeeScript.isConsonant(tokens[it])
        } ?: return
        val final = text(tokens, cutAt, at)
        cutAt = at
        resetPending = false
        Log.i(TAG, "ayah reset; final: $final")
        if (final.isNotEmpty()) main.post { onFinal(final) }
    }

    /** Pad, finish and post the take's final. */
    private fun endTake(rec: OnlineRecognizer) {
        val s = stream ?: return
        stream = null
        quiet = 0
        s.acceptWaveform(FloatArray((RATE * TAIL_SECONDS).toInt()), RATE)
        s.inputFinished()
        while (rec.isReady(s)) rec.decode(s)
        val tokens = rec.getResult(s).tokens
        s.release()
        val final = text(tokens, cutAt, tokens.size)
        if (final.isEmpty()) return
        Log.i(TAG, "final: $final")
        main.post { onFinal(final) }
    }

    private fun text(tokens: Array<String>, from: Int, to: Int): String =
        TasmeeScript.convert(buildString { for (i in from until to) append(tokens[i]) })
}
