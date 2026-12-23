package org.goldenquran.tasmee

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean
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
 * Tasmee's recognizer: our own phoneme model (tasmee-asr: a streaming zipformer2 CTC, 47
 * one-character tokens, 16 kHz), run by the library's own C engine (c/, through
 * [TasmeeNative]) from the model file in the APK's assets (assets/tasmee/model.tsm).
 * Cumulative partials in the span table's phoneme script go to [TasmeePhonemeLane] as they
 * are; a final at each endpoint; and an ayah reset posts the segment up to the next pause
 * between two consonants as a final and goes on from there.
 *
 * The take rules are the C engine's (c/src/tsm_engine.c). A take ends after about a second
 * of quiet following text once the model has also stopped emitting phonemes. A held madd
 * can be loud even during CTC blanks. The end pads a second of silence, as the model was
 * measured. The next take opens on the very next chunk, so it hears the reciter's onset from
 * the quiet before it.
 *
 * This class is what is left for Kotlin: the microphone, the threads and the main-thread
 * callbacks. The mic loop never waits for the model: chunks go through [Channel.UNLIMITED] to
 * one decoder coroutine, which makes every call into the native engine.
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
        private const val RATE = TasmeeMicPcm.RATE
        private const val CHUNK = RATE / 10
        private const val ASSET = "tasmee/model.tsm"
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    @OptIn(ExperimentalCoroutinesApi::class)
    private val decoder = Dispatchers.Default.limitedParallelism(1)
    private val main = Handler(Looper.getMainLooper())

    @Volatile private var running = false
    /** The number of the run [running] speaks of: an earlier run's late failure is not this one's. */
    @Volatile private var run = 0
    /** After [release] nothing more is delivered: the screen it was for may be gone. */
    @Volatile private var released = false
    private var source: Job? = null
    private var decoding: Job? = null
    private var prepareJob: Job? = null

    // Decoder-owned from here down.
    @Volatile private var model = 0L
    @Volatile private var engine = 0L
    private var loadFailed = false
    /** The run the decoder is on. */
    private var decodingRun = 0
    private val levels = MainThreadLevelPoster(onLevel)
    /** The run's [recording], as the decoder took it when the run began. */
    private var hearing: TasmeeRecording? = null

    /**
     * Set before [start] to keep what the engine hears; null (the default) keeps nothing. A
     * change applies from the next run.
     */
    @Volatile
    var recording: TasmeeRecording? = null

    /** What the native engine reports after a chunk, on the decoder thread. */
    private val events = object : TasmeeNative.Events {
        override fun onPartial(text: String) {
            Log.d(TAG, "partial: $text")
            val rec = hearing
            val at = rec?.samples ?: 0L
            main.post {
                if (released) return@post
                rec?.eventSample = at
                this@TasmeeEngine.onPartial(text)
            }
        }

        override fun onFinal(text: String) {
            Log.i(TAG, "final: $text")
            val rec = hearing
            val at = rec?.samples ?: 0L
            rec?.markTakeEnd()
            main.post {
                if (released) return@post
                rec?.eventSample = at
                this@TasmeeEngine.onFinal(text)
            }
        }

        override fun onLevel(level: Float, speech: Boolean) {
            if (!released) levels.post(level, speech)
        }

        // mic-silent: some devices open an AudioRecord that only ever yields silence (seen on
        // HONOR/Huawei with certain source/encoding combos).
        override fun onError(reason: String) {
            if (running) fail(reason, decodingRun)
        }
    }

    val isRunning: Boolean get() = running

    /** The native engine, loading the model on first use (about a tenth of a second). */
    private fun load(): Long {
        if (engine != 0L) return engine
        if (loadFailed) return 0L
        val t0 = SystemClock.elapsedRealtime()
        runCatching {
            model = loadModel()
            engine = TasmeeNative.engineNew(model)
            check(engine != 0L) { "out of memory" }
        }.onFailure {
            Log.e(TAG, "model load failed", it)
            loadFailed = true
            return 0L
        }
        Log.i(TAG, "model loaded in ${SystemClock.elapsedRealtime() - t0} ms")
        return engine
    }

    /** Straight from the APK when the asset is stored (the usual case), else through a stream. */
    private fun loadModel(): Long {
        val stored = runCatching { context.assets.openFd(ASSET) }.getOrNull()
        if (stored != null) {
            return stored.use { TasmeeNative.modelLoadFd(it.parcelFileDescriptor.fd, it.startOffset, it.length) }
        }
        return TasmeeNative.modelLoadBytes(context.assets.open(ASSET).use { it.readBytes() })
    }

    fun prepare() {
        if (prepareJob != null) return
        prepareJob = scope.launch(decoder) { load() }
    }

    fun start() {
        if (running) return
        listen { id, send ->
            val mic = TasmeeMic.open(RATE) ?: return@listen fail("mic-unavailable", id)
            val reader = TasmeeMicReader.start(mic) ?: return@listen fail("mic-unavailable", id)
            if (mic.rate != RATE) Log.i(TAG, "resampling mic from ${mic.rate} Hz to $RATE Hz")
            main.post { if (!released) onListening() }
            try {
                while (isActive && running) {
                    val n = reader.read()
                    if (n < 0) return@listen fail("mic-unavailable", id)
                    if (n > 0) reader.chunk(n)?.let(send)
                }
            } finally {
                reader.close()
                reader.finish(send)
            }
        }
    }

    fun feedTestWav(path: String) {
        stop()
        listen { id, send ->
            val samples = TasmeeMic.readPcm16Wav(path)
            Log.i(TAG, "feeding ${samples.size / RATE.toFloat()} s from $path")
            main.post { if (!released) onListening() }
            val t0 = SystemClock.elapsedRealtime()
            var i = 0
            while (i < samples.size && isActive && running) {
                val end = minOf(i + CHUNK, samples.size)
                send(samples.copyOfRange(i, end))
                i = end
                delay(t0 + i * 1000L / RATE - SystemClock.elapsedRealtime())
            }
            if (id == run) running = false
        }
    }

    /** One audio source into a fresh queue; the decoder ends the take when the source closes it. */
    private fun listen(produce: suspend CoroutineScope.(id: Int, send: (FloatArray) -> Unit) -> Unit) {
        val id = run + 1
        run = id
        running = true
        val queue = Channel<FloatArray>(Channel.UNLIMITED)
        val lastSource = source
        val lastDecoding = decoding
        val rec = recording
        decoding = scope.launch(decoder) {
            lastDecoding?.join()
            hearing = rec
            decodingRun = id
            val native = load()
            if (native == 0L) return@launch fail("model-load-failed", id)
            for (chunk in queue) {
                rec?.append(chunk)
                TasmeeNative.engineFeed(native, chunk, chunk.size, events)
            }
            // The source closed: what was still being heard is the last final.
            TasmeeNative.engineEnd(native, events)
        }
        val producing = scope.launch(Dispatchers.IO) {
            // One AudioRecord at a time.
            lastSource?.join()
            try {
                produce(id) { queue.trySend(it) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                Log.e(TAG, "audio source failed", e)
                fail("engine-crashed", id)
            }
        }
        // Not in a finally: a source cancelled before it ran, or while it waited for the last
        // one, never reaches it, and the decoder would wait on this queue for good.
        producing.invokeOnCompletion { queue.close() }
        source = producing
    }

    /** Run [id] failed. One that is no longer the current run has nothing left to stop or report. */
    private fun fail(reason: String, id: Int) {
        if (id != run) return
        running = false
        main.post { if (!released) onError(reason) }
    }

    fun stop() {
        running = false
        source?.cancel()
    }

    /** The reciter moved on to the next ayah: cut the take at the next pause between two consonants. */
    fun resetStream() {
        if (!running) return
        scope.launch(decoder) { if (engine != 0L) TasmeeNative.engineResetAyah(engine) }
    }

    /**
     * The ayah the reciter is on, or is about to start: takes are then read against its text and
     * its neighbours' (tsm_engine_expect in c/include/tasmee.h). Where the model's own scores
     * make the expected letters nearly as likely as the ones it wrote, the expected ones are
     * reported; a letter truly said for another still is. Call it before [start] and each time
     * the current ayah changes. [sura] 0 expects nothing, which is what a recognizer that does
     * not know the passage yet needs (auto-detection). Holds until it is called again.
     */
    fun expect(sura: Int, ayah: Int) {
        scope.launch(decoder) {
            val native = load()
            if (native == 0L) return@launch
            val rows = if (sura <= 0) emptyList() else (ayah - 1..ayah + 2).mapNotNull { TasmeePhonemeSpans.get(context, sura, it) }
            TasmeeNative.engineExpect(
                native,
                Array(rows.size) { rows[it].phonemes },
                IntArray(rows.size) { rows[it].cuts.size },
                rows.flatMap { it.cuts.asList() }.toIntArray(),
            )
        }
    }

    fun release() {
        released = true
        stop()
        scope.launch(decoder) {
            decoding?.join()
            TasmeeNative.engineFree(engine)
            engine = 0L
            TasmeeNative.modelFree(model)
            model = 0L
            scope.cancel()
        }
    }

    // [release] was never called: the model (25 MB) and the engine are still there to free.
    @Suppress("unused")
    protected fun finalize() {
        TasmeeNative.engineFree(engine)
        TasmeeNative.modelFree(model)
    }
}

/**
 * Hands a level to the UI without waiting for it. The decode path must
 * never block on the main thread: a hop per chunk while the halo is
 * animating measured 20x slower decoding on the emulator, and on a
 * phone it would let the AudioRecord buffer fill. Posts coalesce, so a
 * busy frame only ever sees the latest reading.
 */
internal class MainThreadLevelPoster(private val onLevel: (level: Float, speech: Boolean) -> Unit) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val queued = AtomicBoolean(false)
    @Volatile private var pendingLevel = 0f
    @Volatile private var pendingSpeech = false

    fun post(level: Float, speech: Boolean) {
        pendingLevel = level
        pendingSpeech = speech
        if (queued.compareAndSet(false, true)) {
            mainHandler.post {
                queued.set(false)
                onLevel(pendingLevel, pendingSpeech)
            }
        }
    }
}
