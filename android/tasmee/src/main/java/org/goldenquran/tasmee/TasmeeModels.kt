package org.goldenquran.tasmee

/** Library-wide switches. */
object Tasmee {
    /**
     * Log every graded segment and every dropped one to logcat (tag "Tasmee"). Off by default;
     * the grade lines are machine-readable ("grades <sura>:<ayah> cursor=<n> <G,G,G>").
     */
    @JvmStatic
    @Volatile
    var debugLogging: Boolean = false
}

/** Where a word stands in a session. */
enum class WordMatchStatus {
    /** Not reached yet. */
    PENDING,

    /** The next word expected: where the cursor is. */
    CURRENT,

    /** Said right. */
    CORRECT,

    /**
     * The right word with a wrong short vowel, a madd not said at all, a muttasil or lazim
     * madd held no longer than a natural one, or a doubled noon or meem or a hidden noon said with no ghunnah.
     * A mistake.
     */
    HARAKAT,

    /** Something else was said, or the word was left out. */
    WRONG;

    /** Not yet given a verdict: still ahead of, or under, the cursor. */
    val isUnjudged: Boolean get() = this == PENDING || this == CURRENT
}

/** Why a word is [WordMatchStatus.HARAKAT]. What was heard shows only the first of them. */
enum class MistakeReason {
    /** The word is not HARAKAT. */
    NONE,

    /** A wrong short vowel: [TrackedWord.spokenText] has it. */
    VOWEL,

    /** A madd not said at all, or a muttasil or lazim madd held no longer than a natural one. */
    MADD,

    /** A doubled noon or meem, or a hidden noon (ikhfa), said with no ghunnah. */
    GHUNNAH,

    /** A stop on ق ط ب ج د said with no qalqalah: no release after the letter. */
    QALQALAH,
}

data class TrackedWord(
    /** The word as the app shows it (mushaf text). The grader never reads it. */
    val text: String = "",
    /** What was heard instead, in readable Arabic, when the verdict is not CORRECT. */
    val spokenText: String = "",
    val status: WordMatchStatus = WordMatchStatus.PENDING,
    /**
     * Before where a session started, mid-ayah. Carried as CORRECT so the grader passes over
     * it, but an app should neither draw it as recited nor count it in a score.
     */
    val excluded: Boolean = false,
    /** Anything the app wants to keep with the word (spellings, glyphs). The library never reads it. */
    val extra: Any? = null,
    /** Why the word is HARAKAT; NONE for every other status. */
    val reason: MistakeReason = MistakeReason.NONE,
)

data class TrackedAyah(
    val ayahNumber: Int,
    val words: List<TrackedWord>,
    val isComplete: Boolean = false,
    /** Anything the app wants to keep with the ayah. The library never reads it. */
    val extra: Any? = null,
) {
    /** Index of the CURRENT word, or -1 when this ayah does not hold the cursor. */
    val cursorIndex: Int get() = words.indexOfFirst { it.status == WordMatchStatus.CURRENT }

    /** Index of the first word without a verdict, or -1 when every word has one. */
    val firstUnjudgedIndex: Int get() = words.indexOfFirst { it.status.isUnjudged }
}
