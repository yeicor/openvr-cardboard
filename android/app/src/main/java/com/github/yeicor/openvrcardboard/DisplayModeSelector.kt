package com.github.yeicor.openvrcardboard

/** Display mode fields used to choose a phone refresh rate. */
data class DisplayModeChoice(
    val modeId: Int,
    val width: Int,
    val height: Int,
    val refreshRateHz: Float,
)

/**
 * Choose the panel mode for headset streaming.
 *
 * Headset streaming needs 90 Hz or more, so prefer the fastest mode that meets
 * that threshold (including 120 Hz panels). When a phone only exposes lower
 * modes, fall back to its fastest available mode.
 */
object DisplayModeSelector {
    const val MIN_STREAM_REFRESH_HZ = 89.0f

    fun choose(modes: List<DisplayModeChoice>): DisplayModeChoice? {
        val valid = modes.filter {
            it.width > 0 && it.height > 0 && it.refreshRateHz > 0f
        }
        if (valid.isEmpty()) return null
        return valid
            .filter { it.refreshRateHz >= MIN_STREAM_REFRESH_HZ }
            .maxWithOrNull(
                compareBy<DisplayModeChoice>(
                    { it.refreshRateHz },
                    { it.width * it.height },
                )
            )
            ?: valid.maxByOrNull { it.refreshRateHz }
    }
}
