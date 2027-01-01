package com.github.yeicor.openvrcardboard

/** Ordered steps in the guided connection panel. */
enum class ConnectionStep {
    FIND_DESKTOP,
    PAIR,
    STREAM,
}

/**
 * Pure state selection for the guided connection header. Keeping this out of
 * the activity makes the step highlighting easy to unit test.
 */
object ConnectionGuide {
    fun currentStep(
        running: Boolean,
        connecting: Boolean,
        pairing: Boolean,
        hasSavedDesktop: Boolean,
        hasSavedToken: Boolean,
        errorText: String? = null,
        busyText: String? = null,
    ): ConnectionStep {
        if (running) return ConnectionStep.STREAM
        if (connecting) {
            val busy = busyText.orEmpty()
            val pairingStage = pairing ||
                busy.contains("approve", ignoreCase = true) ||
                busy.contains("pair", ignoreCase = true)
            if (pairingStage) return ConnectionStep.PAIR
            val finding = busy.contains("search", ignoreCase = true) ||
                busy.contains("finding", ignoreCase = true)
            if (finding) return ConnectionStep.FIND_DESKTOP
            return if (hasSavedToken) ConnectionStep.STREAM else ConnectionStep.PAIR
        }
        val error = errorText.orEmpty()
        if (error.contains("pair", ignoreCase = true)) return ConnectionStep.PAIR
        if (!hasSavedDesktop) return ConnectionStep.FIND_DESKTOP
        return if (hasSavedToken) ConnectionStep.STREAM else ConnectionStep.PAIR
    }
}
