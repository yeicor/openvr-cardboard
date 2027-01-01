package com.github.yeicor.openvrcardboard

import java.util.Locale

/**
 * Locale-independent formatting for status lines and logs.
 *
 * Status text is compared across devices and appears next to desktop
 * telemetry. The JVM default locale can replace decimal points with commas or
 * use non-ASCII digits, so every format call pins Locale.ROOT.
 */
internal object StatusFormat {
    private fun format(template: String, vararg args: Any?): String =
        String.format(Locale.ROOT, template, *args)

    fun cameraStatus(
        width: Int,
        height: Int,
        fps: Int,
        rotation: Int,
        sentFps: Double,
        frames: Long,
        dropped: Long,
    ): String = format(
        "Camera %dx%d @ %d fps · rot %d° · sent %.0f fps · %d frames · %d dropped",
        width,
        height,
        fps,
        rotation,
        sentFps,
        frames,
        dropped,
    )

    fun cameraLog(fps: Double, encoded: Long, sent: Long, dropped: Long): String =
        format(
            "camera stream %.1f fps, encoded=%d sent=%d dropped=%d",
            fps,
            encoded,
            sent,
            dropped,
        )

    fun imuStatus(sensorHz: Int, packetsSent: Long, clockOffsetMs: Double): String =
        buildString {
            append(
                format(
                    "IMU %d Hz · %d packets",
                    sensorHz,
                    packetsSent,
                ),
            )
            if (clockOffsetMs != 0.0) {
                append(format(" · clock %.1f ms", clockOffsetMs))
            }
        }

    fun displayLog(
        fps: Double,
        frames: Long,
        width: Int,
        height: Int,
        layout: Int,
    ): String = format(
        "display %.1f fps · %d frames · %dx%d layout=%d",
        fps,
        frames,
        width,
        height,
        layout,
    )

    fun displayModeLog(
        modeId: Int,
        width: Int,
        height: Int,
        refreshRateHz: Float,
        currentHz: Float,
    ): String = format(
        "display mode %d: %dx%d @ %.0f Hz (panel now %.0f Hz)",
        modeId,
        width,
        height,
        refreshRateHz,
        currentHz,
    )

    fun decodedFrameLog(width: Int, height: Int, elapsedMs: Double): String =
        format(
            "decoded frame %dx%d in %.2f ms",
            width,
            height,
            elapsedMs,
        )

    fun videoStatus(
        frames: Long,
        codec: String,
        layout: String,
        width: Int,
        height: Int,
        fps: Double,
        dropped: Long,
    ): String = format(
        "Video %d frames · %s %s %dx%d · %.1f fps · dropped %d",
        frames,
        codec.uppercase(Locale.ROOT),
        layout,
        width,
        height,
        fps,
        dropped,
    )

    /**
     * User-visible summary of desktop network telemetry. Returns an empty
     * string for a clean link so callers can append it without altering the
     * existing status line on healthy streams.
     */
    fun networkWarning(feedback: NetFeedback): String {
        val parts = mutableListOf<String>()
        val flags = feedback.flags
        if ((flags and Protocol.FEEDBACK_FLAG_LOSS) != 0 || feedback.lossRatio > 0f) {
            parts.add(format("%.0f%% lost", feedback.lossRatio * 100.0))
        }
        if ((flags and Protocol.FEEDBACK_FLAG_REORDER) != 0 ||
            feedback.reorderDepth > 1 ||
            feedback.reorderRatio > 0f
        ) {
            parts.add(
                format(
                    "%.0f%% reordered (buffer %d)",
                    feedback.reorderRatio * 100.0,
                    feedback.reorderDepth,
                ),
            )
        }
        if ((flags and Protocol.FEEDBACK_FLAG_JITTER) != 0 || feedback.jitterMs >= 10f) {
            parts.add(format("jitter %.0f ms", feedback.jitterMs))
        }
        if ((flags and Protocol.FEEDBACK_FLAG_LATE) != 0) {
            parts.add("late packets dropped")
        }
        if ((flags and Protocol.FEEDBACK_FLAG_DUPLICATE) != 0) {
            parts.add("duplicate packets")
        }
        if (parts.isEmpty()) return ""
        return "Network warning: " + parts.joinToString(", ")
    }

    fun frameDropWarning(dropped: Long): String =
        if (dropped <= 0L) {
            ""
        } else {
            format(
                "Video warning: %d %s dropped",
                dropped,
                if (dropped == 1L) "frame" else "frames",
            )
        }
}
