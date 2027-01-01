package com.github.yeicor.openvrcardboard

import org.junit.Assert.assertEquals
import org.junit.Test
import java.util.Locale

/** Verifies status and log numbers stay stable under comma-decimal locales. */
class StatusFormatTest {
    @Test
    fun cameraAndImuStatusUseInvariantNumbers() {
        val previous = Locale.getDefault()
        Locale.setDefault(Locale.GERMANY)
        try {
            assertEquals(
                "Camera 1920x1080 @ 120 fps · rot 90° · sent 120 fps · " +
                    "42 frames · 3 dropped",
                StatusFormat.cameraStatus(1920, 1080, 120, 90, 119.5, 42, 3),
            )
            assertEquals(
                "camera stream 119.5 fps, encoded=43 sent=42 dropped=3",
                StatusFormat.cameraLog(119.5, 43, 42, 3),
            )
            assertEquals(
                "IMU 120 Hz · 42 packets · clock -1.5 ms",
                StatusFormat.imuStatus(120, 42, -1.5),
            )
            assertEquals(
                "IMU 120 Hz · 42 packets",
                StatusFormat.imuStatus(120, 42, 0.0),
            )
        } finally {
            Locale.setDefault(previous)
        }
    }

    @Test
    fun displayAndVideoStatusUseInvariantNumbers() {
        val previous = Locale.getDefault()
        Locale.setDefault(Locale.GERMANY)
        try {
            assertEquals(
                "display 120.5 fps · 42 frames · 1280x720 layout=1",
                StatusFormat.displayLog(120.5, 42, 1280, 720, 1),
            )
            assertEquals(
                "display mode 3: 1080x2400 @ 120 Hz (panel now 90 Hz)",
                StatusFormat.displayModeLog(3, 1080, 2400, 120f, 90f),
            )
            assertEquals(
                "decoded frame 1280x720 in 0.25 ms",
                StatusFormat.decodedFrameLog(1280, 720, 0.25),
            )
            assertEquals(
                "Video 42 frames · HEVC SBS 2560x720 · 120.5 fps · dropped 3",
                StatusFormat.videoStatus(
                    42,
                    "hevc",
                    "SBS",
                    2560,
                    720,
                    120.5,
                    3,
                ),
            )
        } finally {
            Locale.setDefault(previous)
        }
    }

    @Test
    fun networkAndFrameDropWarningsUseStableFormatting() {
        val previous = Locale.getDefault()
        Locale.setDefault(Locale.GERMANY)
        try {
            val feedback = NetFeedback(
                sequence = 7,
                lossRatio = 0.25f,
                reorderRatio = 0.5f,
                jitterMs = 18f,
                reorderDepth = 3,
                flags = Protocol.FEEDBACK_FLAG_LOSS or
                    Protocol.FEEDBACK_FLAG_REORDER or
                    Protocol.FEEDBACK_FLAG_JITTER or
                    Protocol.FEEDBACK_FLAG_LATE or
                    Protocol.FEEDBACK_FLAG_DUPLICATE,
                droppedTotal = 12,
                reorderedTotal = 5,
            )
            assertEquals(
                "Network warning: 25% lost, 50% reordered (buffer 3), " +
                    "jitter 18 ms, late packets dropped, duplicate packets",
                StatusFormat.networkWarning(feedback),
            )
            assertEquals(
                "",
                StatusFormat.networkWarning(
                    NetFeedback(8, 0f, 0f, 0f, 1, 0, 0, 0),
                ),
            )
            assertEquals(
                "Network warning: 0% reordered (buffer 3)",
                StatusFormat.networkWarning(
                    NetFeedback(
                        9,
                        0f,
                        0f,
                        0f,
                        3,
                        Protocol.FEEDBACK_FLAG_REORDER,
                        0,
                        2,
                    ),
                ),
            )
            assertEquals(
                "Network warning: jitter 12 ms",
                StatusFormat.networkWarning(
                    NetFeedback(
                        10,
                        0f,
                        0f,
                        12f,
                        1,
                        Protocol.FEEDBACK_FLAG_JITTER,
                        0,
                        0,
                    ),
                ),
            )
            assertEquals("", StatusFormat.frameDropWarning(0))
            assertEquals("", StatusFormat.frameDropWarning(-1))
            assertEquals(
                "Video warning: 1 frame dropped",
                StatusFormat.frameDropWarning(1),
            )
            assertEquals(
                "Video warning: 4 frames dropped",
                StatusFormat.frameDropWarning(4),
            )
        } finally {
            Locale.setDefault(previous)
        }
    }
}
