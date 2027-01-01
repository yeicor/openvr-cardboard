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
}
