package com.github.yeicor.openvrcardboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Verifies the Kotlin fallback ladder against the shared protocol files used
 * by the desktop Python tests.
 */
class CameraModesTest {
    private fun protocolFile(name: String): File {
        val golden = System.getProperty("ovrc.goldenVectors")
            ?: "../../protocol/golden_vectors.txt"
        val parent = File(golden).absoluteFile.parentFile ?: File(".")
        return parent.resolve(name)
    }

    private fun mode(values: List<Int>): CameraModeRequest {
        assertEquals(3, values.size)
        return CameraModeRequest(values[0], values[1], values[2])
    }

    @Test
    fun defaultLadderMatchesSharedSpec() {
        val expected = protocolFile("camera_modes.txt")
            .readLines()
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("#") }
            .map { line ->
                mode(line.split(Regex("\\s+")).map { it.toInt() })
            }
        assertEquals(expected, CameraModes.DEFAULT_MODES)
    }

    @Test
    fun defaultSelectionIsBestAvailableMode() {
        assertEquals(CameraModes.RESOLUTIONS.first(), CameraModes.DEFAULT_RESOLUTION)
        assertEquals(CameraModes.FRAME_RATES.first(), CameraModes.DEFAULT_FPS)
        assertEquals(CameraModes.DEFAULT_MODES.first(), CameraModes.DEFAULT_MODE)
        assertEquals(
            CameraModes.DEFAULT_MODE,
            CameraModes.DEFAULT_RESOLUTION.mode(CameraModes.DEFAULT_FPS),
        )
        assertEquals(
            CameraModeRequest(1920, 1080, 240),
            CameraModes.selectionOrDefault(0, 0, 0),
        )
        assertEquals(
            CameraModeRequest(1280, 720, 60),
            CameraModes.selectionOrDefault(1280, 720, 60),
        )
        assertEquals(
            CameraModeRequest(1920, 1080, 90),
            CameraModes.selectionOrDefault(999, 999, 90),
        )
        assertEquals(
            CameraModeRequest(1920, 1080, 240),
            CameraModes.selectionOrDefault(1920, 1080, 999),
        )
        assertEquals(
            CameraModes.DEFAULT_MODES.toSet(),
            CameraModes.fallbackCatalog.modes.toSet(),
        )
        assertEquals(
            CameraModeRequest(1920, 1080, 240),
            CameraModes.fallbackCatalog.selectionOrDefault(1920, 1080, 240),
        )
    }

    @Test
    fun catalogEnumeratesSupportedModesAndPicksBestDefault() {
        val standard = listOf(
            CameraSizeSupport(4000, 3000, 30),
            CameraSizeSupport(1920, 1080, 30),
            CameraSizeSupport(1280, 720, 30),
            CameraSizeSupport(640, 480, 30),
        )
        val aeRanges = listOf(14..30, 15..15, 24..24, 25..25, 30..30)
        val highSpeed = listOf(
            HighSpeedCaptureSupport(
                1920,
                1080,
                listOf(30..120, 120..120),
            ),
            HighSpeedCaptureSupport(
                1280,
                720,
                listOf(30..120, 120..120, 30..240, 240..240),
            ),
        )
        val catalog = CameraModes.buildCatalog(
            standardSizes = standard,
            aeRanges = aeRanges,
            highSpeedSizes = highSpeed,
            encoderSupports = { width, _height, _fps -> width != 4000 },
        )
        assertFalse(catalog.isEmpty)
        assertEquals(
            listOf(1280 to 720, 1920 to 1080, 640 to 480),
            catalog.resolutions.map { it.width to it.height },
        )
        assertEquals(
            listOf(120, 30, 25, 24, 15),
            catalog.frameRates(1920, 1080),
        )
        assertEquals(
            listOf(240, 120, 30, 25, 24, 15),
            catalog.frameRates(1280, 720),
        )
        assertEquals(
            listOf(30, 25, 24, 15),
            catalog.frameRates(640, 480),
        )
        // The best mode follows the shared ladder preference over the raw
        // highest FPS/resolution advertised by the camera.
        assertEquals(CameraModeRequest(1280, 720, 240), catalog.defaultMode)
        assertEquals(catalog.defaultMode, catalog.selectionOrDefault(0, 0, 0))
        assertEquals(
            CameraModeRequest(1920, 1080, 30),
            catalog.selectionOrDefault(1920, 1080, 30),
        )
        assertEquals(
            CameraModeRequest(1280, 720, 240),
            catalog.selectionOrDefault(1280, 720, 240),
        )
        assertEquals(
            CameraModeRequest(1280, 720, 240),
            catalog.selectionOrDefault(1280, 720, 60),
        )
        assertEquals(
            CameraModeRequest(640, 480, 30),
            catalog.selectionOrDefault(640, 480, 60),
        )
        assertEquals(
            CameraModeRequest(1280, 720, 240),
            catalog.selectionOrDefault(999, 999, 999),
        )
    }

    @Test
    fun catalogIntersectsCameraAndEncoderRates() {
        val standard = listOf(
            CameraSizeSupport(1920, 1080, 30),
            CameraSizeSupport(1280, 720, 30),
            CameraSizeSupport(640, 360, 60),
        )
        val catalog = CameraModes.buildCatalog(
            standardSizes = standard,
            aeRanges = listOf(30..30),
            highSpeedSizes = listOf(
                HighSpeedCaptureSupport(1920, 1080, listOf(120..120)),
            ),
            encoderSupports = { _width, _height, fps -> fps <= 30 },
        )
        assertEquals(
            listOf(1920 to 1080, 1280 to 720, 640 to 360),
            catalog.resolutions.map { it.width to it.height },
        )
        assertEquals(listOf(30), catalog.frameRates(1920, 1080))
        assertEquals(listOf(30), catalog.frameRates(1280, 720))
        // A standard size whose camera minimum duration allows 60 fps still
        // only exposes rates listed by the AE ranges.
        assertEquals(listOf(30), catalog.frameRates(640, 360))
        assertEquals(CameraModeRequest(1920, 1080, 30), catalog.defaultMode)
    }

    @Test
    fun catalogFallsBackWhenAeRangesAreMissingAndLegacyFallbackMatches() {
        val catalog = CameraModes.buildCatalog(
            standardSizes = listOf(CameraSizeSupport(1280, 720, 60)),
            aeRanges = emptyList(),
            highSpeedSizes = emptyList(),
            encoderSupports = { _width, _height, fps -> fps in listOf(30, 60) },
        )
        assertEquals(listOf(60, 30), catalog.frameRates(1280, 720))
        assertEquals(CameraModeRequest(1280, 720, 60), catalog.defaultMode)
        assertEquals(
            CameraModeRequest(1280, 720, 30),
            catalog.selectionOrDefault(1280, 720, 30),
        )
        assertEquals(CameraModes.DEFAULT_MODE, CameraModes.fallbackCatalog.defaultMode)
        assertEquals(
            CameraModes.DEFAULT_MODE,
            CameraModes.fallbackCatalog.selectionOrDefault(0, 0, 0),
        )
        assertEquals(
            CameraModeRequest(1280, 720, 60),
            CameraModes.fallbackCatalog.selectionOrDefault(1280, 720, 60),
        )
        assertTrue(
            CameraModes.buildCatalog(
                standardSizes = emptyList(),
                aeRanges = emptyList(),
                highSpeedSizes = emptyList(),
                encoderSupports = { _, _, _ -> true },
            ).isEmpty,
        )
    }

    @Test
    fun fallbackAttemptsMatchSharedCases() {
        val cases = protocolFile("camera_mode_attempts.txt")
            .readLines()
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("#") }
        assertEquals(17, cases.size)
        for (line in cases) {
            val (targetText, attemptsText) = line.split("|", limit = 2)
            val target = mode(
                targetText.trim().split(Regex("\\s+")).map { it.toInt() },
            )
            val expected = attemptsText
                .split(",")
                .map { part ->
                    mode(part.trim().split(Regex("\\s+")).map { it.toInt() })
                }
            assertEquals("target $target", expected, CameraModes.attempts(target))
        }
    }
}
