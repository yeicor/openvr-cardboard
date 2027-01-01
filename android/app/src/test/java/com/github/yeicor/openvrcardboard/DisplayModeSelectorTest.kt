package com.github.yeicor.openvrcardboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** Tests the phone panel refresh-mode choice used for headset streaming. */
class DisplayModeSelectorTest {
    private fun mode(id: Int, width: Int, height: Int, hz: Float) =
        DisplayModeChoice(id, width, height, hz)

    @Test
    fun chooses120HzOver90Hz() {
        val chosen = DisplayModeSelector.choose(
            listOf(
                mode(1, 1080, 2400, 60f),
                mode(2, 1080, 2400, 90f),
                mode(3, 1080, 2400, 120f),
            ),
        )
        assertEquals(3, chosen?.modeId)
        assertEquals(120f, chosen?.refreshRateHz)
    }

    @Test
    fun tieBreaksByResolution() {
        val chosen = DisplayModeSelector.choose(
            listOf(
                mode(1, 720, 1600, 120f),
                mode(2, 1080, 2400, 120f),
            ),
        )
        assertEquals(2, chosen?.modeId)
    }

    @Test
    fun fallsBackToFastestModeBelow90Hz() {
        val chosen = DisplayModeSelector.choose(
            listOf(
                mode(1, 1080, 2400, 60f),
                mode(2, 1080, 2400, 75f),
            ),
        )
        assertEquals(2, chosen?.modeId)
    }

    @Test
    fun ignoresInvalidModes() {
        assertNull(DisplayModeSelector.choose(emptyList()))
        assertNull(
            DisplayModeSelector.choose(
                listOf(
                    mode(1, 0, 2400, 120f),
                    mode(2, 1080, 2400, 0f),
                ),
            ),
        )
    }
}
