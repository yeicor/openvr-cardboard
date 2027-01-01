package com.github.yeicor.openvrcardboard

import org.junit.Assert.assertEquals
import org.junit.Test

/** Pure guided connection step selection tests. */
class ConnectionGuideTest {
    @Test
    fun idleStateFollowsDesktopAndTokenAvailability() {
        assertEquals(
            ConnectionStep.FIND_DESKTOP,
            ConnectionGuide.currentStep(
                running = false,
                connecting = false,
                pairing = false,
                hasSavedDesktop = false,
                hasSavedToken = false,
            ),
        )
        assertEquals(
            ConnectionStep.PAIR,
            ConnectionGuide.currentStep(
                running = false,
                connecting = false,
                pairing = false,
                hasSavedDesktop = true,
                hasSavedToken = false,
            ),
        )
        assertEquals(
            ConnectionStep.STREAM,
            ConnectionGuide.currentStep(
                running = false,
                connecting = false,
                pairing = false,
                hasSavedDesktop = true,
                hasSavedToken = true,
            ),
        )
    }

    @Test
    fun connectingAndPairingStatesMapToTheirSteps() {
        assertEquals(
            ConnectionStep.FIND_DESKTOP,
            ConnectionGuide.currentStep(
                running = false,
                connecting = true,
                pairing = false,
                hasSavedDesktop = false,
                hasSavedToken = false,
                busyText = "Searching for your desktop…",
            ),
        )
        assertEquals(
            ConnectionStep.FIND_DESKTOP,
            ConnectionGuide.currentStep(
                running = false,
                connecting = true,
                pairing = false,
                hasSavedDesktop = true,
                hasSavedToken = true,
                busyText = "Finding desktop at 192.168.1.20…",
            ),
        )
        assertEquals(
            ConnectionStep.PAIR,
            ConnectionGuide.currentStep(
                running = false,
                connecting = true,
                pairing = true,
                hasSavedDesktop = true,
                hasSavedToken = false,
                busyText = "Approve code 123 456 on Desk…",
            ),
        )
        assertEquals(
            ConnectionStep.PAIR,
            ConnectionGuide.currentStep(
                running = false,
                connecting = true,
                pairing = false,
                hasSavedDesktop = true,
                hasSavedToken = false,
                busyText = "Connecting to Desk…",
            ),
        )
        assertEquals(
            ConnectionStep.STREAM,
            ConnectionGuide.currentStep(
                running = false,
                connecting = true,
                pairing = false,
                hasSavedDesktop = true,
                hasSavedToken = true,
                busyText = "Connecting to Desk…",
            ),
        )
    }

    @Test
    fun errorsRunningAndStreamingTakePrecedence() {
        assertEquals(
            ConnectionStep.PAIR,
            ConnectionGuide.currentStep(
                running = false,
                connecting = false,
                pairing = false,
                hasSavedDesktop = true,
                hasSavedToken = true,
                errorText = "Desktop declined pairing: no",
            ),
        )
        assertEquals(
            ConnectionStep.STREAM,
            ConnectionGuide.currentStep(
                running = true,
                connecting = true,
                pairing = true,
                hasSavedDesktop = false,
                hasSavedToken = false,
                errorText = "pair failed",
                busyText = "Searching…",
            ),
        )
    }
}
