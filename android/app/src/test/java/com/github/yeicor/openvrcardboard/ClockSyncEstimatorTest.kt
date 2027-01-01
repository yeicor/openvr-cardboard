package com.github.yeicor.openvrcardboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ClockSyncEstimatorTest {
    @Test
    fun keepsMinimumRttSampleFromRecentReplies() {
        val estimator = ClockSyncEstimator(windowSize = 3)
        // rtt=0.10s => offset = 20 - (10 + 0.05) = 9.95s
        assertEquals(9950.0, estimator.record(10.0, 20.0, 10.10)!!, 1e-9)
        // A delayed reply (rtt=0.50s) must not replace the better estimate.
        assertEquals(9950.0, estimator.record(11.0, 21.0, 11.50)!!, 1e-9)
        // A better reply replaces it: rtt=0.02s => offset = 9.99s.
        assertEquals(9990.0, estimator.record(12.0, 22.0, 12.02)!!, 1e-9)
        // The old best sample stays until it ages out of the window.
        assertEquals(9990.0, estimator.record(13.0, 23.0, 13.40)!!, 1e-9)
        assertEquals(9990.0, estimator.record(14.0, 24.0, 14.50)!!, 1e-9)
        // Now the window contains only the 0.4s, 0.5s and 0.6s replies, so
        // the best remaining one (0.4s, offset 9.8s) takes over.
        assertEquals(9800.0, estimator.record(15.0, 25.0, 15.60)!!, 1e-9)
    }

    @Test
    fun rejectsInvalidRepliesWithoutChangingEstimate() {
        val estimator = ClockSyncEstimator()
        assertEquals(9950.0, estimator.record(10.0, 20.0, 10.10)!!, 1e-9)
        assertNull(estimator.record(10.0, 20.0, 9.99))
        assertNull(estimator.record(10.0, 20.0, 11.01))
        assertNull(estimator.record(Double.NaN, 20.0, 10.1))
        assertNull(estimator.record(10.0, Double.POSITIVE_INFINITY, 10.1))
        assertNull(estimator.record(10.0, 20.0, Double.NEGATIVE_INFINITY))
        // Invalid replies are ignored, so the next valid one sees the same
        // window and the previous estimate remains available.
        assertEquals(9950.0, estimator.record(15.0, 25.0, 15.40)!!, 1e-9)
    }

    @Test
    fun resetsWindowWhenClockDomainChanges() {
        val estimator = ClockSyncEstimator(windowSize = 4)
        assertEquals(9950.0, estimator.record(10.0, 20.0, 10.10)!!, 1e-9)
        // A desktop clock jump of several seconds starts a fresh window even
        // though this reply has a larger RTT than the old best sample.
        assertEquals(-100.0, estimator.record(12.0, 12.0, 12.20)!!, 1e-9)
        // The old 9.95s sample was discarded and cannot come back.
        assertEquals(-100.0, estimator.record(13.0, 12.8, 13.40)!!, 1e-9)
    }
}
