package com.github.yeicor.openvrcardboard

import kotlin.math.abs

/**
 * Rolling minimum-RTT clock offset filter for desktop TIME_PONG replies.
 *
 * Queueing delay can only increase the measured round-trip time, so the pong
 * with the smallest RTT in a bounded recent window gives the least biased
 * offset estimate. The monotonic queue keeps acceptance and eviction O(1)
 * while retaining the freshest sample on equal RTTs.
 */
internal class ClockSyncEstimator(private val windowSize: Int = 256) {
    private data class Sample(
        val rttSeconds: Double,
        val offsetMs: Double,
        val index: Long,
    )

    private val samples = ArrayDeque<Sample>()
    private var nextIndex = 0L

    init {
        require(windowSize > 0) { "windowSize must be positive" }
    }

    /**
     * Record one reply and return the current offset estimate in milliseconds,
     * or null when the reply is invalid and should be ignored.
     */
    fun record(clientTime: Double, serverTime: Double, now: Double): Double? {
        if (!clientTime.isFinite() || !serverTime.isFinite() || !now.isFinite()) {
            return null
        }
        val rtt = now - clientTime
        if (rtt < 0.0 || rtt > 1.0) return null
        val offsetMs = (serverTime - (clientTime + rtt / 2.0)) * 1000.0
        if (!offsetMs.isFinite()) return null

        val current = samples.firstOrNull()?.offsetMs
        if (current != null && abs(offsetMs - current) > 2000.0) {
            // First reply, phone reboot or desktop clock reset: start a fresh
            // window instead of mixing unrelated clock domains.
            samples.clear()
            nextIndex = 0L
        }

        val index = nextIndex++
        while (samples.isNotEmpty() && samples.last().rttSeconds >= rtt) {
            samples.removeLast()
        }
        samples.addLast(Sample(rtt, offsetMs, index))
        val expired = index - windowSize
        while (samples.isNotEmpty() && samples.first().index <= expired) {
            samples.removeFirst()
        }
        return samples.first().offsetMs
    }
}
