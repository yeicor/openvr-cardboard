package dev.openvrcardboard.phone

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** Tests the bounded newest-frame queue used for phone camera uploads. */
class CameraSendQueueTest {
    @Test
    fun acceptedFramesArePolledInOrder() {
        val queue = CameraSendQueue<Int>(3)
        assertEquals(CameraSendQueue.Result.ACCEPTED, queue.offer(1, true))
        assertEquals(CameraSendQueue.Result.ACCEPTED, queue.offer(2, false))
        assertEquals(2, queue.size)
        assertEquals(1, queue.poll())
        assertEquals(2, queue.poll())
        assertNull(queue.poll())
        assertEquals(0L, queue.dropped)
    }

    @Test
    fun overflowCountsQueuedAndIncomingFramesUntilNextKeyframe() {
        val queue = CameraSendQueue<Int>(3)
        queue.offer(1, false)
        queue.offer(2, false)
        queue.offer(3, false)

        assertEquals(CameraSendQueue.Result.OVERFLOW, queue.offer(4, false))
        assertEquals(4L, queue.dropped)
        assertEquals(0, queue.size)

        assertEquals(CameraSendQueue.Result.DROPPED, queue.offer(5, false))
        assertEquals(5L, queue.dropped)

        assertEquals(CameraSendQueue.Result.ACCEPTED, queue.offer(6, true))
        assertEquals(5L, queue.dropped)
        assertEquals(6, queue.poll())
    }

    @Test
    fun backpressureCountsPolledFrameAsWellAsQueuedFrames() {
        val queue = CameraSendQueue<Int>(3)
        queue.offer(1, true)
        queue.offer(2, false)
        queue.offer(3, false)
        assertEquals(1, queue.poll())

        queue.dropAfterBackpressure()
        assertEquals(3L, queue.dropped)
        assertEquals(0, queue.size)
        assertEquals(CameraSendQueue.Result.DROPPED, queue.offer(4, false))
        assertEquals(4L, queue.dropped)
    }

    @Test
    fun resetClearsQueuedFramesAndResumesAcceptingNonKeyframes() {
        val queue = CameraSendQueue<Int>(2)
        queue.offer(1, false)
        queue.offer(2, false)
        queue.offer(3, false)
        queue.offer(4, false)
        assertEquals(CameraSendQueue.Result.DROPPED, queue.offer(5, false))

        queue.reset()
        assertEquals(0, queue.size)
        assertEquals(CameraSendQueue.Result.ACCEPTED, queue.offer(6, false))
        assertEquals(5L, queue.dropped)
    }
}
