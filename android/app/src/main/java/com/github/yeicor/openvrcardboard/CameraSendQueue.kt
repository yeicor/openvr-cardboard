package com.github.yeicor.openvrcardboard

/**
 * Newest-frame queue shared by the camera encoder and upload sender.
 *
 * The caller owns synchronization for the queue methods. When the queue
 * overflows it is cleared and non-keyframes are dropped until the next
 * keyframe arrives, so the uploader never sends a broken H.264 reference
 * chain. [dropped] counts every discarded frame, including frames already
 * buffered when an overflow or backpressure event clears the queue.
 */
internal class CameraSendQueue<T>(private val capacity: Int) {
    enum class Result {
        ACCEPTED,
        DROPPED,
        OVERFLOW,
    }

    private val frames = ArrayDeque<T>()
    private var droppingUntilKeyframe = false
    var dropped: Long = 0L
        private set

    val size: Int
        get() = frames.size

    val isEmpty: Boolean
        get() = frames.isEmpty()

    fun offer(frame: T, keyframe: Boolean): Result {
        if (droppingUntilKeyframe && !keyframe) {
            dropped += 1L
            return Result.DROPPED
        }
        if (keyframe) droppingUntilKeyframe = false
        if (frames.size >= capacity) {
            if (keyframe && capacity > 0) {
                // The incoming frame is a fresh IDR that can start a clean
                // reference chain. Discard older queued frames and keep it
                // instead of waiting for the next keyframe interval.
                dropped += frames.size.toLong()
                frames.clear()
                droppingUntilKeyframe = false
                frames.addLast(frame)
                return Result.ACCEPTED
            }
            dropped += frames.size + 1L
            frames.clear()
            droppingUntilKeyframe = true
            return Result.OVERFLOW
        }
        frames.addLast(frame)
        return Result.ACCEPTED
    }

    fun poll(): T? = frames.removeFirstOrNull()

    fun dropAfterBackpressure() {
        dropped += frames.size + 1L
        frames.clear()
        droppingUntilKeyframe = true
    }

    fun clear() {
        frames.clear()
    }

    fun reset() {
        frames.clear()
        droppingUntilKeyframe = false
    }
}
