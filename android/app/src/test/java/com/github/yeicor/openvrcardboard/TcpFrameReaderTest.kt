package com.github.yeicor.openvrcardboard

import java.io.InputStream
import java.net.SocketTimeoutException
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class TcpFrameReaderTest {
    private class ScriptedInputStream(private val steps: List<Any>) : InputStream() {
        private var index = 0

        override fun read(): Int = throw UnsupportedOperationException()

        override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
            if (index >= steps.size) return -1
            val step = steps[index]
            index += 1
            if (step is SocketTimeoutException) throw step
            if (step is ByteArray) {
                require(step.size <= length) { "test chunk exceeds requested length" }
                System.arraycopy(step, 0, buffer, offset, step.size)
                return step.size
            }
            if (step is Int) return step
            throw AssertionError("unsupported scripted input: $step")
        }
    }

    @Test
    fun partialHeaderAndPayloadSurviveSocketTimeouts() {
        val first = byteArrayOf(1, 2, 3, 4, 5, 6, 7)
        val second = byteArrayOf(9, 8, 7, 6)
        val input = ScriptedInputStream(
            listOf(
                byteArrayOf(0, 0),
                SocketTimeoutException("header timeout"),
                byteArrayOf(0, first.size.toByte()),
                first.copyOfRange(0, 3),
                SocketTimeoutException("payload timeout"),
                first.copyOfRange(3, first.size),
                byteArrayOf(0, 0, 0, second.size.toByte()),
                second,
            ),
        )
        val reader = TcpFrameReader()
        var timeouts = 0

        fun next(): ByteArray? {
            while (true) {
                try {
                    return reader.nextFrame(input)
                } catch (_: SocketTimeoutException) {
                    timeouts += 1
                }
            }
        }

        assertArrayEquals(first, next())
        assertArrayEquals(second, next())
        assertNull(next())
        assertEquals(2, timeouts)
    }

    @Test
    fun invalidFrameLengthIsRejected() {
        val tooLarge = ScriptedInputStream(listOf(byteArrayOf(0, 0, 0x10, 0x01)))
        assertNull(TcpFrameReader().nextFrame(tooLarge))
        val zero = ScriptedInputStream(listOf(byteArrayOf(0, 0, 0, 0)))
        assertNull(TcpFrameReader().nextFrame(zero))
    }

    @Test
    fun truncatedHeaderReturnsNull() {
        val truncated = ScriptedInputStream(listOf(byteArrayOf(0, 0)))
        assertNull(TcpFrameReader().nextFrame(truncated))
    }
}
