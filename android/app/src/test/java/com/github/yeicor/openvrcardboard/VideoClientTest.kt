package com.github.yeicor.openvrcardboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test
import java.util.concurrent.atomic.AtomicBoolean

class VideoClientTest {
    private class RecordingListener : VideoClient.Listener {
        override fun onVideoStatus(message: String) = Unit

        override fun onVideoFrame(bitmap: android.graphics.Bitmap, layout: Int) {
            bitmap.recycle()
        }

        override fun onVideoFormat(format: VideoFormat) = Unit

        override fun onHardwareFrame() = Unit

        override fun onVideoRecenter() = Unit

        override fun onVideoError(message: String) = Unit
    }

    private fun field(client: VideoClient, name: String): Any? =
        VideoClient::class.java.getDeclaredField(name).apply {
            isAccessible = true
        }.get(client)

    @Test
    fun failedDecodeThreadStartResetsStateAndAllowsRetry() {
        var attempts = 0
        val client = VideoClient(
            host = "127.0.0.1",
            port = 8765,
            token = "",
            sensorHz = 120,
            displayWidth = 1080,
            displayHeight = 2400,
            listener = RecordingListener(),
        ) { _ ->
            attempts += 1
            throw IllegalStateException("cannot start decode thread")
        }

        try {
            for (expectedAttempts in 1..2) {
                var failure: Throwable? = null
                try {
                    client.start()
                } catch (error: Throwable) {
                    failure = error
                }
                assertEquals("cannot start decode thread", failure?.message)
                assertEquals(expectedAttempts, attempts)
                assertFalse((field(client, "running") as AtomicBoolean).get())
                assertNull(field(client, "decodeThread"))
            }
        } finally {
            client.stop()
        }
    }
}
