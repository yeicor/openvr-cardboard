package com.github.yeicor.openvrcardboard

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Wire formats shared with `desktop/openvrcardboard/protocol.py`.
 *
 * All fields are little-endian. Keep the byte layout in sync with
 * `desktop/openvrcardboard/protocol.py` and `driver/src/protocol.h`.
 */
object Protocol {
    const val MAGIC_0 = 'O'.code.toByte()
    const val MAGIC_1 = 'V'.code.toByte()
    const val MAGIC_2 = 'R'.code.toByte()
    const val MAGIC_3 = 'C'.code.toByte()
    const val VERSION: Byte = 1

    const val TYPE_STATE = 0x01
    const val TYPE_HAPTIC = 0x02
    const val TYPE_STATUS = 0x03
    const val TYPE_IMU = 0x20
    const val TYPE_TIME_PING = 0x21
    const val TYPE_TIME_PONG = 0x22
    const val TYPE_NET_FEEDBACK = 0x23
    const val TYPE_CAMERA_FRAME = 0x30

    const val HEADER_SIZE = 12
    const val CAMERA_HEADER_SIZE = 28
    const val IMU_SIZE = 64
    const val TIME_PING_SIZE = 20
    const val TIME_PONG_SIZE = 28
    const val NET_FEEDBACK_SIZE = 36
    const val AUTH_SIZE = 16
    const val MAX_REORDER_DEPTH = 8

    const val FEEDBACK_FLAG_LOSS = 1 shl 0
    const val FEEDBACK_FLAG_REORDER = 1 shl 1
    const val FEEDBACK_FLAG_JITTER = 1 shl 2
    const val FEEDBACK_FLAG_LATE = 1 shl 3
    const val FEEDBACK_FLAG_DUPLICATE = 1 shl 4

    const val LAYOUT_MONO = 0
    const val LAYOUT_SBS = 1
    const val LAYOUT_TOP_BOTTOM = 2

    const val CODEC_JPEG = 0
    const val CODEC_HEVC = 1
    const val CODEC_AV1 = 2
    const val CODEC_H264 = 3

    const val VIDEO_FLAG_KEYFRAME = 0x08
    const val VIDEO_FLAG_CONFIG = 0x10
    const val CAMERA_FLAG_KEYFRAME = 0x01

    fun codecName(value: Int): String = when (value and 0x07) {
        CODEC_HEVC -> "hevc"
        CODEC_AV1 -> "av1"
        CODEC_H264 -> "h264"
        else -> "jpeg"
    }

    fun codecFromName(name: String): Int = when (name.lowercase()) {
        "hevc", "h265" -> CODEC_HEVC
        "av1" -> CODEC_AV1
        "h264", "avc" -> CODEC_H264
        else -> CODEC_JPEG
    }

    fun writeHeader(buffer: ByteBuffer, type: Int, sequence: Int) {
        buffer.put(MAGIC_0)
        buffer.put(MAGIC_1)
        buffer.put(MAGIC_2)
        buffer.put(MAGIC_3)
        buffer.put(VERSION)
        buffer.put(type.toByte())
        buffer.putShort(0)
        buffer.putInt(sequence)
    }

    /**
     * First 16 bytes of SHA-256(token), or an empty array without a token.
     * This tag authenticates IMU and TIME_PING packets without putting the
     * pairing token itself on the wire.
     */
    fun authTag(token: String): ByteArray {
        if (token.isBlank()) return ByteArray(0)
        val digest = java.security.MessageDigest.getInstance("SHA-256")
        return digest.digest(token.toByteArray(Charsets.UTF_8)).copyOf(AUTH_SIZE)
    }

    private fun requireImuVectors(
        quaternion: FloatArray,
        gyroscope: FloatArray,
        acceleration: FloatArray,
    ) {
        require(quaternion.size == 4 && gyroscope.size == 3 && acceleration.size == 3) {
            "invalid IMU vector length"
        }
    }

    private fun requireAuthTag(authTag: ByteArray) {
        require(authTag.isEmpty() || authTag.size == AUTH_SIZE) {
            "invalid auth tag length ${authTag.size}"
        }
    }

    fun imuPacket(
        sequence: Int,
        timestamp: Double,
        quaternion: FloatArray,
        gyroscope: FloatArray,
        acceleration: FloatArray,
        accuracy: Int,
        screenRotation: Int,
        authTag: ByteArray = ByteArray(0),
    ): ByteArray {
        requireImuVectors(quaternion, gyroscope, acceleration)
        requireAuthTag(authTag)
        val buffer = ByteBuffer.allocate(IMU_SIZE + authTag.size).order(ByteOrder.LITTLE_ENDIAN)
        writeHeader(buffer, TYPE_IMU, sequence)
        buffer.putDouble(timestamp)
        for (value in quaternion) buffer.putFloat(value)
        for (value in gyroscope) buffer.putFloat(value)
        for (value in acceleration) buffer.putFloat(value)
        val tail = ((accuracy and 0x03) or ((screenRotation and 0x03) shl 2)).toByte()
        buffer.put(tail)
        buffer.put(0)
        buffer.put(0)
        buffer.put(0)
        buffer.put(authTag)
        return buffer.array()
    }

    fun writeImu(
        buffer: ByteBuffer,
        sequence: Int,
        timestamp: Double,
        quaternion: FloatArray,
        gyroscope: FloatArray,
        acceleration: FloatArray,
        accuracy: Int,
        screenRotation: Int,
        authTag: ByteArray = ByteArray(0),
    ) {
        requireImuVectors(quaternion, gyroscope, acceleration)
        requireAuthTag(authTag)
        buffer.clear()
        writeHeader(buffer, TYPE_IMU, sequence)
        buffer.putDouble(timestamp)
        for (value in quaternion) buffer.putFloat(value)
        for (value in gyroscope) buffer.putFloat(value)
        for (value in acceleration) buffer.putFloat(value)
        val tail = ((accuracy and 0x03) or ((screenRotation and 0x03) shl 2)).toByte()
        buffer.put(tail)
        buffer.put(0)
        buffer.put(0)
        buffer.put(0)
        buffer.put(authTag)
    }

    fun timePingPacket(
        sequence: Int,
        clientTime: Double,
        authTag: ByteArray = ByteArray(0),
    ): ByteArray {
        requireAuthTag(authTag)
        val buffer = ByteBuffer.allocate(TIME_PING_SIZE + authTag.size)
            .order(ByteOrder.LITTLE_ENDIAN)
        writeHeader(buffer, TYPE_TIME_PING, sequence)
        buffer.putDouble(clientTime)
        buffer.put(authTag)
        return buffer.array()
    }

    /**
     * One Annex-B H.264 access unit for the desktop webcam receiver.
     *
     * Header layout (little-endian): magic/version/type/flags/sequence as
     * usual, then the capture timestamp in seconds, width and height. The
     * desktop decodes the payload and uses its arrival time for tracking.
     */
    fun cameraPacket(
        sequence: Int,
        timestampSeconds: Double,
        width: Int,
        height: Int,
        payload: ByteArray,
        keyframe: Boolean,
    ): ByteArray {
        require(width in 16..7680 && height in 16..4320) {
            "invalid camera dimensions ${width}x$height"
        }
        require(timestampSeconds.isFinite()) {
            "non-finite camera frame timestamp"
        }
        val buffer = ByteBuffer.allocate(CAMERA_HEADER_SIZE + payload.size)
            .order(ByteOrder.LITTLE_ENDIAN)
        writeHeader(buffer, TYPE_CAMERA_FRAME, sequence)
        buffer.putShort(6, (if (keyframe) CAMERA_FLAG_KEYFRAME else 0).toShort())
        buffer.putDouble(timestampSeconds)
        buffer.putInt(width)
        buffer.putInt(height)
        buffer.put(payload)
        return buffer.array()
    }

    fun packetType(data: ByteArray, length: Int): Int? {
        if (length < HEADER_SIZE) return null
        if (data[0] != MAGIC_0 || data[1] != MAGIC_1 ||
            data[2] != MAGIC_2 || data[3] != MAGIC_3
        ) {
            return null
        }
        if (data[4] != VERSION) return null
        return data[5].toInt() and 0xFF
    }

    fun clientTime(data: ByteArray, length: Int): Double? {
        if (length < TIME_PONG_SIZE) return null
        val buffer = ByteBuffer.wrap(data, 0, length).order(ByteOrder.LITTLE_ENDIAN)
        buffer.position(12)
        return buffer.double
    }

    fun serverTime(data: ByteArray, length: Int): Double? {
        if (length < TIME_PONG_SIZE) return null
        val buffer = ByteBuffer.wrap(data, 0, length).order(ByteOrder.LITTLE_ENDIAN)
        buffer.position(20)
        return buffer.double
    }

    /**
     * Desktop network telemetry (`NET_FEEDBACK`, type 0x23).
     *
     * The payload is three little-endian floats (loss ratio, reorder ratio,
     * jitter in milliseconds), a recommended reorder depth, a flags byte, one
     * reserved byte and one reserved 16-bit field, followed by unsigned 32-bit
     * loss and reorder totals. Invalid or malformed packets return null so an
     * unexpected datagram can never break the IMU stream.
     */
    fun netFeedback(data: ByteArray, length: Int = data.size): NetFeedback? {
        if (length != NET_FEEDBACK_SIZE) return null
        if (packetType(data, length) != TYPE_NET_FEEDBACK) return null
        val buffer = ByteBuffer.wrap(data, 0, length).order(ByteOrder.LITTLE_ENDIAN)
        buffer.position(HEADER_SIZE)
        val lossRatio = buffer.float
        val reorderRatio = buffer.float
        val jitterMs = buffer.float
        val reorderDepth = buffer.get().toInt() and 0xFF
        val flags = buffer.get().toInt() and 0xFF
        buffer.short // reserved
        val droppedTotal = buffer.int.toLong() and 0xFFFFFFFFL
        val reorderedTotal = buffer.int.toLong() and 0xFFFFFFFFL
        if (!lossRatio.isFinite() || !reorderRatio.isFinite() || !jitterMs.isFinite()) {
            return null
        }
        if (lossRatio !in 0f..1f || reorderRatio !in 0f..1f) return null
        if (jitterMs < 0f || reorderDepth > MAX_REORDER_DEPTH) return null
        return NetFeedback(
            sequence = buffer.getInt(8),
            lossRatio = lossRatio,
            reorderRatio = reorderRatio,
            jitterMs = jitterMs,
            reorderDepth = reorderDepth,
            flags = flags,
            droppedTotal = droppedTotal,
            reorderedTotal = reorderedTotal,
        )
    }
}

/** Decoded desktop-to-phone network telemetry for one feedback interval. */
data class NetFeedback(
    val sequence: Int,
    val lossRatio: Float,
    val reorderRatio: Float,
    val jitterMs: Float,
    val reorderDepth: Int,
    val flags: Int,
    val droppedTotal: Long,
    val reorderedTotal: Long,
)
