package com.github.yeicor.openvrcardboard

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Checks the Kotlin wire encoder against the layouts in
 * `desktop/openvrcardboard/protocol.py` and `driver/src/protocol.h`. These are
 * plain JVM tests: no Android device or emulator is required.
 */
class ProtocolTest {
    private fun wrap(data: ByteArray): ByteBuffer =
        ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)

    private fun loadGoldenVectors(): Map<String, ByteArray> {
        val path = System.getProperty("ovrc.goldenVectors")
            ?: "../../protocol/golden_vectors.txt"
        val vectors = mutableMapOf<String, ByteArray>()
        File(path).forEachLine { line ->
            val trimmed = line.trim()
            if (trimmed.isEmpty() || trimmed.startsWith("#")) return@forEachLine
            val parts = trimmed.split(Regex("\\s+"))
            if (parts.size != 2) return@forEachLine
            val bytes = parts[1].chunked(2).map { it.toInt(16).toByte() }.toByteArray()
            vectors[parts[0]] = bytes
        }
        return vectors
    }

    private fun assertHeader(
        data: ByteArray,
        expectedType: Int,
        expectedSequence: Int,
        expectedFlags: Int = 0,
    ) {
        assertEquals('O'.code.toByte(), data[0])
        assertEquals('V'.code.toByte(), data[1])
        assertEquals('R'.code.toByte(), data[2])
        assertEquals('C'.code.toByte(), data[3])
        assertEquals(Protocol.VERSION, data[4])
        assertEquals(expectedType.toByte(), data[5])
        assertEquals((expectedFlags and 0xFF).toByte(), data[6])
        assertEquals((expectedFlags shr 8).toByte(), data[7])
        assertEquals(expectedSequence, wrap(data).getInt(8))
    }

    @Test
    fun imuPacketMatchesDocumentedLayout() {
        val packet = Protocol.imuPacket(
            sequence = 0x01020304,
            timestamp = 1234.5,
            quaternion = floatArrayOf(0.1f, 0.2f, 0.3f, 0.9f),
            gyroscope = floatArrayOf(1.5f, -2.5f, 3.5f),
            acceleration = floatArrayOf(0.0f, -9.81f, 0.25f),
            accuracy = 3,
            screenRotation = 2,
        )

        assertEquals(Protocol.IMU_SIZE, packet.size)
        assertHeader(packet, Protocol.TYPE_IMU, 0x01020304)

        val buffer = wrap(packet)
        assertEquals(1234.5, buffer.getDouble(12), 0.0)
        val floats = floatArrayOf(0.1f, 0.2f, 0.3f, 0.9f, 1.5f, -2.5f, 3.5f, 0.0f, -9.81f, 0.25f)
        floats.forEachIndexed { index, expected ->
            assertEquals("float $index", expected, buffer.getFloat(20 + index * 4), 0.0f)
        }

        // Tail byte packs accuracy in bits 0-1 and screen rotation in bits 2-3.
        assertEquals((3 or (2 shl 2)).toByte(), packet[60])
        assertEquals(0, packet[61].toInt())
        assertEquals(0, packet[62].toInt())
        assertEquals(0, packet[63].toInt())
    }

    @Test
    fun imuPacketMasksPackFlags() {
        val packet = Protocol.imuPacket(
            sequence = 1,
            timestamp = 0.0,
            quaternion = FloatArray(4),
            gyroscope = FloatArray(3),
            acceleration = FloatArray(3),
            accuracy = 0x7,
            screenRotation = 0x5,
        )
        // accuracy 0x7 -> 3, rotation 0x5 -> 1, combined 0b0111 = 7.
        assertEquals(7.toByte(), packet[60])
    }

    @Test
    fun writeImuReusesBuffer() {
        val buffer = ByteBuffer.allocate(Protocol.IMU_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        Protocol.writeImu(
            buffer,
            sequence = 42,
            timestamp = 7.25,
            quaternion = floatArrayOf(0f, 0f, 0f, 1f),
            gyroscope = FloatArray(3),
            acceleration = floatArrayOf(0f, 0f, 9.81f),
            accuracy = 2,
            screenRotation = 3,
        )

        val packet = buffer.array()
        assertEquals(Protocol.IMU_SIZE, packet.size)
        assertHeader(packet, Protocol.TYPE_IMU, 42)
        assertEquals(7.25, wrap(packet).getDouble(12), 0.0)
        assertEquals((2 or (3 shl 2)).toByte(), packet[60])
        assertArrayEquals(ByteArray(3), packet.copyOfRange(61, 64))
    }

    @Test
    fun imuAndPingEncodersRejectInvalidVectorLengthsAndAuthTags() {
        val quaternion = floatArrayOf(0f, 0f, 0f, 1f)
        val gyroscope = FloatArray(3)
        val acceleration = FloatArray(3)
        val wrongVectors = listOf(
            Triple(floatArrayOf(0f, 0f, 0f), gyroscope, acceleration),
            Triple(FloatArray(5), gyroscope, acceleration),
            Triple(quaternion, FloatArray(2), acceleration),
            Triple(quaternion, FloatArray(4), acceleration),
            Triple(quaternion, gyroscope, FloatArray(2)),
            Triple(quaternion, gyroscope, FloatArray(4)),
        )
        for ((q, g, a) in wrongVectors) {
            assertThrows(IllegalArgumentException::class.java) {
                Protocol.imuPacket(1, 0.0, q, g, a, 0, 0)
            }
            val buffer = ByteBuffer.allocate(Protocol.IMU_SIZE)
                .order(ByteOrder.LITTLE_ENDIAN)
            assertThrows(IllegalArgumentException::class.java) {
                Protocol.writeImu(buffer, 1, 0.0, q, g, a, 0, 0)
            }
        }

        val badAuth = ByteArray(Protocol.AUTH_SIZE - 1)
        assertThrows(IllegalArgumentException::class.java) {
            Protocol.imuPacket(
                1,
                0.0,
                quaternion,
                gyroscope,
                acceleration,
                0,
                0,
                badAuth,
            )
        }
        val buffer = ByteBuffer.allocate(Protocol.IMU_SIZE)
            .order(ByteOrder.LITTLE_ENDIAN)
        assertThrows(IllegalArgumentException::class.java) {
            Protocol.writeImu(
                buffer,
                1,
                0.0,
                quaternion,
                gyroscope,
                acceleration,
                0,
                0,
                badAuth,
            )
        }
        assertThrows(IllegalArgumentException::class.java) {
            Protocol.timePingPacket(1, 0.0, badAuth)
        }
    }

    @Test
    fun timePingMatchesDocumentedLayout() {
        val packet = Protocol.timePingPacket(sequence = 9, clientTime = 55.125)
        assertEquals(Protocol.TIME_PING_SIZE, packet.size)
        assertHeader(packet, Protocol.TYPE_TIME_PING, 9)
        assertEquals(55.125, wrap(packet).getDouble(12), 0.0)
    }

    @Test
    fun cameraPacketMatchesDocumentedLayout() {
        val payload = byteArrayOf(0, 0, 0, 1, 0x65, 0x88.toByte())
        val packet = Protocol.cameraPacket(
            sequence = 13,
            timestampSeconds = 12.5,
            width = 1280,
            height = 720,
            payload = payload,
            keyframe = true,
        )

        assertEquals(Protocol.CAMERA_HEADER_SIZE + payload.size, packet.size)
        assertHeader(
            packet,
            Protocol.TYPE_CAMERA_FRAME,
            13,
            expectedFlags = Protocol.CAMERA_FLAG_KEYFRAME,
        )
        val buffer = wrap(packet)
        assertEquals(1, buffer.getShort(6).toInt())
        assertEquals(12.5, buffer.getDouble(12), 0.0)
        assertEquals(1280, buffer.getInt(20))
        assertEquals(720, buffer.getInt(24))
        assertArrayEquals(payload, packet.copyOfRange(Protocol.CAMERA_HEADER_SIZE, packet.size))
    }

    @Test
    fun cameraPacketRejectsInvalidDimensionsAndTimestamp() {
        val payload = byteArrayOf(0, 0, 0, 1, 0x65)
        for ((width, height) in listOf(0 to 720, 1280 to 0, 15 to 720, 7681 to 720, 1280 to 4321)) {
            assertThrows(IllegalArgumentException::class.java) {
                Protocol.cameraPacket(1, 1.0, width, height, payload, true)
            }
        }
        for (timestamp in listOf(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)) {
            assertThrows(IllegalArgumentException::class.java) {
                Protocol.cameraPacket(1, timestamp, 1280, 720, payload, true)
            }
        }
    }

    @Test
    fun cameraGoldenVectorMatchesSharedPythonFile() {
        val vectors = loadGoldenVectors()
        val payload = byteArrayOf(0, 0, 0, 1, 0x65, 0x88.toByte())
        val packet = Protocol.cameraPacket(
            sequence = 13,
            timestampSeconds = 12.5,
            width = 1280,
            height = 720,
            payload = payload,
            keyframe = true,
        )
        assertArrayEquals(
            vectors.getValue("camera_frame"),
            packet,
        )
    }

    @Test
    fun goldenVectorsMatchSharedPythonAndCppFile() {
        val vectors = loadGoldenVectors()
        val auth = Protocol.authTag("test-token")
        assertEquals(Protocol.AUTH_SIZE, auth.size)

        val imu = Protocol.imuPacket(
            sequence = 0x01020304,
            timestamp = 1234.5,
            quaternion = floatArrayOf(0.1f, 0.2f, 0.3f, 0.9f),
            gyroscope = floatArrayOf(1.5f, -2.5f, 3.5f),
            acceleration = floatArrayOf(0.0f, -9.81f, 0.25f),
            accuracy = 3,
            screenRotation = 2,
        )
        assertArrayEquals(vectors.getValue("imu"), imu)
        assertArrayEquals(
            vectors.getValue("imu_auth"),
            Protocol.imuPacket(
                sequence = 0x01020304,
                timestamp = 1234.5,
                quaternion = floatArrayOf(0.1f, 0.2f, 0.3f, 0.9f),
                gyroscope = floatArrayOf(1.5f, -2.5f, 3.5f),
                acceleration = floatArrayOf(0.0f, -9.81f, 0.25f),
                accuracy = 3,
                screenRotation = 2,
                authTag = auth,
            ),
        )

        assertArrayEquals(
            vectors.getValue("time_ping"),
            Protocol.timePingPacket(sequence = 9, clientTime = 55.125),
        )
        assertArrayEquals(
            vectors.getValue("time_ping_auth"),
            Protocol.timePingPacket(sequence = 9, clientTime = 55.125, authTag = auth),
        )
    }

    @Test
    fun packetTypeRejectsBadHeaders() {
        val ping = Protocol.timePingPacket(sequence = 1, clientTime = 0.0)
        assertEquals(Protocol.TYPE_TIME_PING, Protocol.packetType(ping, ping.size))

        assertNull("short packet", Protocol.packetType(ping.copyOf(4), 4))

        val badMagic = ping.copyOf()
        badMagic[0] = 'X'.code.toByte()
        assertNull(Protocol.packetType(badMagic, badMagic.size))

        val badVersion = ping.copyOf()
        badVersion[4] = 2
        assertNull(Protocol.packetType(badVersion, badVersion.size))

        val unknownType = ping.copyOf()
        unknownType[5] = 0x7F
        assertEquals(0x7F, Protocol.packetType(unknownType, unknownType.size))
    }

    @Test
    fun timePongFieldsAreReadAtDocumentedOffsets() {
        val packet = ByteArray(Protocol.TIME_PONG_SIZE)
        val buffer = wrap(packet)
        Protocol.writeHeader(buffer, Protocol.TYPE_TIME_PONG, 3)
        buffer.putDouble(12, 111.5)
        buffer.putDouble(20, 222.75)

        assertEquals(Protocol.TYPE_TIME_PONG, Protocol.packetType(packet, packet.size))
        assertEquals(111.5, Protocol.clientTime(packet, packet.size)!!, 0.0)
        assertEquals(222.75, Protocol.serverTime(packet, packet.size)!!, 0.0)
        assertNull(Protocol.clientTime(packet, 12))
        assertNull(Protocol.serverTime(packet, 20))
    }

    private fun netFeedbackPacket(
        sequence: Int = 42,
        lossRatio: Float = 0.25f,
        reorderRatio: Float = 0.125f,
        jitterMs: Float = 18.5f,
        reorderDepth: Int = 3,
        flags: Int = Protocol.FEEDBACK_FLAG_LOSS or Protocol.FEEDBACK_FLAG_LATE,
        droppedTotal: Long = 12,
        reorderedTotal: Long = 5,
    ): ByteArray {
        val packet = ByteArray(Protocol.NET_FEEDBACK_SIZE)
        val buffer = wrap(packet)
        Protocol.writeHeader(buffer, Protocol.TYPE_NET_FEEDBACK, sequence)
        buffer.putFloat(lossRatio)
        buffer.putFloat(reorderRatio)
        buffer.putFloat(jitterMs)
        buffer.put(reorderDepth.toByte())
        buffer.put(flags.toByte())
        buffer.putShort(0)
        buffer.putInt((droppedTotal and 0xFFFFFFFFL).toInt())
        buffer.putInt((reorderedTotal and 0xFFFFFFFFL).toInt())
        return packet
    }

    @Test
    fun netFeedbackMatchesDocumentedLayoutAndLittleEndianOrder() {
        val packet = netFeedbackPacket()
        assertEquals(Protocol.NET_FEEDBACK_SIZE, packet.size)
        assertEquals(Protocol.TYPE_NET_FEEDBACK, Protocol.packetType(packet, packet.size))

        val feedback = Protocol.netFeedback(packet)
        assertEquals(42, feedback!!.sequence)
        assertEquals(0.25f, feedback.lossRatio, 0f)
        assertEquals(0.125f, feedback.reorderRatio, 0f)
        assertEquals(18.5f, feedback.jitterMs, 0f)
        assertEquals(3, feedback.reorderDepth)
        assertEquals(
            Protocol.FEEDBACK_FLAG_LOSS or Protocol.FEEDBACK_FLAG_LATE,
            feedback.flags,
        )
        assertEquals(12L, feedback.droppedTotal)
        assertEquals(5L, feedback.reorderedTotal)

        // Floats and counts are little-endian regardless of the JVM default.
        val buffer = wrap(packet)
        assertEquals(0.25f, buffer.getFloat(12), 0f)
        assertEquals(0.125f, buffer.getFloat(16), 0f)
        assertEquals(18.5f, buffer.getFloat(20), 0f)
        assertEquals(3, packet[24].toInt())
        assertEquals(Protocol.FEEDBACK_FLAG_LOSS or Protocol.FEEDBACK_FLAG_LATE, packet[25].toInt())
        assertEquals(12, buffer.getInt(28))
        assertEquals(5, buffer.getInt(32))

        val unsigned = Protocol.netFeedback(
            netFeedbackPacket(
                droppedTotal = 0xFFFFFFFFL,
                reorderedTotal = 0x80000000L,
            ),
        )!!
        assertEquals(0xFFFFFFFFL, unsigned.droppedTotal)
        assertEquals(0x80000000L, unsigned.reorderedTotal)
    }

    @Test
    fun netFeedbackRejectsMalformedPacketsAndOutOfRangeFields() {
        val valid = netFeedbackPacket()
        assertNull(Protocol.netFeedback(ByteArray(Protocol.NET_FEEDBACK_SIZE)))
        assertNull(Protocol.netFeedback(valid.copyOf(valid.size - 1)))
        assertNull(Protocol.netFeedback(valid + 0, valid.size + 1))
        assertNull(Protocol.netFeedback(valid, Protocol.NET_FEEDBACK_SIZE - 1))

        val wrongType = valid.copyOf()
        wrongType[5] = Protocol.TYPE_IMU.toByte()
        assertNull(Protocol.netFeedback(wrongType))

        val wrongMagic = valid.copyOf()
        wrongMagic[0] = 'X'.code.toByte()
        assertNull(Protocol.netFeedback(wrongMagic))

        val wrongVersion = valid.copyOf()
        wrongVersion[4] = 2
        assertNull(Protocol.netFeedback(wrongVersion))

        assertNull(Protocol.netFeedback(netFeedbackPacket(lossRatio = Float.NaN)))
        assertNull(Protocol.netFeedback(netFeedbackPacket(reorderRatio = Float.POSITIVE_INFINITY)))
        assertNull(Protocol.netFeedback(netFeedbackPacket(jitterMs = Float.NEGATIVE_INFINITY)))
        assertNull(Protocol.netFeedback(netFeedbackPacket(lossRatio = -0.01f)))
        assertNull(Protocol.netFeedback(netFeedbackPacket(lossRatio = 1.01f)))
        assertNull(Protocol.netFeedback(netFeedbackPacket(reorderRatio = -0.01f)))
        assertNull(Protocol.netFeedback(netFeedbackPacket(reorderRatio = 1.01f)))
        assertNull(Protocol.netFeedback(netFeedbackPacket(jitterMs = -1f)))
        assertNull(Protocol.netFeedback(netFeedbackPacket(reorderDepth = Protocol.MAX_REORDER_DEPTH + 1)))

        val maxDepth = Protocol.netFeedback(
            netFeedbackPacket(reorderDepth = Protocol.MAX_REORDER_DEPTH),
        )!!
        assertEquals(Protocol.MAX_REORDER_DEPTH, maxDepth.reorderDepth)
        val zeroDepth = Protocol.netFeedback(netFeedbackPacket(reorderDepth = 0))!!
        assertEquals(0, zeroDepth.reorderDepth)
    }
}
