package com.github.yeicor.openvrcardboard

import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.SocketAddress
import java.net.SocketTimeoutException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.ArrayDeque
import java.util.LinkedHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Low-latency RTP/UDP wire format shared with `desktop/openvrcardboard/rtp_transport.py`.
 *
 * Every fragmented frame is carried in standard 12-byte RTP datagrams with an
 * application 12-byte fragment header, optional XOR parity (fragment index ==
 * fragment count), and a trailing 16-byte pairing-token authenticator.  IMU
 * samples use RTP payload type 98 with the 52-byte IMU payload.  Control
 * datagrams (payload type 99) carry NACKs, keyframe requests and receiver
 * reports used for adaptive FEC, reorder depth and bitrate.
 */
object RtpTransport {
    const val VERSION = 2
    const val HEADER_SIZE = 12
    const val FRAGMENT_HEADER_SIZE = 12
    const val NACK_HEADER_SIZE = 8
    const val REPORT_SIZE = 24
    const val MTU = 1200
    const val PAYLOAD_VIDEO = 96
    const val PAYLOAD_CAMERA = 97
    const val PAYLOAD_IMU = 98
    const val PAYLOAD_CONTROL = 99
    const val CONTROL_NACK = 1
    const val CONTROL_KEYFRAME_REQUEST = 2
    const val CONTROL_REPORT = 3
    const val IMU_PAYLOAD_SIZE = 52
    const val IMU_RTP_SSRC = 0x4F565243 // "OVRC"
    const val MAX_FRAME_BYTES = 64 * 1024 * 1024

    fun packRtp(
        payloadType: Int,
        sequence: Int,
        timestamp: Int,
        ssrc: Int,
        payload: ByteArray,
        marker: Boolean = false,
        auth: ByteArray = ByteArray(0),
    ): ByteArray {
        val packet = ByteArray(HEADER_SIZE + payload.size + auth.size)
        val buffer = ByteBuffer.wrap(packet).order(ByteOrder.BIG_ENDIAN)
        buffer.put((VERSION shl 6).toByte())
        buffer.put(((if (marker) 0x80 else 0) or (payloadType and 0x7F)).toByte())
        buffer.putShort((sequence and 0xFFFF).toShort())
        buffer.putInt(timestamp)
        buffer.putInt(ssrc)
        buffer.put(payload)
        buffer.put(auth)
        return packet
    }

    fun unpackRtp(data: ByteArray, authLength: Int = 0): RtpPacket {
        require(authLength >= 0) { "invalid auth length" }
        if (data.size < HEADER_SIZE || data.size < HEADER_SIZE + authLength) {
            throw RtpException("truncated RTP packet")
        }
        val first = data[0].toInt() and 0xFF
        val second = data[1].toInt() and 0xFF
        if ((first ushr 6) != VERSION) throw RtpException("unsupported RTP version")
        if ((first and 0x20) != 0) throw RtpException("RTP padding is not supported")
        if ((first and 0x10) != 0) throw RtpException("RTP header extensions are not supported")
        val csrcCount = first and 0x0F
        val headerSize = HEADER_SIZE + 4 * csrcCount
        val end = data.size - authLength
        if (end < headerSize) throw RtpException("RTP packet smaller than header")
        val buffer = ByteBuffer.wrap(data).order(ByteOrder.BIG_ENDIAN)
        buffer.position(2)
        val sequence = buffer.short.toInt() and 0xFFFF
        val timestamp = buffer.int
        val ssrc = buffer.int
        return RtpPacket(
            payloadType = second and 0x7F,
            sequence = sequence,
            timestamp = timestamp,
            ssrc = ssrc,
            payload = data.copyOfRange(headerSize, end),
            marker = (second and 0x80) != 0,
            auth = if (authLength > 0) data.copyOfRange(end, data.size) else ByteArray(0),
        )
    }

    fun packFragmentHeader(
        frameId: Int,
        frameSize: Int,
        fragmentIndex: Int,
        fragmentCount: Int,
    ): ByteArray {
        val header = ByteArray(FRAGMENT_HEADER_SIZE)
        val buffer = ByteBuffer.wrap(header).order(ByteOrder.BIG_ENDIAN)
        buffer.putInt(frameId)
        buffer.putInt(frameSize)
        buffer.putShort((fragmentIndex and 0xFFFF).toShort())
        buffer.putShort((fragmentCount and 0xFFFF).toShort())
        return header
    }

    fun unpackFragmentHeader(payload: ByteArray): FragmentHeader {
        if (payload.size < FRAGMENT_HEADER_SIZE) {
            throw RtpException("truncated fragment header")
        }
        val buffer = ByteBuffer.wrap(payload).order(ByteOrder.BIG_ENDIAN)
        val frameId = buffer.int
        val frameSize = buffer.int
        val index = buffer.short.toInt() and 0xFFFF
        val count = buffer.short.toInt() and 0xFFFF
        if (count < 1 || index > count) throw RtpException("invalid fragment index")
        if (frameSize <= 0 || frameSize > MAX_FRAME_BYTES) {
            throw RtpException("invalid frame size")
        }
        return FragmentHeader(frameId, frameSize, index, count)
    }

    fun packNackControl(frameId: Int, missing: List<Int>): ByteArray {
        require(missing.isNotEmpty()) { "NACK needs at least one fragment" }
        require(missing.size <= 0xFFFF) { "too many fragments in one NACK" }
        val packet = ByteArray(NACK_HEADER_SIZE + 2 * missing.size)
        val buffer = ByteBuffer.wrap(packet).order(ByteOrder.BIG_ENDIAN)
        buffer.put(CONTROL_NACK.toByte())
        buffer.put(0)
        buffer.putShort(missing.size.toShort())
        buffer.putInt(frameId)
        for (index in missing) buffer.putShort((index and 0xFFFF).toShort())
        return packet
    }

    fun packKeyframeRequest(frameId: Int = 0): ByteArray {
        val packet = ByteArray(NACK_HEADER_SIZE)
        val buffer = ByteBuffer.wrap(packet).order(ByteOrder.BIG_ENDIAN)
        buffer.put(CONTROL_KEYFRAME_REQUEST.toByte())
        buffer.put(0)
        buffer.putShort(0)
        buffer.putInt(frameId)
        return packet
    }

    fun packReportControl(report: RtpReport): ByteArray {
        val packet = ByteArray(REPORT_SIZE)
        val buffer = ByteBuffer.wrap(packet).order(ByteOrder.BIG_ENDIAN)
        buffer.put(CONTROL_REPORT.toByte())
        buffer.put(0)
        buffer.putShort(report.flags.coerceIn(0, 0xFFFF).toShort())
        buffer.putFloat(report.lossRatio.coerceIn(0f, 1f))
        buffer.putFloat(report.reorderRatio.coerceIn(0f, 1f))
        buffer.putFloat(report.jitterMs.coerceIn(0f, 10000f))
        buffer.putShort(report.reorderDepth.coerceIn(1, 8).toShort())
        buffer.putShort(report.fecPercent.coerceIn(0, 100).toShort())
        buffer.putInt(report.targetBitrateKbps)
        return packet
    }

    fun parseControl(payload: ByteArray): RtpControl {
        if (payload.size < NACK_HEADER_SIZE) throw RtpException("truncated RTP control packet")
        val buffer = ByteBuffer.wrap(payload).order(ByteOrder.BIG_ENDIAN)
        val kind = buffer.get().toInt() and 0xFF
        buffer.get()
        val detail = buffer.short.toInt() and 0xFFFF
        return when (kind) {
            CONTROL_NACK -> {
                if (detail == 0 || payload.size != NACK_HEADER_SIZE + 2 * detail) {
                    throw RtpException("invalid NACK packet")
                }
                val frameId = buffer.int
                val missing = ArrayList<Int>(detail)
                while (buffer.remaining() >= 2) {
                    missing.add(buffer.short.toInt() and 0xFFFF)
                }
                RtpControl(CONTROL_NACK, frameId = frameId, missing = missing)
            }
            CONTROL_KEYFRAME_REQUEST -> {
                if (payload.size != NACK_HEADER_SIZE) {
                    throw RtpException("invalid keyframe request packet")
                }
                RtpControl(CONTROL_KEYFRAME_REQUEST, frameId = buffer.int)
            }
            CONTROL_REPORT -> {
                if (payload.size != REPORT_SIZE) throw RtpException("invalid receiver report packet")
                val flags = detail
                val loss = buffer.float
                val reorder = buffer.float
                val jitter = buffer.float
                val depth = buffer.short.toInt() and 0xFFFF
                val fec = buffer.short.toInt() and 0xFFFF
                val bitrate = buffer.int
                if (!loss.isFinite() || !reorder.isFinite() || !jitter.isFinite()) {
                    throw RtpException("non-finite receiver report")
                }
                if (loss !in 0f..1f || reorder !in 0f..1f) {
                    throw RtpException("receiver report ratio out of range")
                }
                if (jitter < 0f || depth !in 1..8) {
                    throw RtpException("receiver report value out of range")
                }
                RtpControl(
                    CONTROL_REPORT,
                    flags = flags,
                    lossRatio = loss,
                    reorderRatio = reorder,
                    jitterMs = jitter,
                    reorderDepth = depth,
                    fecPercent = fec,
                    targetBitrateKbps = bitrate,
                )
            }
            else -> throw RtpException("unknown RTP control type $kind")
        }
    }

    fun packRtpImu(
        sequence: Int,
        timestamp: Double,
        quaternion: FloatArray,
        gyroscope: FloatArray,
        acceleration: FloatArray,
        accuracy: Int,
        screenRotation: Int,
        authTag: ByteArray = ByteArray(0),
        ssrc: Int = IMU_RTP_SSRC,
        rtpTimestamp: Int = sequence,
    ): ByteArray {
        require(quaternion.size == 4 && gyroscope.size == 3 && acceleration.size == 3) {
            "invalid IMU vector length"
        }
        require(authTag.isEmpty() || authTag.size == Protocol.AUTH_SIZE) {
            "invalid auth tag length ${authTag.size}"
        }
        val payload = ByteBuffer.allocate(IMU_PAYLOAD_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        payload.putDouble(timestamp)
        for (value in quaternion) payload.putFloat(value)
        for (value in gyroscope) payload.putFloat(value)
        for (value in acceleration) payload.putFloat(value)
        val tail = ((accuracy and 0x03) or ((screenRotation and 0x03) shl 2)).toByte()
        payload.put(tail)
        payload.put(0)
        payload.put(0)
        payload.put(0)
        return packRtp(
            PAYLOAD_IMU,
            sequence and 0xFFFF,
            rtpTimestamp,
            ssrc,
            payload.array(),
            auth = authTag,
        )
    }

    fun isRtpImu(data: ByteArray): Boolean =
        data.size >= HEADER_SIZE &&
            ((data[0].toInt() and 0xFF) ushr 6) == VERSION &&
            ((data[1].toInt() and 0xFF) and 0x7F) == PAYLOAD_IMU

    fun parseRtpImu(data: ByteArray): Triple<Int, ByteArray, ByteArray> {
        if (!isRtpImu(data)) throw RtpException("not an RTP IMU packet")
        val packet = unpackRtp(data, 0)
        if (packet.payloadType != PAYLOAD_IMU) throw RtpException("not an RTP IMU packet")
        return when (packet.payload.size) {
            IMU_PAYLOAD_SIZE -> Triple(
                packet.sequence,
                packet.payload,
                ByteArray(0),
            )
            IMU_PAYLOAD_SIZE + Protocol.AUTH_SIZE -> Triple(
                packet.sequence,
                packet.payload.copyOfRange(0, IMU_PAYLOAD_SIZE),
                packet.payload.copyOfRange(
                    IMU_PAYLOAD_SIZE,
                    IMU_PAYLOAD_SIZE + Protocol.AUTH_SIZE,
                ),
            )
            else -> throw RtpException("invalid RTP IMU payload size")
        }
    }

    internal fun chunkSize(mtu: Int, authLength: Int): Int {
        val chunk = mtu - HEADER_SIZE - FRAGMENT_HEADER_SIZE - authLength
        require(chunk >= 64) { "RTP MTU is too small" }
        return chunk
    }

    internal fun xorChunks(frame: ByteArray, chunkSize: Int, count: Int): ByteArray {
        val parity = ByteArray(chunkSize)
        for (index in 0 until count) {
            val start = index * chunkSize
            val length = min(chunkSize, max(0, frame.size - start))
            for (offset in 0 until length) {
                parity[offset] = (parity[offset].toInt() xor frame[start + offset].toInt()).toByte()
            }
        }
        return parity
    }

    internal fun unsigned32(value: Int): Long = value.toLong() and 0xFFFFFFFFL
}

class RtpException(message: String) : IllegalArgumentException(message)

data class RtpPacket(
    val payloadType: Int,
    val sequence: Int,
    val timestamp: Int,
    val ssrc: Int,
    val payload: ByteArray,
    val marker: Boolean = false,
    val auth: ByteArray = ByteArray(0),
)

data class FragmentHeader(
    val frameId: Int,
    val frameSize: Int,
    val fragmentIndex: Int,
    val fragmentCount: Int,
)

data class RtpControl(
    val controlType: Int,
    val frameId: Int = 0,
    val missing: List<Int> = emptyList(),
    val flags: Int = 0,
    val lossRatio: Float = 0f,
    val reorderRatio: Float = 0f,
    val jitterMs: Float = 0f,
    val reorderDepth: Int = 1,
    val fecPercent: Int = 0,
    val targetBitrateKbps: Int = 0,
)

data class RtpReport(
    val lossRatio: Float = 0f,
    val reorderRatio: Float = 0f,
    val jitterMs: Float = 0f,
    val reorderDepth: Int = 1,
    val fecPercent: Int = 0,
    val targetBitrateKbps: Int = 40000,
    val flags: Int = 0,
)

class AdaptiveRtpController(
    initialBitrateKbps: Int = 40000,
    minBitrateKbps: Int = 1000,
    maxBitrateKbps: Int = 200000,
) {
    val minBitrateKbps: Int = max(100, minBitrateKbps)
    val maxBitrateKbps: Int = max(this.minBitrateKbps, maxBitrateKbps)
    var targetBitrateKbps: Int = this.maxBitrateKbps.coerceAtMost(
        max(this.minBitrateKbps, initialBitrateKbps),
    )
        private set
    var reorderDepth: Int = 1
        private set
    var fecPercent: Int = 0
        private set

    fun update(lossRatio: Float, reorderRatio: Float, jitterMs: Float): RtpReport {
        val loss = lossRatio.coerceIn(0f, 1f)
        val reorder = reorderRatio.coerceIn(0f, 1f)
        val jitter = max(0f, jitterMs)
        var bitrate = targetBitrateKbps.toDouble()
        bitrate = when {
            loss >= 0.15f -> bitrate * 0.70
            loss >= 0.05f -> bitrate * 0.85
            loss >= 0.01f -> bitrate * 0.95
            loss <= 0.002f && jitter < 10f -> bitrate * 1.05 + 100
            else -> bitrate
        }
        targetBitrateKbps = bitrate.toInt().coerceIn(minBitrateKbps, maxBitrateKbps)
        reorderDepth = when {
            reorder >= 0.02f || jitter >= 30f -> 4
            reorder >= 0.002f || jitter >= 12f -> 2
            else -> 1
        }
        fecPercent = when {
            loss >= 0.05f -> 25
            loss >= 0.01f -> 10
            loss >= 0.002f || jitter >= 20f -> 5
            else -> 0
        }
        return RtpReport(
            lossRatio = loss,
            reorderRatio = reorder,
            jitterMs = jitter,
            reorderDepth = reorderDepth,
            fecPercent = fecPercent,
            targetBitrateKbps = targetBitrateKbps,
        )
    }
}

class RtpFragmentSender(
    private val sink: (ByteArray) -> Unit,
    val payloadType: Int,
    token: String = "",
    ssrc: Int = RtpTransport.IMU_RTP_SSRC,
    mtu: Int = RtpTransport.MTU,
    fec: Boolean = true,
    cacheFrames: Int = 64,
    cacheBytes: Int = 16 * 1024 * 1024,
    private val onReport: ((RtpReport) -> Unit)? = null,
    private val onKeyframeRequest: ((Int) -> Unit)? = null,
) {
    private val auth: ByteArray = Protocol.authTag(token)
    val authLength: Int get() = auth.size
    private val ssrcValue = ssrc
    private val mtuValue = mtu
    private val cacheFramesLimit = max(1, cacheFrames)
    private val cacheBytesLimit = max(1, cacheBytes)
    private val lock = Any()
    private var rtpSequence = 0
    private var controlSequence = 0
    private val cache = LinkedHashMap<Int, CachedFrame>()
    private var cacheBytesUsed = 0
    @Volatile
    var fec: Boolean = fec
    @Volatile
    var lastReport: RtpReport? = null
        private set
    var framesSent: Int = 0
        private set
    var fragmentsSent: Int = 0
        private set
    var retransmits: Int = 0
        private set
    var bytesSent: Long = 0
        private set
    var reportsReceived: Int = 0
        private set
    var lastFrameId: Int = 0
        private set

    private data class CachedFrame(
        val frame: ByteArray,
        val chunkSize: Int,
        val fragmentCount: Int,
        val timestamp: Int,
        val payloadType: Int,
        val frameId: Int,
        var parity: ByteArray?,
    )

    private fun nextSequenceLocked(): Int {
        val value = rtpSequence
        rtpSequence = (rtpSequence + 1) and 0xFFFF
        return value
    }

    private fun fragmentPayload(
        cached: CachedFrame,
        index: Int,
        parity: ByteArray?,
    ): ByteArray {
        val header = RtpTransport.packFragmentHeader(
            cached.frameId,
            cached.frame.size,
            index,
            cached.fragmentCount,
        )
        val data = if (index == cached.fragmentCount) {
            parity ?: RtpTransport.xorChunks(
                cached.frame,
                cached.chunkSize,
                cached.fragmentCount,
            )
        } else {
            val start = index * cached.chunkSize
            val end = min(cached.frame.size, start + cached.chunkSize)
            cached.frame.copyOfRange(start, end)
        }
        return header + data
    }

    private fun sendFragmentLocked(
        cached: CachedFrame,
        index: Int,
        parity: ByteArray? = null,
    ) {
        val sequence = nextSequenceLocked()
        val payload = fragmentPayload(cached, index, parity)
        val packet = RtpTransport.packRtp(
            cached.payloadType,
            sequence,
            cached.timestamp,
            ssrcValue,
            payload,
            marker = index == cached.fragmentCount,
            auth = auth,
        )
        sink(packet)
        fragmentsSent += 1
        bytesSent += packet.size
    }

    @Synchronized
    fun sendFrame(
        frame: ByteArray,
        frameId: Int,
        timestamp: Int? = null,
        fecOverride: Boolean? = null,
    ): Int {
        if (frame.isEmpty()) return 0
        val chunkSize = RtpTransport.chunkSize(mtuValue, auth.size)
        val count = (frame.size + chunkSize - 1) / chunkSize
        if (count > 0xFFFF) throw RtpException("frame needs too many fragments")
        val stamp = timestamp ?: frameId
        val useFec = fecOverride ?: fec
        val parity = if (useFec) RtpTransport.xorChunks(frame, chunkSize, count) else null
        val cached = CachedFrame(
            frame = frame,
            chunkSize = chunkSize,
            fragmentCount = count,
            timestamp = stamp,
            payloadType = payloadType,
            frameId = frameId,
            parity = parity,
        )
        synchronized(lock) {
            storeCacheLocked(cached)
            lastFrameId = frameId
            for (index in 0 until count) {
                sendFragmentLocked(cached, index, parity)
            }
            if (parity != null) sendFragmentLocked(cached, count, parity)
            framesSent += 1
            return count + if (parity != null) 1 else 0
        }
    }

    private fun storeCacheLocked(cached: CachedFrame) {
        cache.remove(cached.frameId)?.let { cacheBytesUsed -= it.frame.size }
        cache[cached.frameId] = cached
        cacheBytesUsed += cached.frame.size
        while (cache.size > cacheFramesLimit ||
            (cacheBytesUsed > cacheBytesLimit && cache.size > 1)
        ) {
            val iterator = cache.entries.iterator()
            if (!iterator.hasNext()) break
            val oldest = iterator.next()
            iterator.remove()
            cacheBytesUsed -= oldest.value.frame.size
        }
    }

    fun clearCache() {
        synchronized(lock) {
            cache.clear()
            cacheBytesUsed = 0
        }
    }

    fun sendControl(payload: ByteArray) {
        val sequence: Int
        synchronized(lock) { sequence = nextSequenceLocked() }
        val packet = RtpTransport.packRtp(
            RtpTransport.PAYLOAD_CONTROL,
            sequence,
            0,
            ssrcValue,
            payload,
            auth = auth,
        )
        sink(packet)
    }

    fun handleControl(data: ByteArray): RtpControl? {
        val packet = try {
            RtpTransport.unpackRtp(data, auth.size)
        } catch (_: Exception) {
            return null
        }
        if (auth.isNotEmpty()) {
            if (!MessageDigest.isEqual(auth, packet.auth)) return null
        } else if (packet.auth.isNotEmpty()) {
            return null
        }
        if (packet.payloadType != RtpTransport.PAYLOAD_CONTROL) return null
        val control = try {
            RtpTransport.parseControl(packet.payload)
        } catch (_: Exception) {
            return null
        }
        var report: RtpReport? = null
        var keyframe: Int? = null
        synchronized(lock) {
            when (control.controlType) {
                RtpTransport.CONTROL_NACK -> {
                    val cached = cache[control.frameId]
                    if (cached != null) {
                        val parity = if (cached.fragmentCount in control.missing) {
                            cached.parity ?: RtpTransport.xorChunks(
                                cached.frame,
                                cached.chunkSize,
                                cached.fragmentCount,
                            ).also { cached.parity = it }
                        } else {
                            null
                        }
                        for (index in control.missing) {
                            if (index in 0..cached.fragmentCount) {
                                try {
                                    sendFragmentLocked(cached, index, parity)
                                    retransmits += 1
                                } catch (_: Exception) {
                                    break
                                }
                            }
                        }
                    }
                }
                RtpTransport.CONTROL_KEYFRAME_REQUEST -> {
                    keyframe = control.frameId
                }
                RtpTransport.CONTROL_REPORT -> {
                    reportsReceived += 1
                    val parsed = RtpReport(
                        lossRatio = control.lossRatio,
                        reorderRatio = control.reorderRatio,
                        jitterMs = control.jitterMs,
                        reorderDepth = control.reorderDepth,
                        fecPercent = control.fecPercent,
                        targetBitrateKbps = control.targetBitrateKbps,
                        flags = control.flags,
                    )
                    lastReport = parsed
                    report = parsed
                    fec = control.fecPercent > 0
                }
            }
        }
        report?.let { callback ->
            try {
                onReport?.invoke(callback)
            } catch (_: Exception) {
            }
        }
        keyframe?.let { frameId ->
            try {
                onKeyframeRequest?.invoke(frameId)
            } catch (_: Exception) {
            }
        }
        return control
    }
}

class RtpFragmentReceiver(
    val payloadType: Int,
    token: String = "",
    mtu: Int = RtpTransport.MTU,
    ssrc: Int = RtpTransport.IMU_RTP_SSRC,
    private val controlSender: ((ByteArray, Any?) -> Unit)? = null,
    frameTimeoutS: Double = 0.15,
    gapTimeoutS: Double = 0.08,
    nackDelayS: Double = 0.025,
    nackIntervalS: Double = 0.05,
    maxNackAttempts: Int = 3,
    maxAssemblies: Int = 16,
    initialBitrateKbps: Int = 40000,
    private val requestKeyframeOnDrop: Boolean = true,
    private val onFrameLost: ((Int) -> Unit)? = null,
) {
    private val auth: ByteArray = Protocol.authTag(token)
    val authLength: Int get() = auth.size
    private val mtuValue = mtu
    private val ssrcValue = ssrc
    private val frameTimeout = max(0.02, frameTimeoutS)
    private val gapTimeout = max(0.01, gapTimeoutS)
    private val nackDelay = max(0.0, nackDelayS)
    private val nackInterval = max(0.005, nackIntervalS)
    private val maxNackAttemptsValue = max(0, maxNackAttempts)
    private val maxAssembliesValue = max(1, maxAssemblies)
    private val lock = Any()
    private val assemblies = LinkedHashMap<Int, Assembly>()
    private val completed = LinkedHashMap<Int, ByteArray>()
    private var nextExpected: Int? = null
    private var gapSince: Double? = null
    private var source: Any? = null
    private var controlSequence = 0
    private var reportSequence = 0
    private val controller = AdaptiveRtpController(initialBitrateKbps = initialBitrateKbps)
    private var lastKeyframeRequest = Double.NEGATIVE_INFINITY
    private var lastRtpSequence: Int? = null
    private var lastArrival: Double? = null
    private var lastInterval: Double? = null
    private var jitterMs: Double = 0.0

    var packetsReceived: Int = 0
        private set
    var bytesReceived: Long = 0
        private set
    var fragmentsReceived: Int = 0
        private set
    var duplicateFragments: Int = 0
        private set
    var reorderedFragments: Int = 0
        private set
    var authFailures: Int = 0
        private set
    var framesCompleted: Int = 0
        private set
    var framesDropped: Int = 0
        private set
    var fecRecovered: Int = 0
        private set
    var nacksSent: Int = 0
        private set
    var reportsSent: Int = 0
        private set
    var lastFrameId: Int = 0
        private set
    var lastCompleteAt: Double = 0.0
        private set

    private var windowReceived = 0
    private var windowLost = 0
    private var windowReordered = 0

    private data class Assembly(
        val frameId: Int,
        val frameSize: Int,
        val fragmentCount: Int,
        val parts: MutableMap<Int, ByteArray> = HashMap(),
        val created: Double,
        var lastUpdate: Double,
        var parity: ByteArray? = null,
        var lastNack: Double = Double.NEGATIVE_INFINITY,
        var nackAttempts: Int = 0,
        var maxIndex: Int = -1,
    )

    private fun nextControlSequenceLocked(): Int {
        val value = controlSequence
        controlSequence = (controlSequence + 1) and 0xFFFF
        return value
    }

    private fun sendControlLocked(payload: ByteArray, target: Any?) {
        val callback = controlSender ?: return
        val sequence = nextControlSequenceLocked()
        val packet = RtpTransport.packRtp(
            RtpTransport.PAYLOAD_CONTROL,
            sequence,
            reportSequence,
            ssrcValue,
            payload,
            auth = auth,
        )
        try {
            callback(packet, target ?: source)
        } catch (_: Exception) {
        }
    }

    fun sendNack(frameId: Int, missing: List<Int>, source: Any? = null) {
        if (missing.isEmpty()) return
        synchronized(lock) {
            sendControlLocked(RtpTransport.packNackControl(frameId, missing), source)
            nacksSent += 1
        }
    }

    private fun maybeRequestKeyframeLocked(frameId: Int, now: Double) {
        if (!requestKeyframeOnDrop) return
        if (now - lastKeyframeRequest < 1.0) return
        lastKeyframeRequest = now
        sendControlLocked(RtpTransport.packKeyframeRequest(frameId), source)
    }

    private fun chunkSizeFor(assembly: Assembly): Int? {
        if (assembly.fragmentCount <= 1) return assembly.frameSize
        for ((index, data) in assembly.parts) {
            if (index < assembly.fragmentCount - 1) return data.size
        }
        val last = assembly.parts[assembly.fragmentCount - 1] ?: return null
        if (assembly.frameSize > last.size) return assembly.frameSize - last.size
        return null
    }

    private fun tryCompleteLocked(assembly: Assembly, now: Double): ByteArray? {
        val count = assembly.fragmentCount
        val missing = (0 until count).filter { it !in assembly.parts }
        if (missing.isNotEmpty()) {
            if (missing.size != 1 || assembly.parity == null) return null
            val chunkSize = chunkSizeFor(assembly) ?: return null
            if (chunkSize <= 0) return null
            val missingIndex = missing[0]
            val parity = assembly.parity!!
            val recovered = ByteArray(chunkSize)
            val copyLength = min(chunkSize, parity.size)
            System.arraycopy(parity, 0, recovered, 0, copyLength)
            for (data in assembly.parts.values) {
                // Every fragment chunk is independently XORed at offset 0.
                val limit = min(data.size, chunkSize)
                for (offset in 0 until limit) {
                    recovered[offset] = (recovered[offset].toInt() xor data[offset].toInt()).toByte()
                }
            }
            val finalParts = if (missingIndex == count - 1) {
                val remaining = assembly.frameSize - chunkSize * (count - 1)
                if (remaining < 0 || remaining > chunkSize) return null
                recovered.copyOfRange(0, remaining)
            } else {
                recovered
            }
            assembly.parts[missingIndex] = finalParts
            fecRecovered += 1
        }
        if ((0 until count).any { it !in assembly.parts }) return null
        val frame = ByteArray(assembly.frameSize)
        var offset = 0
        for (index in 0 until count) {
            val part = assembly.parts[index] ?: return null
            if (offset + part.size > frame.size) return null
            System.arraycopy(part, 0, frame, offset, part.size)
            offset += part.size
        }
        if (offset != assembly.frameSize) return null
        assemblies.remove(assembly.frameId)
        framesCompleted += 1
        lastCompleteAt = now
        lastFrameId = assembly.frameId
        return frame
    }

    private fun drainCompletedLocked(out: MutableList<ByteArray>, now: Double) {
        var expected = nextExpected
        if (expected == null) {
            if (completed.isEmpty()) return
            val frameId = completed.keys.minByOrNull { RtpTransport.unsigned32(it) } ?: return
            val frame = completed.remove(frameId) ?: return
            out.add(frame)
            expected = frameId + 1
            nextExpected = expected
            gapSince = now
        }
        while (true) {
            val frame = completed.remove(expected) ?: break
            out.add(frame)
            expected += 1
            nextExpected = expected
            gapSince = null
        }
        if (completed.isNotEmpty() && gapSince == null) gapSince = now
    }

    private fun storeCompletedLocked(
        frameId: Int,
        frame: ByteArray,
        now: Double,
        out: MutableList<ByteArray>,
    ) {
        if (nextExpected == null) nextExpected = frameId
        val expected = nextExpected!!
        if (frameId == expected) {
            out.add(frame)
            nextExpected = frameId + 1
            gapSince = null
            drainCompletedLocked(out, now)
            return
        }
        val distance = (RtpTransport.unsigned32(frameId) - RtpTransport.unsigned32(expected)) and 0xFFFFFFFFL
        if (distance < 0x80000000L) {
            if (distance > 64) {
                framesDropped += 1
                return
            }
            completed[frameId] = frame
            if (gapSince == null) gapSince = now
        } else {
            framesDropped += 1
        }
    }

    private fun dropAssemblyLocked(
        assembly: Assembly,
        now: Double,
        out: MutableList<ByteArray>,
    ) {
        assemblies.remove(assembly.frameId)
        if (completed.containsKey(assembly.frameId)) return
        val missing = assembly.fragmentCount - assembly.parts.size
        if (missing > 0) {
            framesDropped += 1
            windowLost += max(1, missing)
            maybeRequestKeyframeLocked(assembly.frameId, now)
            try {
                onFrameLost?.invoke(assembly.frameId)
            } catch (_: Exception) {
            }
        }
        if (nextExpected != null && assembly.frameId == nextExpected) {
            val nextIds = completed.keys.filter { id ->
                val dist = (RtpTransport.unsigned32(id) - RtpTransport.unsigned32(assembly.frameId)) and 0xFFFFFFFFL
                dist < 0x80000000L
            }
            if (nextIds.isNotEmpty()) {
                val nextId = nextIds.minByOrNull { id ->
                    (RtpTransport.unsigned32(id) - RtpTransport.unsigned32(assembly.frameId)) and 0xFFFFFFFFL
                }!!
                nextExpected = nextId
                gapSince = null
                drainCompletedLocked(out, now)
            } else {
                nextExpected = assembly.frameId + 1
                gapSince = null
            }
        }
    }

    private fun updateJitterLocked(sequence: Int, now: Double) {
        val previousArrival = lastArrival
        if (previousArrival != null) {
            val interval = max(0.0, now - previousArrival)
            val previousInterval = lastInterval
            if (previousInterval != null) {
                val delta = abs(interval - previousInterval) * 1000.0
                jitterMs = if (jitterMs > 0.0) 0.9 * jitterMs + 0.1 * delta else delta
            }
            lastInterval = interval
        }
        lastArrival = now
        val previousSequence = lastRtpSequence
        if (previousSequence != null) {
            val delta = (sequence - previousSequence) and 0xFFFF
            if (delta == 0 || delta >= 0x8000) {
                reorderedFragments += 1
                windowReordered += 1
            }
        }
        lastRtpSequence = sequence
    }

    fun addDatagram(
        data: ByteArray,
        now: Double = monotonicSeconds(),
        source: Any? = null,
    ): List<ByteArray> {
        val packet = try {
            RtpTransport.unpackRtp(data, auth.size)
        } catch (_: Exception) {
            return emptyList()
        }
        if (auth.isNotEmpty()) {
            if (!MessageDigest.isEqual(auth, packet.auth)) {
                synchronized(lock) { authFailures += 1 }
                return emptyList()
            }
        } else if (packet.auth.isNotEmpty()) {
            synchronized(lock) { authFailures += 1 }
            return emptyList()
        }
        if (packet.payloadType != payloadType) return emptyList()
        val out = ArrayList<ByteArray>()
        synchronized(lock) {
            packetsReceived += 1
            bytesReceived += data.size
            if (source != null) this.source = source
            updateJitterLocked(packet.sequence, now)
            val header = try {
                RtpTransport.unpackFragmentHeader(packet.payload)
            } catch (_: Exception) {
                return out
            }
            val fragmentData = packet.payload.copyOfRange(
                RtpTransport.FRAGMENT_HEADER_SIZE,
                packet.payload.size,
            )
            var assembly = assemblies[header.frameId]
            if (assembly == null) {
                val expected = nextExpected
                if (expected != null) {
                    val distance = (RtpTransport.unsigned32(header.frameId) -
                        RtpTransport.unsigned32(expected)) and 0xFFFFFFFFL
                    if (distance >= 0x80000000L) return out
                }
                if (assemblies.size >= maxAssembliesValue) {
                    val oldest = assemblies.values.minByOrNull { it.created }
                    if (oldest != null) dropAssemblyLocked(oldest, now, out)
                }
                assembly = Assembly(
                    frameId = header.frameId,
                    frameSize = header.frameSize,
                    fragmentCount = header.fragmentCount,
                    created = now,
                    lastUpdate = now,
                )
                assemblies[header.frameId] = assembly
            } else if (assembly.frameSize != header.frameSize ||
                assembly.fragmentCount != header.fragmentCount
            ) {
                return out
            }
            if (header.fragmentIndex == header.fragmentCount) {
                if (assembly.parity != null) {
                    duplicateFragments += 1
                    windowReceived += 1
                    return out
                }
                assembly.parity = fragmentData
                fragmentsReceived += 1
                windowReceived += 1
            } else {
                if (assembly.parts.containsKey(header.fragmentIndex)) {
                    duplicateFragments += 1
                    windowReceived += 1
                    return out
                }
                if (header.fragmentIndex < assembly.maxIndex) {
                    reorderedFragments += 1
                    windowReordered += 1
                } else {
                    assembly.maxIndex = header.fragmentIndex
                }
                assembly.parts[header.fragmentIndex] = fragmentData
                fragmentsReceived += 1
                windowReceived += 1
            }
            assembly.lastUpdate = now
            val frame = tryCompleteLocked(assembly, now)
            if (frame != null) {
                storeCompletedLocked(header.frameId, frame, now, out)
            } else {
                maybeNackLocked(assembly, now)
            }
            drainCompletedLocked(out, now)
        }
        return out
    }

    private fun maybeNackLocked(assembly: Assembly, now: Double) {
        if (maxNackAttemptsValue <= 0) return
        if (now - assembly.lastUpdate < nackDelay) return
        if (assembly.nackAttempts >= maxNackAttemptsValue) return
        if (now - assembly.lastNack < nackInterval) return
        val missing = (0 until assembly.fragmentCount).filter { it !in assembly.parts }
        if (missing.isEmpty()) return
        assembly.lastNack = now
        assembly.nackAttempts += 1
        sendControlLocked(
            RtpTransport.packNackControl(assembly.frameId, missing),
            source,
        )
        nacksSent += 1
    }

    fun poll(
        now: Double = monotonicSeconds(),
        source: Any? = null,
    ): List<ByteArray> {
        val out = ArrayList<ByteArray>()
        synchronized(lock) {
            if (source != null) this.source = source
            for (assembly in assemblies.values.toList()) {
                if (now - assembly.created >= frameTimeout) {
                    dropAssemblyLocked(assembly, now, out)
                } else {
                    maybeNackLocked(assembly, now)
                }
            }
            val gap = gapSince
            if (gap != null && completed.isNotEmpty() && now - gap >= gapTimeout) {
                val expected = nextExpected
                if (expected != null) {
                    val nextIds = completed.keys.filter { id ->
                        val dist = (RtpTransport.unsigned32(id) -
                            RtpTransport.unsigned32(expected)) and 0xFFFFFFFFL
                        dist < 0x80000000L
                    }
                    if (nextIds.isNotEmpty()) {
                        nextExpected = nextIds.minByOrNull { id ->
                            (RtpTransport.unsigned32(id) -
                                RtpTransport.unsigned32(expected)) and 0xFFFFFFFFL
                        }
                        gapSince = null
                        drainCompletedLocked(out, now)
                    }
                }
            }
            drainCompletedLocked(out, now)
        }
        return out
    }

    fun buildReport(now: Double = monotonicSeconds(), resetWindow: Boolean = false): RtpReport {
        synchronized(lock) {
            val received = windowReceived
            val lost = windowLost
            val reordered = windowReordered
            val total = received + lost
            val loss = if (total > 0) lost.toFloat() / total else 0f
            val reorder = if (received > 0) reordered.toFloat() / received else 0f
            val report = controller.update(loss, reorder, jitterMs.toFloat())
            if (resetWindow) {
                windowReceived = 0
                windowLost = 0
                windowReordered = 0
            }
            return report
        }
    }

    fun buildReportDatagram(
        now: Double = monotonicSeconds(),
        resetWindow: Boolean = true,
    ): ByteArray {
        val report = buildReport(now, resetWindow)
        synchronized(lock) {
            reportSequence += 1
            val sequence = nextControlSequenceLocked()
            reportsSent += 1
            return RtpTransport.packRtp(
                RtpTransport.PAYLOAD_CONTROL,
                sequence,
                reportSequence,
                ssrcValue,
                RtpTransport.packReportControl(report),
                auth = auth,
            )
        }
    }

    fun stats(): Map<String, Any> = synchronized(lock) {
        mapOf(
            "packets_received" to packetsReceived,
            "bytes_received" to bytesReceived,
            "fragments_received" to fragmentsReceived,
            "duplicate_fragments" to duplicateFragments,
            "reordered_fragments" to reorderedFragments,
            "auth_failures" to authFailures,
            "frames_completed" to framesCompleted,
            "frames_dropped" to framesDropped,
            "fec_recovered" to fecRecovered,
            "nacks_sent" to nacksSent,
            "jitter_ms" to jitterMs,
            "pending_frames" to assemblies.size,
            "completed_frames" to completed.size,
        )
    }

    private fun monotonicSeconds(): Double = System.nanoTime() / 1e9
}

/**
 * UDP socket wrapper around [RtpFragmentReceiver]. It replies to the source
 * of the latest valid datagram with NACKs/reports and periodically sends
 * receiver reports for adaptation.
 */
class RtpUdpReceiver(
    payloadType: Int,
    token: String = "",
    private val allowedAddress: InetAddress? = null,
    private val onFrame: (ByteArray) -> Unit,
    initialBitrateKbps: Int = 40000,
    private val reportIntervalS: Double = 0.5,
    private val frameTimeoutS: Double = 0.15,
    requestKeyframeOnDrop: Boolean = true,
    onFrameLost: ((Int) -> Unit)? = null,
    private val socket: DatagramSocket = DatagramSocket(null),
) {
    private val lock = Any()
    private val receiver = RtpFragmentReceiver(
        payloadType = payloadType,
        token = token,
        controlSender = { data, target ->
            val address = target as? SocketAddress
            if (address != null) {
                synchronized(lock) {
                    if (!socket.isClosed) {
                        socket.send(DatagramPacket(data, data.size, address))
                    }
                }
            }
        },
        frameTimeoutS = frameTimeoutS,
        initialBitrateKbps = initialBitrateKbps,
        requestKeyframeOnDrop = requestKeyframeOnDrop,
        onFrameLost = onFrameLost,
    )
    private val running = AtomicBoolean(false)
    private var thread: Thread? = null
    private var lastReportAt = 0.0
    @Volatile
    private var lastSource: InetSocketAddress? = null

    val localPort: Int
        get() = socket.localPort

    private fun startSocket(): Boolean {
        return try {
            socket.reuseAddress = true
            socket.bind(InetSocketAddress(0))
            try {
                socket.receiveBufferSize = max(socket.receiveBufferSize, 4 * 1024 * 1024)
            } catch (_: Exception) {
            }
            socket.soTimeout = 20
            true
        } catch (_: Exception) {
            try {
                socket.close()
            } catch (_: Exception) {
            }
            false
        }
    }

    fun start(): Boolean {
        if (running.getAndSet(true)) return true
        if (!startSocket()) {
            running.set(false)
            return false
        }
        val worker = Thread({ receiveLoop() }, "openvrcardboard-rtp-receive").apply {
            isDaemon = true
        }
        thread = worker
        try {
            worker.start()
        } catch (_: Exception) {
            running.set(false)
            try {
                socket.close()
            } catch (_: Exception) {
            }
            thread = null
            return false
        }
        return true
    }

    private fun receiveLoop() {
        val buffer = ByteArray(4096)
        try {
            while (running.get()) {
                val now = System.nanoTime() / 1e9
                var receivedAny = false
                try {
                    val packet = DatagramPacket(buffer, buffer.size)
                    socket.receive(packet)
                    val address = packet.address
                    if (allowedAddress == null || address == allowedAddress) {
                        val source = InetSocketAddress(address, packet.port)
                        lastSource = source
                        val data = buffer.copyOfRange(0, packet.length)
                        for (frame in receiver.addDatagram(data, now, source)) {
                            deliver(frame)
                        }
                        receivedAny = true
                    }
                } catch (_: SocketTimeoutException) {
                } catch (_: IOException) {
                    if (!running.get()) break
                }
                val pollNow = System.nanoTime() / 1e9
                for (frame in receiver.poll(pollNow, lastSource)) {
                    deliver(frame)
                }
                val source = lastSource
                if (source != null && pollNow - lastReportAt >= max(0.05, reportIntervalS)) {
                    lastReportAt = pollNow
                    val report = receiver.buildReportDatagram(pollNow)
                    try {
                        synchronized(lock) {
                            if (!socket.isClosed) {
                                socket.send(DatagramPacket(report, report.size, source))
                            }
                        }
                    } catch (_: Exception) {
                    }
                }
                if (!receivedAny) {
                    // Receive timeout already bounded the loop; this branch
                    // keeps the code explicit for transports that return
                    // immediately with no data.
                }
            }
        } finally {
            running.set(false)
        }
    }

    private fun deliver(frame: ByteArray) {
        try {
            onFrame(frame)
        } catch (_: Exception) {
        }
    }

    fun stop() {
        if (!running.getAndSet(false)) return
        try {
            socket.close()
        } catch (_: Exception) {
        }
        val worker = thread
        if (worker != null && worker !== Thread.currentThread()) {
            try {
                worker.join(500)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        thread = null
    }

    fun stats(): Map<String, Any> = receiver.stats()
}

/**
 * UDP socket wrapper around [RtpFragmentSender] with a control-receive thread
 * for NACK retransmission, keyframe requests and receiver reports.
 */
class RtpUdpSender(
    destination: InetSocketAddress,
    payloadType: Int,
    token: String = "",
    fec: Boolean = true,
    private val onReport: ((RtpReport) -> Unit)? = null,
    private val onKeyframeRequest: ((Int) -> Unit)? = null,
) {
    private val destination: InetSocketAddress = destination
    private val socket = DatagramSocket(null).apply {
        reuseAddress = true
        bind(InetSocketAddress(0))
        try {
            sendBufferSize = max(sendBufferSize, 4 * 1024 * 1024)
        } catch (_: Exception) {
        }
        soTimeout = 20
    }
    private val lock = Any()
    private val running = AtomicBoolean(false)
    private var thread: Thread? = null
    @Volatile
    var lastControlAtNanos: Long = 0L
        private set
    @Volatile
    var lastControl: RtpControl? = null
        private set

    val sender = RtpFragmentSender(
        sink = { data ->
            synchronized(lock) {
                if (!socket.isClosed) {
                    socket.send(DatagramPacket(data, data.size, destination))
                }
            }
        },
        payloadType = payloadType,
        token = token,
        fec = fec,
        onReport = onReport,
        onKeyframeRequest = onKeyframeRequest,
    )

    val localPort: Int
        get() = socket.localPort

    fun start(): Boolean {
        if (running.getAndSet(true)) return true
        val worker = Thread({ receiveLoop() }, "openvrcardboard-rtp-control").apply {
            isDaemon = true
        }
        thread = worker
        return try {
            worker.start()
            true
        } catch (_: Exception) {
            running.set(false)
            thread = null
            false
        }
    }

    private fun receiveLoop() {
        val buffer = ByteArray(4096)
        while (running.get()) {
            try {
                val packet = DatagramPacket(buffer, buffer.size)
                socket.receive(packet)
                val data = buffer.copyOfRange(0, packet.length)
                val control = sender.handleControl(data)
                if (control != null) {
                    lastControlAtNanos = System.nanoTime()
                    lastControl = control
                }
            } catch (_: SocketTimeoutException) {
            } catch (_: IOException) {
                if (!running.get()) break
            } catch (_: Exception) {
            }
        }
    }

    fun sendFrame(frame: ByteArray, frameId: Int, timestamp: Int? = null): Int =
        sender.sendFrame(frame, frameId, timestamp)

    fun sendControl(payload: ByteArray) {
        sender.sendControl(payload)
    }

    fun hasRecentFeedback(nowNanos: Long = System.nanoTime(), timeoutMs: Long = 1500L): Boolean {
        val last = lastControlAtNanos
        return last != 0L && nowNanos - last <= timeoutMs * 1_000_000L
    }

    fun close() {
        if (!running.getAndSet(false)) {
            try {
                socket.close()
            } catch (_: Exception) {
            }
            return
        }
        try {
            socket.close()
        } catch (_: Exception) {
        }
        val worker = thread
        if (worker != null && worker !== Thread.currentThread()) {
            try {
                worker.join(500)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        thread = null
    }
}
