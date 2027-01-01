package com.github.yeicor.openvrcardboard

import java.security.MessageDigest
import java.security.SecureRandom
import javax.crypto.Mac
import javax.crypto.SecretKeyFactory
import javax.crypto.spec.PBEKeySpec
import javax.crypto.spec.SecretKeySpec

/**
 * Mutual phone/desktop pairing cryptography.
 *
 * The phone generates a six-digit code and a random nonce. The desktop shows
 * the same code for approval, derives a one-time key with PBKDF2-HMAC-SHA256,
 * encrypts its random bearer token with an HMAC-SHA256 keystream and proves
 * the response with an HMAC. The phone verifies that proof, installs the
 * token and sends back a confirmation HMAC before the desktop trusts it.
 *
 * This object stays free of Android imports so the JVM unit tests can verify
 * it against the desktop implementation.
 */
object PairingProtocol {
    const val VERSION = 2
    const val ITERATIONS = 120_000
    const val DEFAULT_CONTROL_PORT = 39103
    const val MAX_TOKEN_LENGTH = 256
    // A 256-character token can occupy four UTF-8 bytes per character, and
    // each byte is two hex digits. Reject oversized ciphertext before
    // allocating the hex decode or keystream buffers.
    const val MAX_CIPHER_HEX_LENGTH = MAX_TOKEN_LENGTH * 4 * 2

    private val random = SecureRandom()

    fun randomHex(bytes: Int): String {
        val raw = ByteArray(bytes)
        random.nextBytes(raw)
        return toHex(raw)
    }

    fun randomCode(): String =
        String.format(java.util.Locale.ROOT, "%06d", random.nextInt(1_000_000))

    fun toHex(bytes: ByteArray): String {
        val digits = "0123456789abcdef"
        val out = CharArray(bytes.size * 2)
        for (index in bytes.indices) {
            val value = bytes[index].toInt() and 0xFF
            out[index * 2] = digits[value ushr 4]
            out[index * 2 + 1] = digits[value and 0x0F]
        }
        return String(out)
    }

    fun fromHex(text: String?): ByteArray? {
        if (text == null || text.length % 2 != 0) return null
        if (text.any { it !in '0'..'9' && it !in 'a'..'f' && it !in 'A'..'F' }) {
            return null
        }
        val out = ByteArray(text.length / 2)
        for (index in out.indices) {
            val high = Character.digit(text[index * 2], 16)
            val low = Character.digit(text[index * 2 + 1], 16)
            if (high < 0 || low < 0) return null
            out[index] = ((high shl 4) or low).toByte()
        }
        return out
    }

    fun mac(key: ByteArray, message: String): ByteArray {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(key, "HmacSHA256"))
        return mac.doFinal(message.toByteArray(Charsets.UTF_8))
    }

    fun macHex(key: ByteArray, message: String): String = toHex(mac(key, message))

    fun pairingKey(code: String, nonceHex: String): ByteArray {
        val salt = fromHex(nonceHex)
            ?: throw IllegalArgumentException("invalid pairing nonce")
        val spec = PBEKeySpec(code.toCharArray(), salt, ITERATIONS, 256)
        val factory = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256")
        return factory.generateSecret(spec).encoded
    }

    fun tokenKeystream(key: ByteArray, nonce: String, length: Int): ByteArray {
        val out = ByteArray(length)
        var offset = 0
        var counter = 0
        while (offset < length) {
            val block = mac(key, "ovrc-token|$nonce|$counter")
            val take = minOf(block.size, length - offset)
            System.arraycopy(block, 0, out, offset, take)
            offset += take
            counter += 1
        }
        return out
    }

    fun responseProof(
        key: ByteArray,
        phoneId: String,
        desktopId: String,
        nonce: String,
        nonce2: String,
        cipherHex: String,
    ): String = macHex(
        key,
        "ovrc-pair-response|$phoneId|$desktopId|$nonce|$nonce2|$cipherHex",
    )

    fun confirmProof(
        key: ByteArray,
        phoneId: String,
        desktopId: String,
        nonce: String,
        nonce2: String,
    ): String = macHex(
        key,
        "ovrc-pair-confirm|$phoneId|$desktopId|$nonce|$nonce2",
    )

    fun authProof(
        token: String,
        phoneId: String,
        desktopId: String,
        nonce: String,
    ): String = macHex(
        token.toByteArray(Charsets.UTF_8),
        "ovrc-auth|$phoneId|$desktopId|$nonce",
    )

    /**
     * Verify the desktop's pairing response and decrypt the bearer token.
     * Returns null for any malformed or unauthenticated response.
     */
    fun unsealToken(
        cipherHex: String,
        proof: String,
        code: String,
        nonce: String,
        nonce2: String,
        phoneId: String,
        desktopId: String,
    ): String? {
        return try {
            val key = pairingKey(code, nonce)
            unsealToken(
                key = key,
                cipherHex = cipherHex,
                proof = proof,
                nonce = nonce,
                nonce2 = nonce2,
                phoneId = phoneId,
                desktopId = desktopId,
            )
        } catch (_: Exception) {
            null
        }
    }

    /** Same as [unsealToken] when the caller already derived the pairing key. */
    fun unsealToken(
        key: ByteArray,
        cipherHex: String,
        proof: String,
        nonce: String,
        nonce2: String,
        phoneId: String,
        desktopId: String,
    ): String? {
        return try {
            if (
                cipherHex.isEmpty() ||
                cipherHex.length > MAX_CIPHER_HEX_LENGTH ||
                cipherHex.length % 2 != 0
            ) {
                return null
            }
            val expected = responseProof(key, phoneId, desktopId, nonce, nonce2, cipherHex)
            if (!MessageDigest.isEqual(
                    expected.toByteArray(Charsets.UTF_8),
                    proof.toByteArray(Charsets.UTF_8),
                )
            ) {
                return null
            }
            val cipher = fromHex(cipherHex) ?: return null
            val stream = tokenKeystream(key, nonce2, cipher.size)
            val raw = ByteArray(cipher.size)
            for (index in cipher.indices) {
                raw[index] = (cipher[index].toInt() xor stream[index].toInt()).toByte()
            }
            val token = String(raw, Charsets.UTF_8)
            if (token.isEmpty() || token.length > MAX_TOKEN_LENGTH) null else token
        } catch (_: Exception) {
            null
        }
    }
}
