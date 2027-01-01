package com.github.yeicor.openvrcardboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Cross-checks the phone pairing math against desktop golden vectors. */
class PairingTest {
    private val code = "123456"
    private val nonce = "00112233445566778899aabbccddeeff"
    private val nonce2 = "ffeeddccbbaa99887766554433221100"
    private val phoneId = "phone-1234"
    private val desktopId = "desktop-abcd"
    private val token = "secret-token-value"

    @Test
    fun pairingKeyMatchesDesktopPbkdf2() {
        assertEquals(
            "99b17387ba3d03187c4246371f976375" +
                "7d6d27c0587d564fcbe5a5e326a94ac5",
            PairingProtocol.toHex(PairingProtocol.pairingKey(code, nonce)),
        )
    }

    @Test
    fun unsealTokenMatchesDesktopResponse() {
        val cipher = "5a96d0f125f91eef8fca45318890450fa541"
        val proof = "00986bc712877dff25ae7f094d6a2836895a3dd3671fd295fd61fd1bebc338a7"
        assertEquals(
            token,
            PairingProtocol.unsealToken(
                cipherHex = cipher,
                proof = proof,
                code = code,
                nonce = nonce,
                nonce2 = nonce2,
                phoneId = phoneId,
                desktopId = desktopId,
            ),
        )
        assertNull(
            PairingProtocol.unsealToken(
                cipherHex = cipher,
                proof = proof,
                code = "000000",
                nonce = nonce,
                nonce2 = nonce2,
                phoneId = phoneId,
                desktopId = desktopId,
            ),
        )
        assertNull(
            PairingProtocol.unsealToken(
                cipherHex = cipher,
                proof = proof,
                code = code,
                nonce = nonce,
                nonce2 = nonce2,
                phoneId = "other-phone",
                desktopId = desktopId,
            ),
        )
        assertNull(
            PairingProtocol.unsealToken(
                cipherHex = cipher,
                proof = proof.dropLast(1) + "0",
                code = code,
                nonce = nonce,
                nonce2 = nonce2,
                phoneId = phoneId,
                desktopId = desktopId,
            ),
        )
    }

    @Test
    fun unsealTokenRejectsOversizedOrMalformedCipherHex() {
        val key = PairingProtocol.pairingKey(code, nonce)
        val oversized = "ab".repeat(PairingProtocol.MAX_CIPHER_HEX_LENGTH / 2 + 1)
        assertNull(
            PairingProtocol.unsealToken(
                key = key,
                cipherHex = oversized,
                proof = PairingProtocol.responseProof(
                    key,
                    phoneId,
                    desktopId,
                    nonce,
                    nonce2,
                    oversized,
                ),
                nonce = nonce,
                nonce2 = nonce2,
                phoneId = phoneId,
                desktopId = desktopId,
            ),
        )
        val validCipher = "5a96d0f125f91eef8fca45318890450fa541"
        assertNull(
            PairingProtocol.unsealToken(
                key = key,
                cipherHex = validCipher.dropLast(1),
                proof = PairingProtocol.responseProof(
                    key,
                    phoneId,
                    desktopId,
                    nonce,
                    nonce2,
                    validCipher.dropLast(1),
                ),
                nonce = nonce,
                nonce2 = nonce2,
                phoneId = phoneId,
                desktopId = desktopId,
            ),
        )
    }

    @Test
    fun confirmationAndAuthProofsMatchDesktop() {
        val key = PairingProtocol.pairingKey(code, nonce)
        assertEquals(
            "3898087c3b32f3eabc33898a656c00f30417aacf3e3bc0b0dc24b63fc270a501",
            PairingProtocol.confirmProof(key, phoneId, desktopId, nonce, nonce2),
        )
        assertEquals(
            "9f132f62bfcbf48b368373d9afbe91205dbe604e3e67da0007009bee0e5aba21",
            PairingProtocol.authProof(token, phoneId, desktopId, nonce),
        )
    }

    @Test
    fun randomCodesAreSixDigits() {
        repeat(20) {
            val generated = PairingProtocol.randomCode()
            assertEquals(6, generated.length)
            assertTrue(generated.all { it in '0'..'9' })
            assertEquals(32, PairingProtocol.randomHex(16).length)
        }
    }
}
