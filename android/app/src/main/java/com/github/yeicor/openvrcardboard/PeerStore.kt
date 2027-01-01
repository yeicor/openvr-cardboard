package com.github.yeicor.openvrcardboard

import android.content.Context
import android.content.SharedPreferences
import androidx.core.content.edit
import org.json.JSONObject
import java.util.UUID

/** Trusted desktop tokens persisted on the phone, keyed by desktop_id. */
class PeerStore(private val prefs: SharedPreferences) {
    data class Peer(val token: String, val name: String)

    private val lock = Any()

    fun phoneId(): String {
        synchronized(lock) {
            val existing = prefs.getString(KEY_PHONE_ID, "")?.trim().orEmpty()
            if (existing.isNotEmpty()) return existing
            val created = UUID.randomUUID().toString()
            prefs.edit { putString(KEY_PHONE_ID, created) }
            return created
        }
    }

    fun peer(desktopId: String): Peer? {
        if (desktopId.isBlank()) return null
        synchronized(lock) {
            val peers = readPeers()
            val entry = peers.optJSONObject(desktopId) ?: return null
            val token = entry.optString("token").trim()
            if (token.isEmpty()) return null
            return Peer(token, entry.optString("name").trim())
        }
    }

    fun tokenFor(desktopId: String): String = peer(desktopId)?.token.orEmpty()

    fun savePeer(desktopId: String, name: String, token: String) {
        if (desktopId.isBlank() || token.isBlank()) return
        synchronized(lock) {
            val peers = readPeers()
            peers.put(
                desktopId,
                JSONObject()
                    .put("name", name.trim().ifEmpty { "Desktop" })
                    .put("token", token),
            )
            prefs.edit { putString(KEY_PEERS, peers.toString()) }
        }
    }

    fun removePeer(desktopId: String) {
        if (desktopId.isBlank()) return
        synchronized(lock) {
            val peers = readPeers()
            if (!peers.has(desktopId)) return
            peers.remove(desktopId)
            prefs.edit { putString(KEY_PEERS, peers.toString()) }
        }
    }

    private fun readPeers(): JSONObject {
        val raw = prefs.getString(KEY_PEERS, "")?.trim().orEmpty()
        if (raw.isEmpty()) return JSONObject()
        return try {
            JSONObject(raw)
        } catch (_: Exception) {
            JSONObject()
        }
    }

    companion object {
        private const val KEY_PHONE_ID = "phone_id"
        private const val KEY_PEERS = "desktop_peers"
    }
}
