package com.github.yeicor.openvrcardboard

import android.annotation.SuppressLint

/** Small application-scoped holder so sensor helpers can reach a context. */
@SuppressLint("StaticFieldLeak") // Stores applicationContext(), never an Activity.
object AppContextHolder {
    lateinit var context: android.content.Context
        private set

    fun install(context: android.content.Context) {
        this.context = context.applicationContext
    }
}
