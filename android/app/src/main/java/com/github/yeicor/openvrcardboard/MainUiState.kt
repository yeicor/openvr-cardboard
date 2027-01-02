package com.github.yeicor.openvrcardboard

import androidx.lifecycle.ViewModel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

enum class AppMode {
    HEADSET,
    WEBCAM,
}

enum class SetupStage {
    USE,
    CONNECT,
    STREAM,
}

enum class StatusTone {
    NEUTRAL,
    GOOD,
    WARNING,
    ERROR,
}

enum class UpdateAction {
    CHECK,
    DOWNLOAD,
    GRANT_PERMISSION,
    RETRY_INSTALL,
    BUSY,
}

/** Complete UI state for the guided Android setup flow. */
data class MainUiState(
    val mode: AppMode = AppMode.HEADSET,
    val stage: SetupStage = SetupStage.USE,
    val manualMode: Boolean = false,
    val host: String = "",
    val imuPort: String = "39101",
    val videoPort: String = "8765",
    val cameraPort: String = "8766",
    val sensorHz: String = "120",
    val cameraFacing: String = CameraCatalogScanner.FACING_BACK,
    val cameraCatalog: CameraCatalog = CameraModes.fallbackCatalog,
    val cameraResolutionIndex: Int = 0,
    val cameraFpsIndex: Int = 0,
    val desktopMessage: String = "",
    val desktopTone: StatusTone = StatusTone.NEUTRAL,
    val connectionStep: ConnectionStep = ConnectionStep.FIND_DESKTOP,
    val statusMessage: String = "",
    val statusTone: StatusTone = StatusTone.NEUTRAL,
    val busy: Boolean = false,
    val running: Boolean = false,
    val connecting: Boolean = false,
    val videoConnected: Boolean = false,
    val startEnabled: Boolean = true,
    val stopEnabled: Boolean = false,
    val version: String = "",
    val updateStatus: String = "",
    val updateButtonText: String = "",
    val updateButtonEnabled: Boolean = true,
    val updateProgressVisible: Boolean = false,
    val updateProgress: Int = 0,
    val updateAction: UpdateAction = UpdateAction.CHECK,
    val keyboardDismissToken: Int = 0,
)

class MainViewModel : ViewModel() {
    private val _state = MutableStateFlow(MainUiState())
    val state: StateFlow<MainUiState> = _state.asStateFlow()

    fun update(transform: (MainUiState) -> MainUiState) {
        _state.update(transform)
    }
}
