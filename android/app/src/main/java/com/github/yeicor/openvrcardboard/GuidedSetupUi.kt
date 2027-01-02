package com.github.yeicor.openvrcardboard

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

private val AppBackground = Color(0xFF0A0F15)
private val AppSurface = Color(0xFF121922)
private val AppSurfaceVariant = Color(0xFF18222E)
private val AppSurfaceHigh = Color(0xFF1B2633)
private val AppAccent = Color(0xFF6CB6FF)
private val AppAccentContainer = Color(0xFF1C3A55)
private val AppOnAccent = Color(0xFF041E33)
private val AppOnAccentContainer = Color(0xFFD5EAFF)
private val AppText = Color(0xFFF2F6FA)
private val AppMuted = Color(0xFFA8B5C4)
private val AppOutline = Color(0xFF5B6B7D)
private val AppOutlineVariant = Color(0xFF2E3C4C)
private val AppGood = Color(0xFF9FE3A5)
private val AppWarning = Color(0xFFF5C97A)
private val AppError = Color(0xFFFF7B72)

@Composable
fun OpenVrCardboardTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = darkColorScheme(
            primary = AppAccent,
            onPrimary = AppOnAccent,
            primaryContainer = AppAccentContainer,
            onPrimaryContainer = AppOnAccentContainer,
            secondary = AppGood,
            onSecondary = Color(0xFF05230D),
            tertiary = AppGood,
            background = AppBackground,
            onBackground = AppText,
            surface = AppSurface,
            onSurface = AppText,
            surfaceVariant = AppSurfaceVariant,
            onSurfaceVariant = AppMuted,
            surfaceContainer = AppBackground,
            surfaceContainerHigh = AppSurfaceHigh,
            surfaceContainerHighest = AppSurfaceHigh,
            outline = AppOutline,
            outlineVariant = AppOutlineVariant,
            error = AppError,
            onError = Color(0xFF2D0806),
        ),
        content = content,
    )
}

data class GuidedActions(
    val onModeSelected: (AppMode) -> Unit,
    val onStageChange: (SetupStage) -> Unit,
    val onStart: () -> Unit,
    val onStop: () -> Unit,
    val onShowViewer: () -> Unit,
    val onManualModeChange: (Boolean) -> Unit,
    val onHostChange: (String) -> Unit,
    val onImuPortChange: (String) -> Unit,
    val onVideoPortChange: (String) -> Unit,
    val onCameraPortChange: (String) -> Unit,
    val onSensorHzChange: (String) -> Unit,
    val onCameraFacingChange: (String) -> Unit,
    val onCameraResolutionChange: (Int) -> Unit,
    val onCameraFpsChange: (Int) -> Unit,
    val onUpdateClick: () -> Unit,
    val onFieldFocusChanged: (Boolean) -> Unit,
)

@Composable
fun GuidedSetupScreen(
    state: MainUiState,
    actions: GuidedActions,
) {
    val focusManager = LocalFocusManager.current
    var showUpdateDialog by rememberSaveable { mutableStateOf(false) }
    LaunchedEffect(state.keyboardDismissToken) {
        if (state.keyboardDismissToken > 0) focusManager.clearFocus()
    }
    val menuAlpha = if (
        state.mode == AppMode.HEADSET &&
        state.running &&
        state.videoConnected
    ) {
        0.9f
    } else {
        1f
    }
    Surface(
        modifier = Modifier.fillMaxSize(),
        color = AppBackground.copy(alpha = menuAlpha),
    ) {
        BoxWithConstraints(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 24.dp, vertical = 10.dp),
        ) {
            val wide = maxWidth >= 700.dp && maxHeight >= 300.dp
            Column(modifier = Modifier.fillMaxSize()) {
                GuidedHeader(
                    state = state,
                    onUpdateClick = { showUpdateDialog = true },
                )
                Spacer(Modifier.height(if (wide) 4.dp else 8.dp))
                StepIndicator(state.stage)
                Spacer(Modifier.height(if (wide) 6.dp else 10.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f),
                    contentAlignment = Alignment.TopCenter,
                ) {
                    BoxWithConstraints(
                        modifier = Modifier
                            .widthIn(max = 1120.dp)
                            .fillMaxWidth()
                            .fillMaxHeight(),
                    ) {
                        val sideWidth = (maxWidth * 0.31f).coerceIn(220.dp, 300.dp)
                        when (state.stage) {
                            SetupStage.USE -> UseStep(state, actions, wide, sideWidth)
                            SetupStage.CONNECT -> ConnectStep(state, actions, wide, sideWidth)
                            SetupStage.STREAM -> StreamStep(state, actions, wide, sideWidth)
                        }
                    }
                }
            }
        }
    }
    if (showUpdateDialog) {
        UpdateDialog(
            state = state,
            onUpdateClick = actions.onUpdateClick,
            onDismiss = { showUpdateDialog = false },
        )
    }
}

@Composable
private fun GuidedHeader(
    state: MainUiState,
    onUpdateClick: () -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(
            modifier = Modifier
                .size(38.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(AppAccentContainer),
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                painter = painterResource(R.drawable.ic_headset),
                contentDescription = null,
                tint = AppAccent,
                modifier = Modifier.size(22.dp),
            )
        }
        Spacer(Modifier.width(10.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = stringResource(R.string.guided_header_title),
                color = AppText,
                fontSize = 19.sp,
                fontWeight = FontWeight.Bold,
            )
            Text(
                text = stringResource(R.string.guided_header_subtitle),
                color = AppMuted,
                fontSize = 12.sp,
            )
        }
        if (state.stage != SetupStage.USE) {
            val webcam = state.mode == AppMode.WEBCAM
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(50))
                    .background(AppSurfaceHigh)
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Icon(
                    painter = painterResource(
                        if (webcam) R.drawable.ic_camera else R.drawable.ic_headset,
                    ),
                    contentDescription = null,
                    tint = AppAccent,
                    modifier = Modifier.size(15.dp),
                )
                Spacer(Modifier.width(6.dp))
                Text(
                    text = stringResource(
                        if (webcam) R.string.guided_mode_webcam_title
                        else R.string.guided_mode_headset_title,
                    ),
                    color = AppText,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
            Spacer(Modifier.width(8.dp))
        }
        UpdateChip(state = state, onClick = onUpdateClick)
        if (state.running && state.mode == AppMode.HEADSET) {
            Spacer(Modifier.width(52.dp))
        }
    }
}

@Composable
private fun UpdateChip(
    state: MainUiState,
    onClick: () -> Unit,
) {
    val action = state.updateAction
    val checkingText = stringResource(R.string.update_checking)
    val label = when (action) {
        UpdateAction.CHECK -> stringResource(
            R.string.guided_update_chip_version,
            state.version.ifBlank { "?" },
        )
        UpdateAction.DOWNLOAD -> stringResource(R.string.guided_update_chip_available)
        UpdateAction.GRANT_PERMISSION -> stringResource(R.string.guided_update_chip_finish)
        UpdateAction.RETRY_INSTALL -> stringResource(R.string.guided_update_chip_retry)
        UpdateAction.BUSY -> when {
            state.updateProgressVisible -> stringResource(
                R.string.guided_update_chip_progress,
                state.updateProgress.coerceIn(0, 100),
            )
            state.updateButtonText == checkingText ->
                stringResource(R.string.guided_update_chip_checking)
            else -> stringResource(R.string.guided_update_chip_busy)
        }
    }
    val highlighted = action != UpdateAction.CHECK
    val container = if (highlighted) AppAccentContainer else AppSurfaceHigh
    val contentColor = if (highlighted) AppAccent else AppMuted
    val shape = RoundedCornerShape(50)
    Row(
        modifier = Modifier
            .clip(shape)
            .background(container)
            .border(
                width = 1.dp,
                color = if (highlighted) AppAccent.copy(alpha = 0.55f) else AppOutlineVariant,
                shape = shape,
            )
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        when {
            action == UpdateAction.BUSY && !state.updateProgressVisible -> {
                CircularProgressIndicator(
                    modifier = Modifier.size(14.dp),
                    strokeWidth = 2.dp,
                    color = contentColor,
                )
            }
            action == UpdateAction.CHECK -> {
                Icon(
                    painter = painterResource(R.drawable.ic_check),
                    contentDescription = null,
                    tint = AppGood,
                    modifier = Modifier.size(14.dp),
                )
            }
            else -> {
                Icon(
                    painter = painterResource(R.drawable.ic_update),
                    contentDescription = null,
                    tint = contentColor,
                    modifier = Modifier.size(14.dp),
                )
            }
        }
        Spacer(Modifier.width(6.dp))
        Text(
            text = label,
            color = if (action == UpdateAction.CHECK) AppText else contentColor,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium,
        )
    }
}

@Composable
private fun UpdateDialog(
    state: MainUiState,
    onUpdateClick: () -> Unit,
    onDismiss: () -> Unit,
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = AppSurface,
        titleContentColor = AppText,
        textContentColor = AppText,
        shape = RoundedCornerShape(20.dp),
        title = {
            Column {
                Text(
                    text = stringResource(R.string.guided_updates_title),
                    color = AppText,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text = stringResource(R.string.guided_updates_subtitle, state.version),
                    color = AppMuted,
                    fontSize = 12.sp,
                )
            }
        },
        text = {
            Column {
                Text(
                    text = stringResource(R.string.guided_updates_hint),
                    color = AppMuted,
                    fontSize = 12.sp,
                    lineHeight = 17.sp,
                )
                Spacer(Modifier.height(10.dp))
                Text(
                    text = state.updateStatus,
                    color = AppText,
                    fontSize = 13.sp,
                    lineHeight = 18.sp,
                )
                if (state.updateProgressVisible) {
                    Spacer(Modifier.height(10.dp))
                    LinearProgressIndicator(
                        progress = { state.updateProgress.coerceIn(0, 100) / 100f },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(4.dp)
                            .clip(RoundedCornerShape(50)),
                        color = AppAccent,
                        trackColor = AppSurfaceVariant,
                    )
                }
            }
        },
        confirmButton = {
            Button(
                onClick = onUpdateClick,
                enabled = state.updateButtonEnabled,
                shape = RoundedCornerShape(12.dp),
            ) {
                Text(state.updateButtonText)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text(stringResource(R.string.guided_close))
            }
        },
    )
}

@Composable
private fun StepLayout(
    wide: Boolean,
    sideWidth: Dp,
    heading: @Composable () -> Unit,
    content: @Composable () -> Unit,
) {
    if (wide) {
        Row(
            modifier = Modifier.fillMaxSize(),
            horizontalArrangement = Arrangement.spacedBy(24.dp),
        ) {
            Column(
                modifier = Modifier
                    .width(sideWidth)
                    .fillMaxHeight()
                    .verticalScroll(rememberScrollState()),
            ) {
                heading()
            }
            Column(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .verticalScroll(rememberScrollState())
                    .padding(bottom = 4.dp),
            ) {
                content()
            }
        }
    } else {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(bottom = 12.dp),
        ) {
            heading()
            content()
        }
    }
}

@Composable
private fun StepIndicator(stage: SetupStage) {
    val steps = listOf(
        SetupStage.USE to stringResource(R.string.guided_step_use),
        SetupStage.CONNECT to stringResource(R.string.guided_step_connect),
        SetupStage.STREAM to stringResource(R.string.guided_step_stream),
    )
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        steps.forEachIndexed { index, (step, label) ->
            val active = index == stage.ordinal
            val done = index < stage.ordinal
            val color = when {
                active -> AppAccent
                done -> AppGood
                else -> AppOutline
            }
            Row(
                modifier = Modifier.weight(1f),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    modifier = Modifier
                        .size(24.dp)
                        .clip(CircleShape)
                        .background(
                            when {
                                active -> AppAccent
                                done -> AppGood.copy(alpha = 0.18f)
                                else -> AppSurfaceVariant
                            },
                        )
                        .border(1.dp, color, CircleShape),
                    contentAlignment = Alignment.Center,
                ) {
                    if (done) {
                        Icon(
                            painter = painterResource(R.drawable.ic_check),
                            contentDescription = null,
                            tint = AppGood,
                            modifier = Modifier.size(14.dp),
                        )
                    } else {
                        Text(
                            text = stringResource(R.string.guided_step_number, index + 1),
                            color = if (active) AppOnAccent else AppMuted,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                }
                Spacer(Modifier.width(6.dp))
                Text(
                    text = label,
                    color = if (active || done) AppText else AppMuted,
                    fontSize = 12.sp,
                    fontWeight = if (active) FontWeight.Bold else FontWeight.Normal,
                )
                if (index < steps.lastIndex) {
                    Spacer(Modifier.width(8.dp))
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .height(1.dp)
                            .background(if (done) AppGood.copy(alpha = 0.5f) else AppOutlineVariant),
                    )
                    Spacer(Modifier.width(8.dp))
                }
            }
        }
    }
}

@Composable
private fun StepHeading(title: String, subtitle: String) {
    Text(
        text = title,
        color = AppText,
        fontSize = 20.sp,
        fontWeight = FontWeight.Bold,
    )
    Spacer(Modifier.height(4.dp))
    Text(
        text = subtitle,
        color = AppMuted,
        fontSize = 13.sp,
        lineHeight = 18.sp,
    )
    Spacer(Modifier.height(12.dp))
}

@Composable
private fun UseStep(
    state: MainUiState,
    actions: GuidedActions,
    wide: Boolean,
    sideWidth: Dp,
) {
    StepLayout(
        wide = wide,
        sideWidth = sideWidth,
        heading = {
            StepHeading(
                title = stringResource(R.string.guided_use_title),
                subtitle = stringResource(R.string.guided_use_subtitle),
            )
        },
        content = {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                ModeCard(
                    modifier = Modifier.weight(1f),
                    selected = state.mode == AppMode.HEADSET,
                    icon = R.drawable.ic_headset,
                    title = stringResource(R.string.guided_mode_headset_title),
                    description = stringResource(R.string.guided_mode_headset_description),
                    onClick = { actions.onModeSelected(AppMode.HEADSET) },
                )
                ModeCard(
                    modifier = Modifier.weight(1f),
                    selected = state.mode == AppMode.WEBCAM,
                    icon = R.drawable.ic_camera,
                    title = stringResource(R.string.guided_mode_webcam_title),
                    description = stringResource(R.string.guided_mode_webcam_description),
                    onClick = { actions.onModeSelected(AppMode.WEBCAM) },
                )
            }
            if (state.mode == AppMode.WEBCAM) {
                Spacer(Modifier.height(10.dp))
                CameraQualityAccordion(state, actions)
            }
            Spacer(Modifier.height(14.dp))
            Button(
                onClick = { actions.onStageChange(SetupStage.CONNECT) },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp),
                shape = RoundedCornerShape(14.dp),
            ) {
                Text(
                    text = stringResource(R.string.guided_continue),
                    fontWeight = FontWeight.Bold,
                )
            }
        },
    )
}

@Composable
private fun ModeCard(
    modifier: Modifier,
    selected: Boolean,
    icon: Int,
    title: String,
    description: String,
    onClick: () -> Unit,
) {
    val shape = RoundedCornerShape(18.dp)
    Column(
        modifier = modifier
            .clip(shape)
            .background(if (selected) AppAccentContainer.copy(alpha = 0.55f) else AppSurface)
            .border(
                width = if (selected) 2.dp else 1.dp,
                color = if (selected) AppAccent else AppOutlineVariant,
                shape = shape,
            )
            .selectable(
                selected = selected,
                onClick = onClick,
                role = Role.RadioButton,
            )
            .padding(14.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .size(36.dp)
                    .clip(RoundedCornerShape(11.dp))
                    .background(if (selected) AppAccent else AppSurfaceHigh),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    painter = painterResource(icon),
                    contentDescription = null,
                    tint = if (selected) AppOnAccent else AppAccent,
                    modifier = Modifier.size(20.dp),
                )
            }
            Spacer(Modifier.weight(1f))
            if (selected) {
                Icon(
                    painter = painterResource(R.drawable.ic_check),
                    contentDescription = null,
                    tint = AppAccent,
                    modifier = Modifier.size(20.dp),
                )
            }
        }
        Spacer(Modifier.height(10.dp))
        Text(
            text = title,
            color = AppText,
            fontSize = 15.sp,
            fontWeight = FontWeight.Bold,
        )
        Spacer(Modifier.height(3.dp))
        Text(
            text = description,
            color = AppMuted,
            fontSize = 12.sp,
            lineHeight = 16.sp,
        )
    }
}

@Composable
private fun CameraQualityAccordion(state: MainUiState, actions: GuidedActions) {
    val resolution = state.cameraCatalog.resolutions
        .getOrNull(state.cameraResolutionIndex)
        ?: state.cameraCatalog.defaultResolution
    val fps = resolution.frameRates.getOrNull(state.cameraFpsIndex)
        ?: resolution.frameRates.firstOrNull()
        ?: CameraModes.DEFAULT_FPS
    val facingLabel = if (state.cameraFacing == CameraCatalogScanner.FACING_FRONT) {
        stringResource(R.string.camera_front)
    } else {
        stringResource(R.string.camera_rear)
    }
    AccordionCard(
        title = stringResource(R.string.guided_camera_quality_title),
        subtitle = stringResource(
            R.string.guided_camera_quality_summary,
            facingLabel,
            resolution.label,
            fps,
        ),
        initiallyExpanded = false,
    ) {
        Text(
            text = stringResource(R.string.guided_camera_facing_label),
            color = AppMuted,
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
        )
        Spacer(Modifier.height(6.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(
                selected = state.cameraFacing != CameraCatalogScanner.FACING_FRONT,
                onClick = {
                    actions.onCameraFacingChange(CameraCatalogScanner.FACING_BACK)
                },
                label = { Text(stringResource(R.string.camera_rear)) },
            )
            FilterChip(
                selected = state.cameraFacing == CameraCatalogScanner.FACING_FRONT,
                onClick = {
                    actions.onCameraFacingChange(CameraCatalogScanner.FACING_FRONT)
                },
                label = { Text(stringResource(R.string.camera_front)) },
            )
        }
        Spacer(Modifier.height(6.dp))
        Text(
            text = stringResource(R.string.camera_resolution_label),
            color = AppMuted,
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
        )
        Spacer(Modifier.height(6.dp))
        Row(
            modifier = Modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            state.cameraCatalog.resolutions.forEachIndexed { index, option ->
                FilterChip(
                    selected = index == state.cameraResolutionIndex,
                    onClick = { actions.onCameraResolutionChange(index) },
                    label = { Text(option.label) },
                )
            }
        }
        Spacer(Modifier.height(6.dp))
        Text(
            text = stringResource(R.string.camera_fps_label),
            color = AppMuted,
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
        )
        Spacer(Modifier.height(6.dp))
        Row(
            modifier = Modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            resolution.frameRates.forEachIndexed { index, rate ->
                FilterChip(
                    selected = index == state.cameraFpsIndex,
                    onClick = { actions.onCameraFpsChange(index) },
                    label = { Text(stringResource(R.string.guided_fps_value, rate)) },
                )
            }
        }
        Spacer(Modifier.height(6.dp))
        Text(
            text = stringResource(R.string.guided_camera_quality_hint),
            color = AppMuted,
            fontSize = 12.sp,
        )
    }
}

@Composable
private fun ConnectStep(
    state: MainUiState,
    actions: GuidedActions,
    wide: Boolean,
    sideWidth: Dp,
) {
    val webcam = state.mode == AppMode.WEBCAM
    StepLayout(
        wide = wide,
        sideWidth = sideWidth,
        heading = {
            StepHeading(
                title = stringResource(R.string.guided_connect_title),
                subtitle = stringResource(R.string.guided_connect_subtitle),
            )
        },
        content = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(18.dp))
                    .background(AppSurface)
                    .border(1.dp, AppOutlineVariant, RoundedCornerShape(18.dp))
                    .padding(14.dp),
            ) {
                Text(
                    text = stringResource(R.string.guided_connection_status_label),
                    color = AppMuted,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                )
                Spacer(Modifier.height(8.dp))
                ConnectionProgress(state.connectionStep)
                Spacer(Modifier.height(10.dp))
                StatusMessageBox(
                    message = state.desktopMessage,
                    tone = state.desktopTone,
                )
            }
            Spacer(Modifier.height(12.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                OutlinedButton(
                    onClick = { actions.onStageChange(SetupStage.USE) },
                    modifier = Modifier.height(48.dp),
                    shape = RoundedCornerShape(14.dp),
                    enabled = !state.connecting && !state.running,
                ) {
                    Text(stringResource(R.string.guided_back))
                }
                Button(
                    onClick = actions.onStart,
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp),
                    shape = RoundedCornerShape(14.dp),
                    enabled = state.startEnabled,
                ) {
                    Text(
                        text = stringResource(
                            if (webcam) R.string.guided_start_camera
                            else R.string.guided_start_headset,
                        ),
                        fontWeight = FontWeight.Bold,
                    )
                }
            }
            Spacer(Modifier.height(10.dp))
            AccordionCard(
                title = stringResource(R.string.guided_connection_settings_title),
                subtitle = stringResource(R.string.guided_connection_settings_summary),
                initiallyExpanded = state.manualMode,
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = stringResource(R.string.manual_mode),
                            color = AppText,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = stringResource(R.string.guided_manual_connection_hint),
                            color = AppMuted,
                            fontSize = 12.sp,
                        )
                    }
                    Switch(
                        checked = state.manualMode,
                        onCheckedChange = actions.onManualModeChange,
                    )
                }
                AnimatedVisibility(visible = state.manualMode) {
                    Column(modifier = Modifier.padding(top = 10.dp)) {
                        OutlinedTextField(
                            value = state.host,
                            onValueChange = actions.onHostChange,
                            modifier = Modifier
                                .fillMaxWidth()
                                .onFocusChanged { actions.onFieldFocusChanged(it.isFocused) },
                            label = { Text(stringResource(R.string.host_label)) },
                            placeholder = { Text("192.168.1.20") },
                            singleLine = true,
                        )
                        Spacer(Modifier.height(8.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            if (webcam) {
                                PortField(
                                    value = state.cameraPort,
                                    onValueChange = actions.onCameraPortChange,
                                    label = stringResource(R.string.camera_port_label),
                                    modifier = Modifier.weight(1f),
                                    onFocusChanged = actions.onFieldFocusChanged,
                                )
                            } else {
                                PortField(
                                    value = state.imuPort,
                                    onValueChange = actions.onImuPortChange,
                                    label = stringResource(R.string.imu_port_label),
                                    modifier = Modifier.weight(1f),
                                    onFocusChanged = actions.onFieldFocusChanged,
                                )
                                PortField(
                                    value = state.videoPort,
                                    onValueChange = actions.onVideoPortChange,
                                    label = stringResource(R.string.video_port_label),
                                    modifier = Modifier.weight(1f),
                                    onFocusChanged = actions.onFieldFocusChanged,
                                )
                                PortField(
                                    value = state.sensorHz,
                                    onValueChange = actions.onSensorHzChange,
                                    label = stringResource(R.string.sensor_hz_label),
                                    modifier = Modifier.weight(1f),
                                    onFocusChanged = actions.onFieldFocusChanged,
                                )
                            }
                        }
                        Spacer(Modifier.height(8.dp))
                        Text(
                            text = stringResource(R.string.manual_mode_hint),
                            color = AppMuted,
                            fontSize = 12.sp,
                            lineHeight = 16.sp,
                        )
                    }
                }
            }
        },
    )
}

@Composable
private fun PortField(
    value: String,
    onValueChange: (String) -> Unit,
    label: String,
    modifier: Modifier = Modifier,
    onFocusChanged: (Boolean) -> Unit = {},
) {
    OutlinedTextField(
        value = value,
        onValueChange = { next ->
            if (next.length <= 5 && next.all { it.isDigit() }) {
                onValueChange(next)
            }
        },
        modifier = modifier.onFocusChanged { onFocusChanged(it.isFocused) },
        label = { Text(label, maxLines = 1, overflow = TextOverflow.Ellipsis) },
        singleLine = true,
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
    )
}

@Composable
private fun ConnectionProgress(current: ConnectionStep) {
    val labels = listOf(
        ConnectionStep.FIND_DESKTOP to stringResource(R.string.step_find),
        ConnectionStep.PAIR to stringResource(R.string.step_pair),
        ConnectionStep.STREAM to stringResource(R.string.step_stream),
    )
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        labels.forEachIndexed { index, (step, label) ->
            val active = step == current
            val done = step.ordinal < current.ordinal
            val background = when {
                active -> AppAccentContainer
                done -> Color(0xFF17341F)
                else -> AppSurfaceVariant
            }
            val textColor = when {
                active -> AppAccent
                done -> AppGood
                else -> AppMuted
            }
            Box(
                modifier = Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(10.dp))
                    .background(background)
                    .padding(horizontal = 6.dp, vertical = 7.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = label,
                    color = textColor,
                    fontSize = 11.sp,
                    fontWeight = if (active) FontWeight.Bold else FontWeight.Medium,
                    textAlign = TextAlign.Center,
                    maxLines = 1,
                )
            }
        }
    }
}

@Composable
private fun StatusMessageBox(message: String, tone: StatusTone) {
    val container = when (tone) {
        StatusTone.ERROR -> Color(0xFF3E1B1B)
        StatusTone.WARNING -> Color(0xFF3E311B)
        StatusTone.GOOD -> Color(0xFF17341F)
        StatusTone.NEUTRAL -> AppSurfaceVariant
    }
    val accent = when (tone) {
        StatusTone.ERROR -> AppError
        StatusTone.WARNING -> AppWarning
        StatusTone.GOOD -> AppGood
        StatusTone.NEUTRAL -> AppAccent
    }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(container)
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Box(
            modifier = Modifier
                .padding(top = 5.dp)
                .size(8.dp)
                .clip(CircleShape)
                .background(accent),
        )
        Spacer(Modifier.width(9.dp))
        Text(
            text = message,
            color = AppText,
            fontSize = 12.sp,
            lineHeight = 17.sp,
        )
    }
}

@Composable
private fun StreamStep(
    state: MainUiState,
    actions: GuidedActions,
    wide: Boolean,
    sideWidth: Dp,
) {
    val webcam = state.mode == AppMode.WEBCAM
    val connecting = state.connecting || (state.busy && !state.running)
    val title: String
    val description: String
    when {
        state.running && webcam -> {
            title = stringResource(R.string.guided_stream_camera_title)
            description = stringResource(R.string.guided_stream_camera_text)
        }
        state.running -> {
            title = stringResource(R.string.guided_stream_headset_title)
            description = stringResource(R.string.guided_stream_headset_text)
        }
        connecting -> {
            title = stringResource(R.string.guided_stream_connecting_title)
            description = stringResource(R.string.guided_stream_connecting_text)
        }
        state.statusTone == StatusTone.ERROR -> {
            title = stringResource(R.string.guided_stream_problem_title)
            description = state.statusMessage
        }
        else -> {
            title = stringResource(R.string.guided_stream_idle_title)
            description = stringResource(R.string.guided_stream_idle_text)
        }
    }
    StepLayout(
        wide = wide,
        sideWidth = sideWidth,
        heading = {
            StepHeading(title = title, subtitle = description)
        },
        content = {
            if (connecting) {
                LinearProgressIndicator(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(4.dp)
                        .clip(RoundedCornerShape(50)),
                    color = AppAccent,
                    trackColor = AppSurfaceVariant,
                )
                Spacer(Modifier.height(12.dp))
            }
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(18.dp))
                    .background(AppSurface)
                    .border(1.dp, AppOutlineVariant, RoundedCornerShape(18.dp))
                    .padding(14.dp),
            ) {
                ConnectionProgress(
                    when {
                        state.running -> ConnectionStep.STREAM
                        state.connecting -> state.connectionStep
                        else -> ConnectionStep.STREAM
                    },
                )
                if (state.statusTone == StatusTone.ERROR && state.statusMessage.isNotBlank()) {
                    Spacer(Modifier.height(10.dp))
                    StatusMessageBox(state.statusMessage, StatusTone.ERROR)
                }
                Spacer(Modifier.height(10.dp))
                AccordionCard(
                    title = stringResource(R.string.guided_live_details),
                    subtitle = when {
                        state.running -> stringResource(R.string.status_title)
                        connecting -> stringResource(R.string.guided_layer_connecting_subtitle)
                        else -> stringResource(R.string.guided_layer_idle_subtitle)
                    },
                    initiallyExpanded = false,
                    nested = true,
                ) {
                    Text(
                        text = state.statusMessage.ifBlank { "—" },
                        color = AppMuted,
                        fontSize = 12.sp,
                        lineHeight = 17.sp,
                    )
                }
            }
            Spacer(Modifier.height(12.dp))
            if (state.running && !webcam) {
                OpenStereoViewButton(onClick = actions.onShowViewer)
                Spacer(Modifier.height(10.dp))
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                if (!state.running && !connecting) {
                    OutlinedButton(
                        onClick = { actions.onStageChange(SetupStage.CONNECT) },
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp),
                        shape = RoundedCornerShape(14.dp),
                    ) {
                        Text(stringResource(R.string.guided_back_to_connection))
                    }
                }
                if (state.running || connecting || state.stopEnabled) {
                    Button(
                        onClick = actions.onStop,
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp),
                        shape = RoundedCornerShape(14.dp),
                        enabled = state.stopEnabled,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = AppError,
                            contentColor = Color(0xFF2D0806),
                        ),
                    ) {
                        Text(
                            text = stringResource(R.string.stop),
                            fontWeight = FontWeight.Bold,
                        )
                    }
                } else if (state.statusTone == StatusTone.ERROR) {
                    Button(
                        onClick = actions.onStart,
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp),
                        shape = RoundedCornerShape(14.dp),
                        enabled = state.startEnabled,
                    ) {
                        Text(
                            text = stringResource(R.string.guided_try_again),
                            fontWeight = FontWeight.Bold,
                        )
                    }
                }
            }
        },
    )
}

@Composable
private fun OpenStereoViewButton(onClick: () -> Unit) {
    val pulse = remember { Animatable(0f) }
    LaunchedEffect(Unit) {
        // Bounded pulse instead of an endless animation so accessibility and
        // UiAutomator can return to an idle state once the button settles.
        repeat(3) {
            pulse.animateTo(
                targetValue = 1f,
                animationSpec = tween(
                    durationMillis = 550,
                    easing = FastOutSlowInEasing,
                ),
            )
            pulse.animateTo(
                targetValue = 0f,
                animationSpec = tween(
                    durationMillis = 550,
                    easing = FastOutSlowInEasing,
                ),
            )
        }
    }
    val scale = 1f + pulse.value * 0.03f
    val glow = 0.35f + pulse.value * 0.55f
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .graphicsLayer {
                scaleX = scale
                scaleY = scale
            },
        contentAlignment = Alignment.Center,
    ) {
        Button(
            onClick = onClick,
            modifier = Modifier
                .fillMaxWidth()
                .height(58.dp)
                .border(
                    width = 2.dp,
                    color = Color.White.copy(alpha = glow),
                    shape = RoundedCornerShape(16.dp),
                ),
            shape = RoundedCornerShape(16.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = AppAccent,
                contentColor = AppOnAccent,
            ),
            elevation = ButtonDefaults.buttonElevation(
                defaultElevation = 8.dp,
                pressedElevation = 2.dp,
            ),
        ) {
            Icon(
                painter = painterResource(R.drawable.ic_headset),
                contentDescription = null,
                tint = AppOnAccent,
                modifier = Modifier.size(22.dp),
            )
            Spacer(Modifier.width(10.dp))
            Text(
                text = stringResource(R.string.guided_show_stereo_view),
                fontSize = 16.sp,
                fontWeight = FontWeight.ExtraBold,
            )
        }
    }
}

@Composable
private fun AccordionCard(
    title: String,
    subtitle: String,
    initiallyExpanded: Boolean,
    nested: Boolean = false,
    content: @Composable () -> Unit,
) {
    var expanded by rememberSaveable(title) { mutableStateOf(initiallyExpanded) }
    LaunchedEffect(initiallyExpanded) {
        if (initiallyExpanded) expanded = true
    }
    val rotation by animateFloatAsState(
        targetValue = if (expanded) 180f else 0f,
        label = "accordionArrow",
    )
    val shape = RoundedCornerShape(if (nested) 14.dp else 18.dp)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(if (nested) AppSurfaceVariant else AppSurface)
            .border(1.dp, AppOutlineVariant, shape),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable { expanded = !expanded }
                .padding(horizontal = 14.dp, vertical = 11.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = title,
                    color = AppText,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                )
                Text(
                    text = subtitle,
                    color = AppMuted,
                    fontSize = 12.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Spacer(Modifier.width(8.dp))
            Icon(
                painter = painterResource(R.drawable.ic_expand_more),
                contentDescription = if (expanded) {
                    stringResource(R.string.guided_collapse)
                } else {
                    stringResource(R.string.guided_expand)
                },
                tint = AppMuted,
                modifier = Modifier
                    .size(22.dp)
                    .rotate(rotation),
            )
        }
        AnimatedVisibility(visible = expanded) {
            Column {
                HorizontalDivider(color = AppOutlineVariant)
                Column(modifier = Modifier.padding(14.dp)) {
                    content()
                }
            }
        }
    }
}
