package com.nnlab.pro.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nnlab.pro.Lab
import kotlinx.coroutines.delay

enum class Screen(val label: String) {
    Dashboard("Panel"),
    Projects("Veri"),
    Builder("Model"),
    Training("Eğitim"),
    Experiments("Deneyler"),
    Settings("Ayarlar")
}

@Composable
fun NnLabApp() {
    var index by rememberSaveable { mutableIntStateOf(0) }
    val screen = Screen.entries[index]
    Scaffold(
        containerColor = Bg,
        bottomBar = { BottomNav(screen) { index = it.ordinal } }
    ) { padding ->
        Box(Modifier.fillMaxSize().padding(padding)) {
            when (screen) {
                Screen.Dashboard -> DashboardScreen { index = it.ordinal }
                Screen.Projects -> ProjectsScreen()
                Screen.Builder -> BuilderScreen()
                Screen.Training -> TrainingScreen()
                Screen.Experiments -> ExperimentsScreen { index = it.ordinal }
                Screen.Settings -> SettingsScreen()
            }
            MessageBanner(Modifier.align(Alignment.TopCenter))
        }
    }
}

@Composable
private fun MessageBanner(modifier: Modifier = Modifier) {
    val msg = Lab.message
    if (msg.isBlank()) return
    LaunchedEffect(msg) {
        delay(4500)
        Lab.dismissMessage()
    }
    Surface(
        modifier = modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp),
        color = PanelAlt,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, Border)
    ) {
        Row(
            Modifier.padding(start = 14.dp, end = 4.dp, top = 4.dp, bottom = 4.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                msg,
                style = MaterialTheme.typography.bodyMedium,
                color = TextMain,
                modifier = Modifier.weight(1f)
            )
            TextButton(onClick = { Lab.dismissMessage() }) {
                Text("KAPAT", style = MaterialTheme.typography.labelSmall, color = Accent)
            }
        }
    }
}

@Composable
private fun BottomNav(current: Screen, onSelect: (Screen) -> Unit) {
    Surface(color = PanelBg, border = BorderStroke(1.dp, Border)) {
        Row(
            Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 2.dp, vertical = 5.dp)
        ) {
            Screen.entries.forEach { s ->
                val selected = s == current
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .clickable { onSelect(s) }
                        .padding(vertical = 5.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Box(
                        Modifier
                            .width(16.dp)
                            .height(2.dp)
                            .background(if (selected) Accent else Color.Transparent, RoundedCornerShape(1.dp))
                    )
                    Spacer(Modifier.height(5.dp))
                    Text(
                        s.label,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.SansSerif,
                        color = if (selected) TextMain else TextDim,
                        maxLines = 1
                    )
                }
            }
        }
    }
}

@Composable
fun Panel(
    modifier: Modifier = Modifier,
    content: @Composable ColumnScope.() -> Unit
) {
    Surface(
        modifier = modifier,
        color = PanelBg,
        shape = RoundedCornerShape(16.dp),
        border = BorderStroke(1.dp, Border)
    ) {
        Column(
            Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            content = content
        )
    }
}

@Composable
fun ScreenHeader(kicker: String, title: String, subtitle: String? = null) {
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Text(
            kicker.uppercase(),
            style = MaterialTheme.typography.labelSmall,
            color = Accent2
        )
        Text(title, style = MaterialTheme.typography.displaySmall, color = TextMain)
        if (subtitle != null) {
            Text(subtitle, style = MaterialTheme.typography.bodyMedium, color = TextDim)
        }
    }
}

@Composable
fun SectionLabel(text: String, trailing: @Composable (() -> Unit)? = null) {
    Row(
        Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(text.uppercase(), style = MaterialTheme.typography.labelSmall, color = TextDim)
        trailing?.invoke()
    }
}

@Composable
fun Pill(text: String, color: Color = TextDim, modifier: Modifier = Modifier) {
    Surface(
        modifier = modifier,
        color = color.copy(alpha = 0.13f),
        contentColor = color,
        shape = RoundedCornerShape(999.dp),
        border = BorderStroke(1.dp, color.copy(alpha = 0.4f))
    ) {
        Text(
            text.uppercase(),
            Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
            fontSize = 9.sp,
            fontFamily = FontFamily.Monospace,
            letterSpacing = 0.8.sp
        )
    }
}

@Composable
fun KeyValue(label: String, value: String, valueColor: Color = TextMain, modifier: Modifier = Modifier) {
    Row(
        modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(label, style = MaterialTheme.typography.bodyMedium, color = TextDim)
        Spacer(Modifier.width(12.dp))
        Text(
            value,
            style = MaterialTheme.typography.bodyMedium,
            fontFamily = FontFamily.Monospace,
            color = valueColor,
            textAlign = TextAlign.End
        )
    }
}

@Composable
fun StatTile(label: String, value: String, modifier: Modifier = Modifier, color: Color = TextMain) {
    Surface(
        modifier = modifier,
        color = PanelBg,
        shape = RoundedCornerShape(14.dp),
        border = BorderStroke(1.dp, Border)
    ) {
        Column(Modifier.padding(horizontal = 12.dp, vertical = 10.dp)) {
            Text(label.uppercase(), style = MaterialTheme.typography.labelSmall, color = TextDim)
            Spacer(Modifier.height(4.dp))
            Text(value, fontFamily = FontFamily.Monospace, fontSize = 14.sp, color = color, maxLines = 1)
        }
    }
}

@Composable
fun PrimaryButton(
    text: String,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    onClick: () -> Unit
) {
    Button(
        onClick = onClick,
        modifier = modifier,
        enabled = enabled,
        shape = RoundedCornerShape(12.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = Accent,
            contentColor = Color(0xFF04101F),
            disabledContainerColor = Border,
            disabledContentColor = TextDim
        )
    ) {
        Text(text.uppercase(), style = MaterialTheme.typography.labelLarge)
    }
}

@Composable
fun GhostButton(
    text: String,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    color: Color = TextMain,
    onClick: () -> Unit
) {
    OutlinedButton(
        onClick = onClick,
        modifier = modifier,
        enabled = enabled,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, if (enabled) color.copy(alpha = 0.45f) else Border),
        colors = ButtonDefaults.outlinedButtonColors(
            contentColor = color,
            disabledContentColor = TextDim
        )
    ) {
        Text(text.uppercase(), style = MaterialTheme.typography.labelLarge)
    }
}

@Composable
fun nnFieldColors() = OutlinedTextFieldDefaults.colors(
    focusedTextColor = TextMain,
    unfocusedTextColor = TextMain,
    disabledTextColor = TextDim,
    focusedContainerColor = PanelAlt,
    unfocusedContainerColor = PanelAlt,
    disabledContainerColor = PanelBg,
    cursorColor = Accent,
    focusedBorderColor = Accent,
    unfocusedBorderColor = Border,
    disabledBorderColor = Border,
    focusedLabelColor = Accent,
    unfocusedLabelColor = TextDim
)

@Composable
fun InputField(
    label: String,
    value: String,
    onValueChange: (String) -> Unit,
    modifier: Modifier = Modifier,
    numeric: Boolean = false,
    maxLines: Int = 1,
    enabled: Boolean = true
) {
    Column(modifier, verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(label.uppercase(), style = MaterialTheme.typography.labelSmall, color = TextDim)
        OutlinedTextField(
            value = value,
            onValueChange = onValueChange,
            modifier = Modifier.fillMaxWidth(),
            enabled = enabled,
            singleLine = maxLines == 1,
            maxLines = maxLines,
            textStyle = MaterialTheme.typography.bodyMedium.copy(fontFamily = FontFamily.Monospace),
            keyboardOptions = KeyboardOptions(
                keyboardType = if (numeric) KeyboardType.Decimal else KeyboardType.Text
            ),
            shape = RoundedCornerShape(10.dp),
            colors = nnFieldColors()
        )
    }
}

@Composable
fun DropdownField(
    label: String,
    options: List<String>,
    selected: String,
    modifier: Modifier = Modifier,
    onSelect: (String) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }
    Column(modifier, verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(label.uppercase(), style = MaterialTheme.typography.labelSmall, color = TextDim)
        Box {
            OutlinedButton(
                onClick = { expanded = true },
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(10.dp),
                border = BorderStroke(1.dp, Border),
                colors = ButtonDefaults.outlinedButtonColors(contentColor = TextMain)
            ) {
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(selected, fontFamily = FontFamily.Monospace, fontSize = 12.sp)
                    Text("▾", color = TextDim)
                }
            }
            DropdownMenu(
                expanded = expanded,
                onDismissRequest = { expanded = false },
                modifier = Modifier.background(PanelAlt)
            ) {
                options.forEach { option ->
                    DropdownMenuItem(
                        text = {
                            Text(
                                option,
                                fontFamily = FontFamily.Monospace,
                                fontSize = 12.sp,
                                color = if (option == selected) Accent else TextMain
                            )
                        },
                        onClick = {
                            expanded = false
                            onSelect(option)
                        }
                    )
                }
            }
        }
    }
}

@Composable
fun ProgressBar(fraction: Float, modifier: Modifier = Modifier, color: Color = Accent) {
    val f = fraction.coerceIn(0f, 1f)
    Box(
        modifier.fillMaxWidth().height(6.dp)
            .background(Border, RoundedCornerShape(3.dp))
    ) {
        if (f > 0f) {
            Box(
                Modifier.fillMaxWidth(f).height(6.dp)
                    .background(color, RoundedCornerShape(3.dp))
            )
        }
    }
}

@Composable
fun EmptyState(text: String, action: String? = null, onAction: (() -> Unit)? = null) {
    Column(
        Modifier.fillMaxWidth().padding(vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(text, style = MaterialTheme.typography.bodyMedium, color = TextDim, textAlign = TextAlign.Center)
        if (action != null && onAction != null) {
            GhostButton(action, onClick = onAction)
        }
    }
}

fun statusColor(status: String): Color = when (status) {
    "completed" -> Accent2
    "stopped" -> Warn
    "error" -> Danger
    "running", "epoch", "starting" -> Accent
    else -> TextDim
}
