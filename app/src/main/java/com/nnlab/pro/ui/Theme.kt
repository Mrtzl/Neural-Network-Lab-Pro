package com.nnlab.pro.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

val Bg = Color(0xFF0B0F14)
val PanelBg = Color(0xFF121821)
val PanelAlt = Color(0xFF171F2A)
val Border = Color(0xFF223044)
val TextMain = Color(0xFFE8EFF7)
val TextDim = Color(0xFF8FA0B5)
val Accent = Color(0xFF5B8CFF)
val Accent2 = Color(0xFF39D2B4)
val Warn = Color(0xFFFFB454)
val Danger = Color(0xFFFF6B7A)

private val scheme = darkColorScheme(
    primary = Accent,
    onPrimary = Color(0xFF04101F),
    primaryContainer = Color(0xFF1B2B4A),
    onPrimaryContainer = TextMain,
    secondary = Accent2,
    onSecondary = Color(0xFF04140F),
    tertiary = Warn,
    background = Bg,
    onBackground = TextMain,
    surface = PanelBg,
    onSurface = TextMain,
    surfaceVariant = PanelAlt,
    onSurfaceVariant = TextDim,
    outline = Border,
    error = Danger,
    onError = Color(0xFF1A0407)
)

private val typography = Typography(
    displaySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 30.sp,
        letterSpacing = (-0.6).sp
    ),
    headlineSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 22.sp,
        letterSpacing = (-0.3).sp
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 18.sp
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 15.sp
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontSize = 15.sp,
        lineHeight = 22.sp
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontSize = 13.sp,
        lineHeight = 19.sp
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontSize = 11.sp,
        lineHeight = 16.sp
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        letterSpacing = 0.6.sp
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontSize = 10.sp,
        letterSpacing = 0.8.sp
    )
)

@Composable
fun NnLabTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = scheme,
        typography = typography,
        content = content
    )
}
