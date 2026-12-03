package com.nnlab.pro.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nnlab.pro.EpochPoint

data class ChartSeries(val label: String, val values: List<Float>, val color: Color)

fun fmt(v: Float, digits: Int = 4): String {
    if (v.isNaN() || v.isInfinite()) return "-"
    return String.format("%.${digits}f", v)
}

fun fmtPct(v: Float): String = if (v.isNaN() || v.isInfinite()) "-" else String.format("%.1f%%", v * 100f)

fun fmtDuration(ms: Long): String {
    val s = ms / 1000.0
    return if (s < 60) String.format("%.1f sn", s) else String.format("%d dk %.0f sn", (s / 60).toInt(), s % 60)
}

fun formatDate(ts: Long): String =
    java.text.SimpleDateFormat("dd MMM HH:mm", java.util.Locale("tr", "TR")).format(java.util.Date(ts))

@Composable
fun LineChart(
    title: String,
    series: List<ChartSeries>,
    modifier: Modifier = Modifier,
    height: Int = 170
) {
    Panel(modifier = modifier.fillMaxWidth()) {
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(title.uppercase(), style = androidx.compose.material3.MaterialTheme.typography.labelSmall, color = TextDim)
            if (series.isNotEmpty()) {
                Text(
                    series.lastOrNull()?.values?.lastOrNull()?.let { fmt(it) } ?: "-",
                    style = androidx.compose.material3.MaterialTheme.typography.labelLarge,
                    color = series.last().color
                )
            }
        }
        Box(Modifier.fillMaxWidth().height(height.dp).padding(top = 10.dp)) {
            if (series.isEmpty() || series.all { it.values.isEmpty() }) {
                Text(
                    "Veri yok",
                    color = TextDim,
                    fontSize = 12.sp,
                    modifier = Modifier.align(Alignment.Center)
                )
            } else {
                val all = series.flatMap { it.values }.filter { it.isFinite() }
                var lo = all.minOrNull() ?: 0f
                var hi = all.maxOrNull() ?: 1f
                if (hi - lo < 1e-6f) {
                    val pad = if (hi == 0f) 1f else kotlin.math.abs(hi) * 0.2f
                    lo -= pad
                    hi += pad
                }
                Canvas(Modifier.fillMaxWidth().height(height.dp)) {
                    val left = 4f
                    val right = size.width - 4f
                    val top = 6f
                    val bottom = size.height - 6f
                    val h = bottom - top
                    val w = right - left
                    val grid = Color(0xFF1D2735)
                    for (i in 0..3) {
                        val y = top + h * i / 3f
                        drawLine(grid, Offset(left, y), Offset(right, y), strokeWidth = 1f)
                    }
                    series.forEach { s ->
                        val n = s.values.size
                        if (n == 0) return@forEach
                        val path = Path()
                        var started = false
                        s.values.forEachIndexed { i, raw ->
                            val v = if (raw.isFinite()) raw else lo
                            val x = if (n == 1) (left + right) / 2f else left + w * i / (n - 1).toFloat()
                            val norm = ((v - lo) / (hi - lo)).coerceIn(0f, 1f)
                            val y = bottom - norm * h
                            if (!started) {
                                path.moveTo(x, y)
                                started = true
                            } else {
                                path.lineTo(x, y)
                            }
                        }
                        drawPath(path, s.color, style = Stroke(width = 2.2f, cap = StrokeCap.Round))
                        val last = s.values.last()
                        val lx = if (n == 1) (left + right) / 2f else right
                        val ly = bottom - (((last.takeIf { it.isFinite() } ?: lo) - lo) / (hi - lo)).coerceIn(0f, 1f) * h
                        drawCircle(s.color, radius = 3.5f, center = Offset(lx, ly))
                    }
                }
            }
        }
        Row(Modifier.fillMaxWidth().padding(top = 6.dp), horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            series.forEach { s ->
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                    Box(Modifier.size(8.dp).background(s.color, RoundedCornerShape(2.dp)))
                    Text(s.label, color = TextDim, fontSize = 10.sp, fontFamily = FontFamily.Monospace)
                }
            }
        }
    }
}

@Composable
fun TrainingCharts(history: List<EpochPoint>) {
    val trainLoss = history.map { it.trainLoss }
    val valLoss = history.map { it.valLoss }
    val trainAcc = history.map { it.trainAcc }
    val valAcc = history.map { it.valAcc }
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        LineChart(
            title = "Kayıp eğrisi",
            series = listOf(
                ChartSeries("eğitim", trainLoss, Accent),
                ChartSeries("doğrulama", valLoss, Warn)
            )
        )
        LineChart(
            title = "Doğruluk eğrisi",
            series = listOf(
                ChartSeries("eğitim", trainAcc, Accent2),
                ChartSeries("doğrulama", valAcc, Color(0xFFB98CFF))
            )
        )
    }
}
