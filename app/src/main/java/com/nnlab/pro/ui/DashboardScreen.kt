package com.nnlab.pro.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nnlab.pro.Lab
import com.nnlab.pro.ModelSpec

fun layerSummary(spec: ModelSpec): String = spec.layers.joinToString("  ›  ") { l ->
    if (l.type == "linear") "L${l.inDim}→${l.outDim}" else l.type.uppercase()
}

@Composable
fun DashboardScreen(onNavigate: (Screen) -> Unit) {
    val info = Lab.datasetInfo
    val spec = Lab.modelSpec
    val built = Lab.modelHandle != 0L
    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp, 14.dp, 16.dp, 24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item {
            ScreenHeader("NNLab Pro", "Merkez", "Cihaz üzerinde eğitim • tamamen çevrimdışı")
        }
        item {
            Panel {
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(Modifier.weight(1f)) {
                        Text("MOTOR", style = MaterialTheme.typography.labelSmall, color = TextDim)
                        Text(
                            Lab.engineVersion,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 12.sp,
                            color = TextMain
                        )
                    }
                    Pill("ÇEVRİMDIŞI", Accent2)
                }
            }
        }
        item {
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                StatTile(
                    "Model",
                    if (built) "Hazır" else "Yok",
                    Modifier.weight(1f),
                    if (built) Accent2 else TextDim
                )
                StatTile(
                    "Veri",
                    info?.samples?.toString() ?: "Yok",
                    Modifier.weight(1f),
                    if (info != null) TextMain else TextDim
                )
                StatTile(
                    "Parametre",
                    spec.paramCount().toString(),
                    Modifier.weight(1f)
                )
            }
        }
        item {
            Panel {
                SectionLabel("Veri Seti") {
                    if (info != null) Pill(info.type.uppercase(), Accent2)
                }
                if (info == null) {
                    EmptyState(
                        "Henüz veri yüklenmedi. CSV veya MNIST veri seti içe aktarın.",
                        "Veri İçe Aktar"
                    ) { onNavigate(Screen.Projects) }
                } else {
                    KeyValue("Ad", info.name)
                    KeyValue("Örnek", info.samples.toString())
                    KeyValue("Özellik", info.features.toString())
                    KeyValue("Sınıf", info.classes.toString())
                    KeyValue("Ölçekleyici", info.scaler)
                }
            }
        }
        item {
            Panel {
                SectionLabel("Model") {
                    Pill(if (built) "DERLENDİ" else "TASLAK", if (built) Accent2 else Warn)
                }
                KeyValue("Ad", spec.name)
                KeyValue("Görev", if (spec.task == "classification") "Sınıflandırma" else "Regresyon")
                KeyValue("Katman", spec.layers.size.toString())
                KeyValue("Parametre", spec.paramCount().toString())
                if (spec.layers.isNotEmpty()) {
                    Text(layerSummary(spec), style = MaterialTheme.typography.bodySmall, color = TextDim)
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    GhostButton("Düzenle", Modifier.weight(1f)) { onNavigate(Screen.Builder) }
                    PrimaryButton(
                        "Eğit",
                        Modifier.weight(1f),
                        enabled = info != null
                    ) { onNavigate(Screen.Training) }
                }
            }
        }
        item {
            Panel {
                SectionLabel("Son Deneyler") {
                    Text(
                        "TÜMÜ",
                        style = MaterialTheme.typography.labelSmall,
                        color = Accent,
                        modifier = Modifier.clickable { onNavigate(Screen.Experiments) }
                    )
                }
                if (Lab.experiments.isEmpty()) {
                    Text(
                        "Henüz deney yok. İlk eğitimi başlatın.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = TextDim
                    )
                } else {
                    Lab.experiments.take(3).forEach { exp ->
                        val m = exp.metrics()
                        Row(
                            Modifier
                                .fillMaxWidth()
                                .clickable {
                                    Lab.loadExperiment(exp)
                                    onNavigate(Screen.Training)
                                }
                                .padding(vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(Modifier.weight(1f)) {
                                Text(exp.name, style = MaterialTheme.typography.titleMedium)
                                Text(
                                    "${formatDate(exp.createdAt)} • ${m.optInt("finalEpoch", 0)} dönem",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = TextDim
                                )
                            }
                            if (exp.spec().task == "classification") {
                                Pill(fmtPct(m.optDouble("valAcc", 0.0).toFloat()), Accent2)
                            } else {
                                Pill(fmt(m.optDouble("valLoss", 0.0).toFloat()), Warn)
                            }
                        }
                    }
                }
            }
        }
        item {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                PrimaryButton("Eğitim Stüdyosu", Modifier.weight(1f)) { onNavigate(Screen.Training) }
                GhostButton("Model Kur", Modifier.weight(1f)) { onNavigate(Screen.Builder) }
            }
        }
    }
}
