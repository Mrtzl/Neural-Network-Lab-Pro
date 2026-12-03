package com.nnlab.pro.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nnlab.pro.Lab
import com.nnlab.pro.TrainSettings
import org.json.JSONObject
import java.io.File

@Composable
private fun MetricCell(label: String, value: String, modifier: Modifier = Modifier, color: Color = TextMain) {
    Column(modifier) {
        Text(label, style = MaterialTheme.typography.bodySmall, color = TextDim)
        Text(value, fontFamily = FontFamily.Monospace, fontSize = 17.sp, color = color)
    }
}

@Composable
private fun PredictionResult(r: JSONObject) {
    when {
        r.has("probs") -> {
            val label = r.optInt("label", -1)
            val conf = r.optDouble("confidence", 0.0).toFloat()
            if (r.has("labelValue")) {
                KeyValue(
                    "Sınıf",
                    "${r.optDouble("labelValue", 0.0).toInt()} (indeks $label)",
                    Accent2
                )
            } else {
                KeyValue("Sınıf", label.toString(), Accent2)
            }
            KeyValue("Güven", fmtPct(conf), Accent2)
            val probs = r.optJSONArray("probs")
            if (probs != null) {
                val n = minOf(probs.length(), 10)
                for (i in 0 until n) {
                    KeyValue(
                        "Olasılık $i",
                        fmtPct(probs.optDouble(i, 0.0).toFloat()),
                        if (i == label) Accent2 else TextDim
                    )
                }
            }
        }
        r.has("value") -> KeyValue("Tahmin", fmt(r.optDouble("value", 0.0).toFloat()), Accent)
        r.has("accuracy") -> {
            KeyValue("Örnek", r.optInt("samples", 0).toString())
            KeyValue("Kayıp", fmt(r.optDouble("loss", 0.0).toFloat()))
            if (r.optBoolean("classification", false)) {
                KeyValue("Doğruluk", fmtPct(r.optDouble("accuracy", 0.0).toFloat()), Accent2)
            }
        }
        else -> Text(r.toString(), style = MaterialTheme.typography.bodySmall, color = TextDim)
    }
}

@Composable
fun TrainingScreen() {
    var epochs by rememberSaveable { mutableStateOf(Lab.trainSettings.epochs.toString()) }
    var batch by rememberSaveable { mutableStateOf(Lab.trainSettings.batchSize.toString()) }
    var lr by rememberSaveable { mutableStateOf(Lab.trainSettings.lr.toString()) }
    var valSplit by rememberSaveable { mutableStateOf(Lab.trainSettings.valSplit.toString()) }
    var seed by rememberSaveable { mutableStateOf(Lab.trainSettings.seed.toString()) }
    var optimizer by rememberSaveable { mutableStateOf(Lab.trainSettings.optimizer) }
    var features by rememberSaveable { mutableStateOf("") }
    var result by remember { mutableStateOf<JSONObject?>(null) }

    fun sync() {
        val cur = Lab.trainSettings
        Lab.updateSettings(
            TrainSettings(
                epochs = epochs.toIntOrNull() ?: cur.epochs,
                batchSize = batch.toIntOrNull() ?: cur.batchSize,
                lr = lr.toFloatOrNull() ?: cur.lr,
                optimizer = optimizer,
                loss = cur.loss,
                valSplit = valSplit.toFloatOrNull() ?: cur.valSplit,
                seed = seed.toIntOrNull() ?: cur.seed
            )
        )
    }

    val info = Lab.datasetInfo
    val built = Lab.modelHandle != 0L
    val ready = info != null && built
    val p = Lab.progress
    val last = Lab.history.lastOrNull()
    val trainLoss = last?.trainLoss ?: p.trainLoss
    val valLoss = last?.valLoss ?: p.valLoss
    val trainAcc = last?.trainAcc ?: p.trainAcc
    val valAcc = last?.valAcc ?: p.valAcc
    val fraction = when {
        p.epochs > 0 && p.epoch > 0 -> p.epoch.toFloat() / p.epochs
        p.batches > 0 -> p.batch.toFloat() / p.batches
        else -> 0f
    }
    val metrics = Lab.lastMetrics

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp, 14.dp, 16.dp, 24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item {
            ScreenHeader("Eğitim", "Eğitim Stüdyosu", "Gerçek zamanlı kayıp ve doğruluk")
        }
        item {
            Panel {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Pill(
                        if (info != null) "VERİ ${info.samples}" else "VERİ YOK",
                        if (info != null) Accent2 else Warn
                    )
                    Pill(
                        if (built) "MODEL ${Lab.modelSpec.paramCount()}" else "MODEL YOK",
                        if (built) Accent2 else Warn
                    )
                    Pill(
                        if (Lab.modelSpec.task == "classification") "SINIFLANDIRMA" else "REGRESYON",
                        TextDim
                    )
                }
                if (!ready) {
                    Text(
                        "Eğitim için veri yükleyin ve modeli derleyin.",
                        style = MaterialTheme.typography.bodySmall,
                        color = TextDim
                    )
                }
            }
        }
        item {
            Panel {
                SectionLabel("Eğitim Ayarları")
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    InputField("Epok", epochs, { epochs = it; sync() }, Modifier.weight(1f), numeric = true)
                    InputField("Batch", batch, { batch = it; sync() }, Modifier.weight(1f), numeric = true)
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    InputField("Öğrenme oranı", lr, { lr = it; sync() }, Modifier.weight(1f), numeric = true)
                    InputField("Doğrulama %", valSplit, { valSplit = it; sync() }, Modifier.weight(1f), numeric = true)
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    DropdownField(
                        "Optimize edici",
                        listOf("adam", "momentum", "sgd"),
                        optimizer,
                        Modifier.weight(1f)
                    ) {
                        optimizer = it
                        sync()
                    }
                    InputField("Tohum", seed, { seed = it; sync() }, Modifier.weight(1f), numeric = true)
                }
            }
        }
        item {
            if (!Lab.training) {
                PrimaryButton("Eğitimi Başlat", Modifier.fillMaxWidth(), enabled = ready) {
                    sync()
                    Lab.startTraining()
                }
            } else {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    GhostButton(
                        if (Lab.paused) "Devam Et" else "Duraklat",
                        Modifier.weight(1f)
                    ) {
                        if (Lab.paused) Lab.resumeTraining() else Lab.pauseTraining()
                    }
                    GhostButton("Durdur", Modifier.weight(1f), color = Danger) {
                        Lab.stopTraining()
                    }
                }
            }
        }
        item {
            Panel {
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Pill(p.status.uppercase(), statusColor(p.status))
                        Text(
                            "Dönem ${p.epoch}/${p.epochs}",
                            style = MaterialTheme.typography.bodySmall,
                            color = TextDim
                        )
                    }
                    Text(
                        fmtDuration(p.elapsedMs),
                        fontFamily = FontFamily.Monospace,
                        fontSize = 11.sp,
                        color = TextDim
                    )
                }
                ProgressBar(fraction, color = statusColor(p.status))
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    MetricCell("Eğitim kaybı", fmt(trainLoss), Modifier.weight(1f))
                    MetricCell("Doğrulama kaybı", fmt(valLoss), Modifier.weight(1f), Warn)
                }
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    MetricCell("Eğitim doğruluğu", fmtPct(trainAcc), Modifier.weight(1f))
                    MetricCell("Doğrulama doğruluğu", fmtPct(valAcc), Modifier.weight(1f), Accent2)
                }
                if (Lab.training && p.batches > 0) {
                    Text(
                        "Batch ${p.batch}/${p.batches}",
                        style = MaterialTheme.typography.bodySmall,
                        color = TextDim
                    )
                }
            }
        }
        item {
            TrainingCharts(Lab.history)
        }
        if (metrics != null && !Lab.training) {
            item {
                Panel {
                    SectionLabel("Sonuç") {
                        Pill(
                            metrics.optString("status", "completed").uppercase(),
                            statusColor(metrics.optString("status", "completed"))
                        )
                    }
                    KeyValue("Dönem", metrics.optInt("finalEpoch", 0).toString())
                    KeyValue("Eğitim kaybı", fmt(metrics.optDouble("trainLoss", 0.0).toFloat()))
                    KeyValue("Doğrulama kaybı", fmt(metrics.optDouble("valLoss", 0.0).toFloat()), Warn)
                    if (Lab.modelSpec.task == "classification") {
                        KeyValue(
                            "Doğrulama doğruluğu",
                            fmtPct(metrics.optDouble("valAcc", 0.0).toFloat()),
                            Accent2
                        )
                    }
                    KeyValue("Süre", fmtDuration(metrics.optLong("totalMs", 0L)))
                    if (Lab.lastCheckpoint.isNotBlank()) {
                        KeyValue("Checkpoint", File(Lab.lastCheckpoint).name)
                    }
                }
            }
        }
        item {
            Panel {
                SectionLabel("Tahmin") {
                    Pill("${Lab.modelSpec.inputDim} ÖZELLİK", TextDim)
                }
                InputField(
                    "Özellik vektörü (virgülle)",
                    features,
                    { features = it }
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    PrimaryButton(
                        "Tahmin Et",
                        Modifier.weight(1f),
                        enabled = built
                    ) {
                        result = Lab.predict(features)
                    }
                    GhostButton("Değerlendir", Modifier.weight(1f), enabled = ready) {
                        result = Lab.evaluate()
                    }
                }
                val r = result
                if (r != null) {
                    PredictionResult(r)
                }
            }
        }
    }
}
