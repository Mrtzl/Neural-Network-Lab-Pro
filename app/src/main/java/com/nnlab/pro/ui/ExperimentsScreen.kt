package com.nnlab.pro.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.nnlab.pro.Experiment
import com.nnlab.pro.Lab
import java.io.File

@Composable
private fun ExperimentCard(
    exp: Experiment,
    onLoad: () -> Unit,
    onDelete: () -> Unit
) {
    val m = exp.metrics()
    val classification = exp.spec().task == "classification"
    Panel {
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(Modifier.weight(1f)) {
                Text(exp.name, style = MaterialTheme.typography.titleLarge)
                Text(
                    formatDate(exp.createdAt),
                    style = MaterialTheme.typography.bodySmall,
                    color = TextDim
                )
            }
            if (classification) {
                Pill(fmtPct(m.optDouble("valAcc", 0.0).toFloat()), Accent2)
            } else {
                Pill(fmt(m.optDouble("valLoss", 0.0).toFloat()), Warn)
            }
        }
        KeyValue("Dönem", m.optInt("finalEpoch", 0).toString())
        KeyValue("Eğitim kaybı", fmt(m.optDouble("trainLoss", 0.0).toFloat()))
        KeyValue("Doğrulama kaybı", fmt(m.optDouble("valLoss", 0.0).toFloat()), Warn)
        if (classification) {
            KeyValue("Doğrulama doğruluğu", fmtPct(m.optDouble("valAcc", 0.0).toFloat()), Accent2)
        }
        KeyValue("Süre", fmtDuration(m.optLong("totalMs", 0L)))
        KeyValue("Parametre", exp.spec().paramCount().toString())
        if (exp.checkpointPath.isNotBlank()) {
            KeyValue("Dosya", File(exp.checkpointPath).name)
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            PrimaryButton("Yükle", Modifier.weight(1f)) { onLoad() }
            GhostButton("Sil", Modifier.weight(1f), color = Danger) { onDelete() }
        }
    }
}

@Composable
fun ExperimentsScreen(onNavigate: (Screen) -> Unit) {
    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp, 14.dp, 16.dp, 24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item {
            ScreenHeader("Deneyler", "Deney Geçmişi", "Kaydedilmiş modeller ve eğitim sonuçları")
        }
        if (Lab.experiments.isEmpty()) {
            item {
                Panel {
                    EmptyState("Henüz kaydedilmiş deney yok.", "Eğitime Git") {
                        onNavigate(Screen.Training)
                    }
                }
            }
        } else {
            items(Lab.experiments, key = { it.id }) { exp ->
                ExperimentCard(
                    exp = exp,
                    onLoad = {
                        Lab.loadExperiment(exp)
                        onNavigate(Screen.Training)
                    },
                    onDelete = { Lab.deleteExperiment(exp) }
                )
            }
        }
    }
}
