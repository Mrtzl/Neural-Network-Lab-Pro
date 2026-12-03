package com.nnlab.pro.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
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
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nnlab.pro.Lab
import com.nnlab.pro.LayerSpec
import com.nnlab.pro.ModelSpec

private fun layerTitle(l: LayerSpec): String = when (l.type) {
    "linear" -> "Linear"
    "relu" -> "ReLU"
    "sigmoid" -> "Sigmoid"
    "tanh" -> "Tanh"
    "softmax" -> "Softmax"
    else -> l.type
}

private fun withInputDim(spec: ModelSpec, d: Int): ModelSpec {
    val layers = spec.layers.mapIndexed { i, l ->
        if (i == 0 && l.type == "linear") l.copy(inDim = d) else l
    }
    return spec.copy(inputDim = d, layers = layers)
}

private fun addLinear(spec: ModelSpec): ModelSpec {
    val input = spec.layers.lastOrNull { it.type == "linear" }?.outDim ?: spec.inputDim.coerceAtLeast(1)
    val out = maxOf(2, input)
    return spec.copy(
        inputDim = if (spec.inputDim <= 0) input else spec.inputDim,
        layers = spec.layers + LayerSpec("linear", input, out)
    )
}

private fun validate(spec: ModelSpec, classes: Int): List<String> {
    val out = mutableListOf<String>()
    if (spec.layers.isEmpty()) {
        out.add("En az bir katman ekleyin")
        return out
    }
    if (spec.layers.first().type != "linear") out.add("İlk katman Linear olmalı")
    if (spec.inputDim <= 0) out.add("Giriş boyutu belirtilmeli")
    var cur = spec.inputDim
    spec.layers.forEachIndexed { i, l ->
        if (l.type == "linear") {
            if (l.inDim != cur) out.add("Katman ${i + 1}: giriş ${l.inDim}, beklenen $cur")
            if (l.outDim <= 0) out.add("Katman ${i + 1}: çıkış pozitif olmalı")
            cur = l.outDim
        }
    }
    if (spec.task == "classification" && classes > 0 && cur != classes) {
        out.add("Çıkış $cur, veri seti $classes sınıf")
    }
    return out
}

@Composable
private fun TabChip(text: String, selected: Boolean, onClick: () -> Unit) {
    Surface(
        color = if (selected) Accent.copy(alpha = 0.16f) else PanelBg,
        contentColor = if (selected) Accent else TextDim,
        shape = RoundedCornerShape(999.dp),
        border = BorderStroke(1.dp, if (selected) Accent.copy(alpha = 0.5f) else Border),
        modifier = Modifier.clickable { onClick() }
    ) {
        Text(
            text.uppercase(),
            Modifier.padding(horizontal = 16.dp, vertical = 7.dp),
            style = MaterialTheme.typography.labelLarge
        )
    }
}

@Composable
fun BuilderScreen() {
    var tab by rememberSaveable { mutableIntStateOf(0) }
    var jsonText by remember { mutableStateOf(Lab.modelSpec.toJsonString()) }
    var jsonError by remember { mutableStateOf("") }
    val spec = Lab.modelSpec
    val summary = Lab.modelSummary
    val warnings = validate(spec, Lab.datasetInfo?.classes ?: 0)

    LaunchedEffect(tab, spec) {
        if (tab == 1) jsonText = spec.toJsonString()
    }

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp, 14.dp, 16.dp, 24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item {
            ScreenHeader("Model", "Model Oluşturucu", "Katmanları görsel veya JSON olarak düzenleyin")
        }
        item {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TabChip("Görsel", tab == 0) { tab = 0 }
                TabChip("JSON", tab == 1) { tab = 1 }
            }
        }
        if (tab == 0) {
            item {
                Panel {
                    SectionLabel("Model Ayarları")
                    InputField("Model adı", spec.name, { Lab.updateSpec(spec.copy(name = it)) })
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        DropdownField(
                            "Görev",
                            listOf("classification", "regression"),
                            spec.task,
                            Modifier.weight(1f)
                        ) { Lab.updateSpec(spec.copy(task = it)) }
                        InputField(
                            "Giriş boyutu",
                            spec.inputDim.toString(),
                            { v -> Lab.updateSpec(withInputDim(spec, v.toIntOrNull() ?: spec.inputDim)) },
                            Modifier.weight(1f),
                            numeric = true
                        )
                    }
                    if (Lab.datasetInfo != null) {
                        Text(
                            "Veri seti ${Lab.datasetInfo?.features} özellik bekliyor.",
                            style = MaterialTheme.typography.bodySmall,
                            color = TextDim
                        )
                    }
                }
            }
            itemsIndexed(spec.layers) { i, l ->
                Panel {
                    Row(
                        Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Pill("L${i + 1}", Accent)
                        Spacer(Modifier.width(8.dp))
                        Text(layerTitle(l), style = MaterialTheme.typography.titleMedium)
                        Spacer(Modifier.weight(1f))
                        Text(
                            "×",
                            color = Danger,
                            fontSize = 20.sp,
                            modifier = Modifier
                                .clickable {
                                    Lab.updateSpec(spec.copy(layers = spec.layers.filterIndexed { j, _ -> j != i }))
                                }
                                .padding(horizontal = 10.dp, vertical = 2.dp)
                        )
                    }
                    if (l.type == "linear") {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            InputField(
                                "Giriş",
                                l.inDim.toString(),
                                { v ->
                                    val layers = spec.layers.toMutableList()
                                    layers[i] = l.copy(inDim = v.toIntOrNull() ?: l.inDim)
                                    Lab.updateSpec(spec.copy(layers = layers))
                                },
                                Modifier.weight(1f),
                                numeric = true
                            )
                            InputField(
                                "Çıkış",
                                l.outDim.toString(),
                                { v ->
                                    val layers = spec.layers.toMutableList()
                                    layers[i] = l.copy(outDim = v.toIntOrNull() ?: l.outDim)
                                    Lab.updateSpec(spec.copy(layers = layers))
                                },
                                Modifier.weight(1f),
                                numeric = true
                            )
                        }
                    }
                }
            }
            item {
                Panel {
                    SectionLabel("Katman Ekle")
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        GhostButton("+ Linear", Modifier.weight(1f)) { Lab.updateSpec(addLinear(spec)) }
                        GhostButton("+ ReLU", Modifier.weight(1f)) {
                            Lab.updateSpec(spec.copy(layers = spec.layers + LayerSpec("relu")))
                        }
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        GhostButton("+ Sigmoid", Modifier.weight(1f)) {
                            Lab.updateSpec(spec.copy(layers = spec.layers + LayerSpec("sigmoid")))
                        }
                        GhostButton("+ Tanh", Modifier.weight(1f)) {
                            Lab.updateSpec(spec.copy(layers = spec.layers + LayerSpec("tanh")))
                        }
                    }
                }
            }
        } else {
            item {
                Panel {
                    SectionLabel("Model JSON")
                    InputField(
                        "JSON",
                        jsonText,
                        {
                            jsonText = it
                            jsonError = ""
                        },
                        maxLines = 14
                    )
                    if (jsonError.isNotBlank()) {
                        Text(jsonError, style = MaterialTheme.typography.bodySmall, color = Danger)
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        PrimaryButton("JSON Uygula", Modifier.weight(1f)) {
                            runCatching { ModelSpec.fromJsonString(jsonText) }
                                .onSuccess {
                                    Lab.updateSpec(it)
                                    jsonError = ""
                                }
                                .onFailure { jsonError = it.message ?: "Geçersiz JSON" }
                        }
                        GhostButton("Sıfırla", Modifier.weight(1f)) {
                            jsonText = spec.toJsonString()
                            jsonError = ""
                        }
                    }
                }
            }
        }
        item {
            Panel {
                SectionLabel("Yapı Kontrolü") {
                    Pill(
                        if (warnings.isEmpty()) "GEÇERLİ" else "UYARI",
                        if (warnings.isEmpty()) Accent2 else Warn
                    )
                }
                if (warnings.isEmpty()) {
                    Text(
                        "Yapı derlemeye hazır.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = Accent2
                    )
                } else {
                    warnings.forEach { w ->
                        Text(
                            "• $w",
                            style = MaterialTheme.typography.bodySmall,
                            color = Warn
                        )
                    }
                }
            }
        }
        item {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                PrimaryButton("Modeli Derle", Modifier.weight(1f)) { Lab.buildModel() }
                GhostButton("Otomatik Kur", Modifier.weight(1f)) { Lab.autoModel() }
            }
        }
        if (summary != null) {
            item {
                Panel {
                    SectionLabel("Derlenmiş Model") {
                        Pill("HAZIR", Accent2)
                    }
                    KeyValue("Ad", summary.optString("name", spec.name))
                    KeyValue("Parametre", summary.optInt("paramCount", spec.paramCount()).toString())
                    KeyValue("Katman", summary.optInt("layerCount", spec.layers.size).toString())
                    KeyValue("Çıkış", summary.optInt("outputDim", 0).toString())
                    KeyValue("Softmax", if (summary.optBoolean("endsWithSoftmax", false)) "var" else "yok")
                    Text(
                        layerSummary(spec),
                        style = MaterialTheme.typography.bodySmall,
                        color = TextDim,
                        fontFamily = FontFamily.Monospace
                    )
                }
            }
        }
    }
}
