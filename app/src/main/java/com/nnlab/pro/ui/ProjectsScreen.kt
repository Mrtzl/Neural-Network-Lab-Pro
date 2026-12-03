package com.nnlab.pro.ui

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.nnlab.pro.Lab
import java.io.File

private fun queryName(ctx: Context, uri: Uri): String {
    var name = uri.lastPathSegment ?: "veri"
    runCatching {
        ctx.contentResolver.query(uri, null, null, null, null)?.use { c ->
            val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (idx >= 0 && c.moveToFirst()) name = c.getString(idx) ?: name
        }
    }
    return name
}

@Composable
fun ProjectsScreen() {
    val ctx = LocalContext.current
    var targetCol by rememberSaveable { mutableStateOf("-1") }
    var delimiter by rememberSaveable { mutableStateOf("auto") }
    var scaler by rememberSaveable { mutableStateOf("standard") }
    var maxSamples by rememberSaveable { mutableStateOf("5000") }

    val csvPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            runCatching {
                ctx.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            Lab.importCsv(
                uri,
                queryName(ctx, uri),
                targetCol.toIntOrNull() ?: -1,
                if (delimiter == "sekme") "\t" else delimiter,
                scaler,
                maxSamples.toIntOrNull() ?: 5000
            )
        }
    }

    var imgUri by remember { mutableStateOf<Uri?>(null) }
    var imgName by remember { mutableStateOf("") }
    var labUri by remember { mutableStateOf<Uri?>(null) }
    var labName by remember { mutableStateOf("") }

    val imgPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            runCatching {
                ctx.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            imgUri = uri
            imgName = queryName(ctx, uri)
        }
    }
    val labPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            runCatching {
                ctx.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            labUri = uri
            labName = queryName(ctx, uri)
        }
    }

    val info = Lab.datasetInfo

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp, 14.dp, 16.dp, 24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item {
            ScreenHeader("Veri", "Projeler", "CSV veya MNIST veri seti içe aktarın")
        }
        item {
            Panel {
                SectionLabel("CSV İçe Aktar")
                InputField(
                    "Hedef sütun (-1 = son)",
                    targetCol,
                    { targetCol = it },
                    numeric = true
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    DropdownField(
                        "Ayırıcı",
                        listOf("auto", ",", ";", "|", "sekme"),
                        delimiter,
                        Modifier.weight(1f)
                    ) { delimiter = it }
                    DropdownField(
                        "Ölçekleyici",
                        listOf("standard", "minmax", "none"),
                        scaler,
                        Modifier.weight(1f)
                    ) { scaler = it }
                }
                InputField("Maks. örnek", maxSamples, { maxSamples = it }, numeric = true)
                Text(
                    "İlk satır başlık olarak algılanır. Hedef sütun 0 tabanlıdır.",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextDim
                )
                PrimaryButton("CSV Dosyası Seç", Modifier.fillMaxWidth()) {
                    csvPicker.launch(arrayOf("*/*"))
                }
            }
        }
        item {
            Panel {
                SectionLabel("MNIST İçe Aktar")
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    GhostButton("Görüntü Dosyası", Modifier.weight(1f)) {
                        imgPicker.launch(arrayOf("*/*"))
                    }
                    GhostButton("Etiket Dosyası", Modifier.weight(1f)) {
                        labPicker.launch(arrayOf("*/*"))
                    }
                }
                if (imgName.isNotBlank()) KeyValue("Görüntü", imgName)
                if (labName.isNotBlank()) KeyValue("Etiket", labName)
                PrimaryButton(
                    "MNIST Yükle",
                    Modifier.fillMaxWidth(),
                    enabled = imgUri != null && labUri != null
                ) {
                    val i = imgUri
                    val l = labUri
                    if (i != null && l != null) {
                        Lab.importMnist(i, imgName, l, labName, maxSamples.toIntOrNull() ?: 5000)
                    }
                }
                Text(
                    "IDX formatı: train-images ve train-labels dosyaları.",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextDim
                )
            }
        }
        item {
            Panel {
                SectionLabel("Aktif Veri Seti") {
                    if (info != null) Pill(info.type.uppercase(), Accent2)
                }
                if (info == null) {
                    EmptyState("Aktif veri seti yok.")
                } else {
                    KeyValue("Ad", info.name)
                    KeyValue("Örnek", info.samples.toString())
                    KeyValue("Özellik", info.features.toString())
                    KeyValue("Sınıf", info.classes.toString())
                    KeyValue("Ölçekleyici", info.scaler)
                    if (info.path.isNotBlank()) {
                        KeyValue("Dosya", File(info.path).name)
                    }
                    Text(
                        "Veri cihazda saklanır; ağ erişimi yoktur.",
                        style = MaterialTheme.typography.bodySmall,
                        color = TextDim
                    )
                }
            }
        }
    }
}
