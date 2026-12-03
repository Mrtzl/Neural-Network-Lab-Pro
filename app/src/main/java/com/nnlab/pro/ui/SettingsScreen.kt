package com.nnlab.pro.ui

import android.os.Build
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.nnlab.pro.Lab
import java.io.File

private fun dirStats(dir: File): Pair<Int, Long> {
    val files = dir.listFiles() ?: return 0 to 0L
    return files.size to files.sumOf { it.length() }
}

private fun fmtSize(bytes: Long): String = when {
    bytes >= 1_000_000 -> String.format("%.1f MB", bytes / 1_000_000.0)
    bytes >= 1_000 -> String.format("%.1f KB", bytes / 1_000.0)
    else -> "$bytes B"
}

@Composable
fun SettingsScreen() {
    var confirm by remember { mutableStateOf(false) }
    val models = dirStats(Lab.modelsDir)
    val datasets = dirStats(Lab.datasetsDir)
    val st = Lab.selfTest

    if (confirm) {
        AlertDialog(
            onDismissRequest = { confirm = false },
            title = { Text("Tüm veriler silinsin mi?") },
            text = {
                Text("Modeller, veri setleri ve deney kayıtları kalıcı olarak silinir. Bu işlem geri alınamaz.")
            },
            confirmButton = {
                TextButton(onClick = {
                    Lab.clearAll()
                    confirm = false
                }) {
                    Text("SİL", color = Danger)
                }
            },
            dismissButton = {
                TextButton(onClick = { confirm = false }) {
                    Text("VAZGEÇ", color = TextDim)
                }
            },
            containerColor = PanelBg,
            titleContentColor = TextMain,
            textContentColor = TextDim
        )
    }

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp, 14.dp, 16.dp, 24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item {
            ScreenHeader("Ayarlar", "Sistem", "Motor, cihaz ve veri yönetimi")
        }
        item {
            Panel {
                SectionLabel("Motor") {
                    Pill("ÇEVRİMDIŞI", Accent2)
                }
                KeyValue("Sürüm", Lab.engineVersion)
                KeyValue("Cihaz", "${Build.MANUFACTURER} ${Build.MODEL}")
                KeyValue("Android", "${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})")
                KeyValue("ABI", Build.SUPPORTED_ABIS.firstOrNull() ?: "-")
            }
        }
        item {
            Panel {
                SectionLabel("Doğrulama")
                Text(
                    "Sayısal gradyan kontrolü, otomatik türev motorunu gerçek veri üzerinde doğrular.",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextDim
                )
                PrimaryButton(
                    "Gradient Testi Çalıştır",
                    Modifier.fillMaxWidth(),
                    enabled = Lab.modelHandle != 0L && Lab.datasetHandle != 0L
                ) {
                    Lab.runSelfTest()
                }
                if (st != null) {
                    KeyValue(
                        "Maks. bağıl hata",
                        fmt(st.optDouble("maxRelativeError", 0.0).toFloat(), 6)
                    )
                    KeyValue("Kontrol edilen", st.optInt("checkedParameters", 0).toString())
                    KeyValue(
                        "Durum",
                        if (st.optBoolean("passed", false)) "GEÇTİ" else "BAŞARISIZ",
                        if (st.optBoolean("passed", false)) Accent2 else Danger
                    )
                }
            }
        }
        item {
            Panel {
                SectionLabel("Depolama")
                KeyValue("Modeller", "${models.first} dosya • ${fmtSize(models.second)}")
                KeyValue("Veri setleri", "${datasets.first} dosya • ${fmtSize(datasets.second)}")
                KeyValue("Deney kaydı", Lab.experiments.size.toString())
            }
        }
        item {
            Panel {
                SectionLabel("Veri Yönetimi")
                Text(
                    "Tüm yerel verileri siler ve uygulamayı başlangıç durumuna döndürür.",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextDim
                )
                GhostButton("Tüm Verileri Temizle", Modifier.fillMaxWidth(), color = Danger) {
                    confirm = true
                }
            }
        }
        item {
            Panel {
                SectionLabel("Hakkında")
                KeyValue("Uygulama", "NNLab Pro")
                KeyValue("Sürüm", "0.1.0")
                Text(
                    "Tamamen çevrimdışı çalışır. İnternet izni yoktur; veriler cihazda kalır.",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextDim
                )
            }
        }
    }
}
