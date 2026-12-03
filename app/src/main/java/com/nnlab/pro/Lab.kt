package com.nnlab.pro

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

object Lab {
    private lateinit var app: Context
    private lateinit var store: ExperimentStore
    private val main = Handler(Looper.getMainLooper())
    private var initialized = false

    lateinit var modelsDir: File
        private set
    lateinit var datasetsDir: File
        private set

    var engineVersion by mutableStateOf("Motor yükleniyor...")
    var modelSpec by mutableStateOf(defaultSpec())
    var modelHandle by mutableStateOf(0L)
    var modelSummary by mutableStateOf<JSONObject?>(null)
    var datasetHandle by mutableStateOf(0L)
    var datasetInfo by mutableStateOf<DatasetInfo?>(null)
    var trainSettings by mutableStateOf(TrainSettings())
    var training by mutableStateOf(false)
    var paused by mutableStateOf(false)
    var progress by mutableStateOf(TrainProgress())
    var history by mutableStateOf<List<EpochPoint>>(emptyList())
    var lastMetrics by mutableStateOf<JSONObject?>(null)
    var experiments by mutableStateOf<List<Experiment>>(emptyList())
    var message by mutableStateOf("")
    var lastCheckpoint by mutableStateOf("")
    var selfTest by mutableStateOf<JSONObject?>(null)

    fun init(ctx: Context) {
        if (initialized) return
        initialized = true
        app = ctx.applicationContext
        store = ExperimentStore(app)
        modelsDir = File(app.filesDir, "models").apply { mkdirs() }
        datasetsDir = File(app.filesDir, "datasets").apply { mkdirs() }
        engineVersion = runCatching { NativeEngine.nativeVersion() }
            .getOrElse { "Motor yüklenemedi: ${it.message}" }
        val prefs = app.getSharedPreferences("nnlab", Context.MODE_PRIVATE)
        prefs.getString("spec", null)?.let {
            runCatching { modelSpec = ModelSpec.fromJsonString(it) }
        }
        prefs.getString("settings", null)?.let {
            runCatching { trainSettings = TrainSettings.fromJson(JSONObject(it)) }
        }
        refreshExperiments()
    }

    private fun prefs() = app.getSharedPreferences("nnlab", Context.MODE_PRIVATE)

    fun persistSpec() {
        prefs().edit().putString("spec", modelSpec.toJsonString()).apply()
    }

    fun persistSettings() {
        prefs().edit().putString("settings", trainSettings.toJson().toString()).apply()
    }

    fun updateSpec(spec: ModelSpec) {
        if (training) { message = "Eğitim sürerken model değiştirilemez"; return }
        modelSpec = spec
        persistSpec()
        if (modelHandle != 0L) {
            runCatching { NativeEngine.nativeFreeModel(modelHandle) }
            modelHandle = 0L
            modelSummary = null
        }
    }

    fun updateSettings(settings: TrainSettings) {
        trainSettings = settings
        persistSettings()
    }

    fun buildModel(): Boolean {
        if (training) { message = "Eğitim sürerken model yeniden derlenemez"; return false }
        return try {
            if (modelHandle != 0L) NativeEngine.nativeFreeModel(modelHandle)
            val h = NativeEngine.nativeCreateModel(modelSpec.toJsonString())
            modelHandle = h
            modelSummary = JSONObject(NativeEngine.nativeModelSummary(h))
            message = "Model derlendi: ${modelSpec.paramCount()} parametre"
            true
        } catch (e: Throwable) {
            modelHandle = 0L
            modelSummary = null
            message = "Model hatası: ${e.message}"
            false
        }
    }

    fun autoModel() {
        if (training) { message = "Eğitim sürerken model değiştirilemez"; return }
        val ds = datasetInfo ?: run { message = "Önce veri yükleyin"; return }
        val out = if (modelSpec.task == "regression") 1 else ds.classes.coerceAtLeast(2)
        val hidden = (ds.features + out).coerceIn(8, 64)
        val spec = ModelSpec(
            name = "MLP",
            inputDim = ds.features,
            task = modelSpec.task,
            layers = listOf(
                LayerSpec("linear", ds.features, hidden),
                LayerSpec("relu"),
                LayerSpec("linear", hidden, out)
            )
        )
        updateSpec(spec)
        buildModel()
    }

    private fun safeName(name: String, fallback: String): String {
        val base = name.substringAfterLast('/').substringAfterLast('\\')
        val clean = base.replace(Regex("[^A-Za-z0-9._-]"), "_")
        return if (clean.isBlank()) fallback else clean
    }

    private fun copyUri(uri: Uri, dest: File) {
        app.contentResolver.openInputStream(uri)?.use { input ->
            dest.outputStream().use { output -> input.copyTo(output) }
        } ?: throw IllegalStateException("Dosya açılamadı")
    }

    fun importCsv(
        uri: Uri,
        displayName: String,
        targetCol: Int,
        delimiter: String,
        scaler: String,
        maxSamples: Int
    ) {
        if (training) { message = "Eğitim sürerken veri seti değiştirilemez"; return }
        try {
            val dest = File(datasetsDir, safeName(displayName, "dataset.csv"))
            copyUri(uri, dest)
            loadCsvFile(dest, targetCol, delimiter, scaler, maxSamples)
        } catch (e: Throwable) {
            message = "CSV yüklenemedi: ${e.message}"
        }
    }

    fun loadCsvFile(file: File, targetCol: Int, delimiter: String, scaler: String, maxSamples: Int) {
        if (training) { message = "Eğitim sürerken veri seti değiştirilemez"; return }
        try {
            if (datasetHandle != 0L) NativeEngine.nativeFreeDataset(datasetHandle)
            datasetHandle = 0L
            datasetInfo = null
            val h = NativeEngine.nativeLoadCsv(file.absolutePath, delimiter, targetCol, "", scaler, maxSamples)
            datasetHandle = h
            val info = DatasetInfo.fromJson(
                JSONObject(NativeEngine.nativeDatasetSummary(h)),
                path = file.absolutePath
            )
            datasetInfo = info
            if (modelSpec.inputDim == 0) {
                modelSpec = modelSpec.copy(inputDim = info.features)
                persistSpec()
            }
            message = "Veri yüklendi: ${info.samples} örnek, ${info.features} özellik, ${info.classes} sınıf"
        } catch (e: Throwable) {
            message = "Veri hatası: ${e.message}"
        }
    }

    fun importMnist(
        imagesUri: Uri,
        imagesName: String,
        labelsUri: Uri,
        labelsName: String,
        maxSamples: Int
    ) {
        if (training) { message = "Eğitim sürerken veri seti değiştirilemez"; return }
        try {
            val img = File(datasetsDir, safeName(imagesName, "train-images.idx"))
            val lab = File(datasetsDir, safeName(labelsName, "train-labels.idx"))
            copyUri(imagesUri, img)
            copyUri(labelsUri, lab)
            if (datasetHandle != 0L) NativeEngine.nativeFreeDataset(datasetHandle)
            datasetHandle = 0L
            datasetInfo = null
            val h = NativeEngine.nativeLoadMnist(img.absolutePath, lab.absolutePath, maxSamples)
            datasetHandle = h
            val info = DatasetInfo.fromJson(
                JSONObject(NativeEngine.nativeDatasetSummary(h)),
                path = img.absolutePath,
                imagesPath = img.absolutePath,
                labelsPath = lab.absolutePath
            )
            datasetInfo = info
            if (modelSpec.inputDim == 0) {
                modelSpec = modelSpec.copy(inputDim = info.features)
                persistSpec()
            }
            message = "MNIST yüklendi: ${info.samples} örnek"
        } catch (e: Throwable) {
            message = "MNIST hatası: ${e.message}"
        }
    }

    fun startTraining() {
        if (training) return
        if (datasetHandle == 0L) {
            message = "Önce veri yükleyin"
            return
        }
        if (modelHandle == 0L && !buildModel()) return
        val mh = modelHandle
        val dh = datasetHandle
        val loss = if (modelSpec.task == "regression") "mse" else "cross_entropy"
        val cfg = trainSettings.copy(loss = loss)
        val cfgJson = cfg.toJson().toString()
        training = true
        paused = false
        history = emptyList()
        progress = TrainProgress(status = "starting", epochs = cfg.epochs)
        lastMetrics = null
        lastCheckpoint = ""
        val thread = Thread {
            try {
                val res = NativeEngine.nativeTrain(mh, dh, cfgJson, NativeEngine.ProgressCallback { json ->
                    main.post { onProgress(json) }
                })
                main.post { finishTraining(res, cfg) }
            } catch (e: Throwable) {
                main.post {
                    training = false
                    paused = false
                    progress = progress.copy(status = "error")
                    message = "Eğitim hatası: ${e.message}"
                }
            }
        }
        thread.priority = Thread.NORM_PRIORITY - 1
        thread.start()
    }

    private fun onProgress(json: String) {
        val o = runCatching { JSONObject(json) }.getOrNull() ?: return
        val p = TrainProgress.fromJson(o)
        progress = p
        if (p.status == "epoch" || p.status == "stopped") {
            val point = EpochPoint(p.epoch, p.trainLoss, p.valLoss, p.trainAcc, p.valAcc, p.elapsedMs)
            history = if (history.any { it.epoch == p.epoch }) {
                history.map { if (it.epoch == p.epoch) point else it }
            } else {
                history + point
            }
        }
    }

    private fun finishTraining(resJson: String, cfg: TrainSettings) {
        training = false
        paused = false
        val res = runCatching { JSONObject(resJson) }.getOrElse {
            message = "Eğitim sonucu okunamadı"
            return
        }
        val histJson = res.optJSONArray("history")?.toString() ?: "[]"
        history = parseHistory(histJson)
        val last = history.lastOrNull()
        val metrics = JSONObject()
        metrics.put("status", res.optString("status", "completed"))
        metrics.put("finalEpoch", res.optInt("finalEpoch", history.size))
        metrics.put("totalMs", res.optLong("totalMs", 0L))
        if (last != null) {
            metrics.put("trainLoss", last.trainLoss.toDouble())
            metrics.put("valLoss", last.valLoss.toDouble())
            metrics.put("trainAcc", last.trainAcc.toDouble())
            metrics.put("valAcc", last.valAcc.toDouble())
        }
        datasetInfo?.let {
            metrics.put("samples", it.samples)
            metrics.put("features", it.features)
            metrics.put("classes", it.classes)
        }
        lastMetrics = metrics
        progress = progress.copy(status = res.optString("status", "completed"))

        val checkpoint = File(modelsDir, "model_${System.currentTimeMillis()}.json")
        runCatching {
            NativeEngine.nativeSaveCheckpoint(modelHandle, datasetHandle, checkpoint.absolutePath)
            lastCheckpoint = checkpoint.absolutePath
        }.onFailure { message = "Checkpoint kaydedilemedi: ${it.message}" }

        runCatching {
            store.insert(
                modelSpec.name.ifBlank { "Model" },
                System.currentTimeMillis(),
                modelSpec.toJsonString(),
                cfg.toJson().toString(),
                histJson,
                metrics.toString(),
                if (lastCheckpoint.isBlank()) "" else lastCheckpoint
            )
            refreshExperiments()
        }
        message = "Eğitim ${if (res.optString("status") == "stopped") "durduruldu" else "tamamlandı"}"
    }

    fun pauseTraining() {
        if (!training) return
        runCatching { NativeEngine.nativePause(modelHandle) }
        paused = true
    }

    fun resumeTraining() {
        if (!training) return
        runCatching { NativeEngine.nativeResume(modelHandle) }
        paused = false
    }

    fun stopTraining() {
        if (!training) return
        runCatching { NativeEngine.nativeStop(modelHandle) }
        paused = false
    }

    fun refreshExperiments() {
        experiments = runCatching { store.all() }.getOrDefault(emptyList())
    }

    fun loadExperiment(exp: Experiment) {
        if (training) { message = "Eğitim sürerken deney yüklenemez"; return }
        try {
            if (modelHandle != 0L) NativeEngine.nativeFreeModel(modelHandle)
            modelHandle = 0L
            modelSummary = null
            val h = NativeEngine.nativeLoadCheckpoint(exp.checkpointPath)
            modelHandle = h
            modelSpec = exp.spec()
            modelSummary = JSONObject(NativeEngine.nativeModelSummary(h))
            trainSettings = exp.config()
            history = exp.history()
            lastMetrics = exp.metrics()
            lastCheckpoint = exp.checkpointPath
            persistSpec()
            persistSettings()
            message = "Deney yüklendi: ${exp.name}"
        } catch (e: Throwable) {
            message = "Deney yüklenemedi: ${e.message}"
        }
    }

    fun loadCheckpointFile(file: File) {
        if (training) { message = "Eğitim sürerken checkpoint yüklenemez"; return }
        try {
            if (modelHandle != 0L) NativeEngine.nativeFreeModel(modelHandle)
            modelHandle = 0L
            modelSummary = null
            val h = NativeEngine.nativeLoadCheckpoint(file.absolutePath)
            modelHandle = h
            val root = JSONObject(file.readText())
            modelSpec = ModelSpec.fromJson(root.getJSONObject("spec"))
            modelSummary = JSONObject(NativeEngine.nativeModelSummary(h))
            history = emptyList()
            lastMetrics = null
            lastCheckpoint = file.absolutePath
            persistSpec()
            message = "Checkpoint yüklendi: ${file.name}"
        } catch (e: Throwable) {
            message = "Checkpoint yüklenemedi: ${e.message}"
        }
    }

    fun deleteExperiment(exp: Experiment) {
        runCatching {
            store.delete(exp.id)
            if (exp.checkpointPath.isNotBlank()) File(exp.checkpointPath).delete()
            refreshExperiments()
            message = "Deney silindi"
        }.onFailure { message = "Silinemedi: ${it.message}" }
    }

    fun predict(text: String): JSONObject? {
        if (modelHandle == 0L) {
            message = "Önce model derleyin"
            return null
        }
        return try {
            val values = text.split(',', ';', ' ', '\n', '\t')
                .map { it.trim() }
                .filter { it.isNotEmpty() }
                .map { it.toFloat() }
            val arr = JSONArray()
            values.forEach { arr.put(it.toDouble()) }
            JSONObject(NativeEngine.nativePredict(modelHandle, arr.toString()))
        } catch (e: Throwable) {
            message = "Tahmin hatası: ${e.message}"
            null
        }
    }

    fun evaluate(): JSONObject? {
        if (modelHandle == 0L || datasetHandle == 0L) {
            message = "Model ve veri gerekli"
            return null
        }
        return runCatching { JSONObject(NativeEngine.nativeEvaluate(modelHandle, datasetHandle)) }
            .onFailure { message = "Değerlendirme hatası: ${it.message}" }
            .getOrNull()
    }

    fun runSelfTest() {
        if (modelHandle == 0L || datasetHandle == 0L) {
            message = "Motor testi için model ve veri gerekli"
            return
        }
        runCatching {
            selfTest = JSONObject(NativeEngine.nativeGradientCheck(modelHandle, datasetHandle))
            message = if (selfTest?.optBoolean("passed") == true) "Gradient testi geçti" else "Gradient testi başarısız"
        }.onFailure { message = "Test hatası: ${it.message}" }
    }

    fun clearAll() {
        if (training) { message = "Eğitim sürerken temizlik yapılamaz"; return }
        runCatching {
            if (modelHandle != 0L) NativeEngine.nativeFreeModel(modelHandle)
            if (datasetHandle != 0L) NativeEngine.nativeFreeDataset(datasetHandle)
        }
        modelHandle = 0L
        datasetHandle = 0L
        modelSummary = null
        datasetInfo = null
        history = emptyList()
        lastMetrics = null
        selfTest = null
        lastCheckpoint = ""
        modelsDir.listFiles()?.forEach { it.delete() }
        datasetsDir.listFiles()?.forEach { it.delete() }
        store.clear()
        experiments = emptyList()
        prefs().edit().clear().apply()
        modelSpec = defaultSpec()
        trainSettings = TrainSettings()
        message = "Tüm veriler temizlendi"
    }

    fun dismissMessage() {
        message = ""
    }

    fun defaultSpec() = ModelSpec(
        name = "MLP",
        inputDim = 4,
        task = "classification",
        layers = listOf(
            LayerSpec("linear", 4, 16),
            LayerSpec("relu"),
            LayerSpec("linear", 16, 3)
        )
    )
}
