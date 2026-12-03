package com.nnlab.pro

import org.json.JSONArray
import org.json.JSONObject

data class LayerSpec(
    val type: String,
    val inDim: Int = 0,
    val outDim: Int = 0
)

data class ModelSpec(
    val name: String = "MLP",
    val inputDim: Int = 0,
    val task: String = "classification",
    val layers: List<LayerSpec> = emptyList()
) {
    fun paramCount(): Int = layers.sumOf { l ->
        if (l.type == "linear") l.inDim * l.outDim + l.outDim else 0
    }

    fun outputDim(): Int {
        val last = layers.lastOrNull { it.type == "linear" } ?: return 0
        return last.outDim
    }

    fun toJson(): JSONObject {
        val o = JSONObject()
        o.put("name", name)
        o.put("inputDim", inputDim)
        o.put("task", task)
        val arr = JSONArray()
        layers.forEach { l ->
            val lo = JSONObject()
            lo.put("type", l.type)
            if (l.type == "linear") {
                lo.put("in", l.inDim)
                lo.put("out", l.outDim)
            }
            arr.put(lo)
        }
        o.put("layers", arr)
        return o
    }

    fun toJsonString(): String = toJson().toString()

    companion object {
        fun fromJson(o: JSONObject): ModelSpec {
            val layers = mutableListOf<LayerSpec>()
            val arr = o.optJSONArray("layers") ?: JSONArray()
            for (i in 0 until arr.length()) {
                val l = arr.getJSONObject(i)
                val type = l.optString("type", "")
                layers.add(LayerSpec(type, l.optInt("in", 0), l.optInt("out", 0)))
            }
            return ModelSpec(
                name = o.optString("name", "MLP"),
                inputDim = o.optInt("inputDim", 0),
                task = o.optString("task", "classification"),
                layers = layers
            )
        }

        fun fromJsonString(s: String): ModelSpec = fromJson(JSONObject(s))
    }
}

data class TrainSettings(
    val epochs: Int = 30,
    val batchSize: Int = 32,
    val lr: Float = 0.01f,
    val optimizer: String = "adam",
    val loss: String = "cross_entropy",
    val valSplit: Float = 0.2f,
    val seed: Int = 42
) {
    fun toJson(): JSONObject {
        val o = JSONObject()
        o.put("epochs", epochs)
        o.put("batchSize", batchSize)
        o.put("lr", lr.toDouble())
        o.put("optimizer", optimizer)
        o.put("loss", loss)
        o.put("valSplit", valSplit.toDouble())
        o.put("seed", seed)
        return o
    }

    companion object {
        fun fromJson(o: JSONObject): TrainSettings = TrainSettings(
            epochs = o.optInt("epochs", 30),
            batchSize = o.optInt("batchSize", 32),
            lr = o.optDouble("lr", 0.01).toFloat(),
            optimizer = o.optString("optimizer", "adam"),
            loss = o.optString("loss", "cross_entropy"),
            valSplit = o.optDouble("valSplit", 0.2).toFloat(),
            seed = o.optInt("seed", 42)
        )
    }
}

data class EpochPoint(
    val epoch: Int,
    val trainLoss: Float,
    val valLoss: Float,
    val trainAcc: Float,
    val valAcc: Float,
    val ms: Long
)

data class DatasetInfo(
    val name: String,
    val type: String,
    val samples: Int,
    val features: Int,
    val classes: Int,
    val scaler: String,
    val path: String = "",
    val imagesPath: String = "",
    val labelsPath: String = ""
) {
    companion object {
        fun fromJson(o: JSONObject, path: String = "", imagesPath: String = "", labelsPath: String = ""): DatasetInfo =
            DatasetInfo(
                name = o.optString("name", "dataset"),
                type = o.optString("type", "csv"),
                samples = o.optInt("samples", 0),
                features = o.optInt("features", 0),
                classes = o.optInt("classes", 0),
                scaler = o.optString("scaler", "none"),
                path = path,
                imagesPath = imagesPath,
                labelsPath = labelsPath
            )
    }
}

data class TrainProgress(
    val status: String = "idle",
    val epoch: Int = 0,
    val epochs: Int = 0,
    val batch: Int = 0,
    val batches: Int = 0,
    val trainLoss: Float = 0f,
    val valLoss: Float = 0f,
    val trainAcc: Float = 0f,
    val valAcc: Float = 0f,
    val elapsedMs: Long = 0
) {
    companion object {
        fun fromJson(o: JSONObject): TrainProgress = TrainProgress(
            status = o.optString("status", "running"),
            epoch = o.optInt("epoch", 0),
            epochs = o.optInt("epochs", 0),
            batch = o.optInt("batch", 0),
            batches = o.optInt("batches", 0),
            trainLoss = o.optDouble("trainLoss", 0.0).toFloat(),
            valLoss = o.optDouble("valLoss", 0.0).toFloat(),
            trainAcc = o.optDouble("trainAcc", 0.0).toFloat(),
            valAcc = o.optDouble("valAcc", 0.0).toFloat(),
            elapsedMs = o.optLong("elapsedMs", 0L)
        )
    }
}

data class Experiment(
    val id: Long,
    val name: String,
    val createdAt: Long,
    val specJson: String,
    val configJson: String,
    val historyJson: String,
    val metricsJson: String,
    val checkpointPath: String
) {
    fun spec(): ModelSpec = runCatching { ModelSpec.fromJsonString(specJson) }.getOrDefault(ModelSpec())
    fun config(): TrainSettings = runCatching { TrainSettings.fromJson(JSONObject(configJson)) }.getOrDefault(TrainSettings())
    fun metrics(): JSONObject = runCatching { JSONObject(metricsJson) }.getOrDefault(JSONObject())
    fun history(): List<EpochPoint> = parseHistory(historyJson)
}

fun parseHistory(json: String): List<EpochPoint> {
    val out = mutableListOf<EpochPoint>()
    runCatching {
        val arr = JSONArray(json)
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            out.add(
                EpochPoint(
                    epoch = o.optInt("epoch", i + 1),
                    trainLoss = o.optDouble("trainLoss", 0.0).toFloat(),
                    valLoss = o.optDouble("valLoss", 0.0).toFloat(),
                    trainAcc = o.optDouble("trainAcc", 0.0).toFloat(),
                    valAcc = o.optDouble("valAcc", 0.0).toFloat(),
                    ms = o.optLong("ms", 0L)
                )
            )
        }
    }
    return out
}
