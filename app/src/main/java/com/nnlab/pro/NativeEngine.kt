package com.nnlab.pro

object NativeEngine {
    init {
        System.loadLibrary("nnlab")
    }

    external fun nativeVersion(): String
    external fun nativeCreateModel(specJson: String): Long
    external fun nativeFreeModel(handle: Long)
    external fun nativeModelSummary(handle: Long): String
    external fun nativeLoadCsv(
        path: String,
        delimiter: String,
        targetCol: Int,
        featureCols: String,
        scaler: String,
        maxSamples: Int
    ): Long
    external fun nativeLoadMnist(images: String, labels: String, maxSamples: Int): Long
    external fun nativeDatasetSummary(handle: Long): String
    external fun nativeFreeDataset(handle: Long)
    external fun nativeTrain(model: Long, dataset: Long, configJson: String, callback: ProgressCallback): String
    external fun nativePause(handle: Long)
    external fun nativeResume(handle: Long)
    external fun nativeStop(handle: Long)
    external fun nativeSaveCheckpoint(model: Long, dataset: Long, path: String): String
    external fun nativeLoadCheckpoint(path: String): Long
    external fun nativePredict(handle: Long, featuresJson: String): String
    external fun nativeEvaluate(model: Long, dataset: Long): String
    external fun nativeGradientCheck(model: Long, dataset: Long): String

    fun interface ProgressCallback {
        fun onProgress(json: String)
    }
}
