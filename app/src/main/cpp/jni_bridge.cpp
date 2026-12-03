#include <jni.h>
#include <android/log.h>
#include <atomic>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
#include "engine/json.h"
#include "engine/model.h"
#include "engine/dataset.h"

#define LOG_TAG "NNLabJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

using namespace nn;

namespace {
std::mutex g_mutex;
std::map<jlong, std::shared_ptr<Model>> g_models;
std::map<jlong, std::shared_ptr<Dataset>> g_datasets;
std::atomic<jlong> g_next{1};

jlong storeModel(std::shared_ptr<Model> m) {
    std::lock_guard<std::mutex> lock(g_mutex);
    jlong h = g_next.fetch_add(1);
    g_models[h] = std::move(m);
    return h;
}
jlong storeDataset(std::shared_ptr<Dataset> d) {
    std::lock_guard<std::mutex> lock(g_mutex);
    jlong h = g_next.fetch_add(1);
    g_datasets[h] = std::move(d);
    return h;
}
std::shared_ptr<Model> getModel(jlong h) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_models.find(h);
    return it == g_models.end() ? nullptr : it->second;
}
std::shared_ptr<Dataset> getDataset(jlong h) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_datasets.find(h);
    return it == g_datasets.end() ? nullptr : it->second;
}
void throwJava(JNIEnv* env, const std::string& msg) {
    jclass cls = env->FindClass("java/lang/RuntimeException");
    if (cls) env->ThrowNew(cls, msg.c_str());
}
std::string jstr(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out = c ? c : "";
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}
jstring toJstr(JNIEnv* env, const std::string& s) {
    return env->NewStringUTF(s.c_str());
}
std::string readFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}
void writeFile(const std::string& path, const std::string& data) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write file: " + path);
    out << data;
    if (!out) throw std::runtime_error("write failed: " + path);
}
}

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_nnlab_pro_NativeEngine_nativeVersion(JNIEnv* env, jclass) {
    return toJstr(env, "NeuralNetworkLab Engine 0.1.0 (C++17)");
}

JNIEXPORT jlong JNICALL
Java_com_nnlab_pro_NativeEngine_nativeCreateModel(JNIEnv* env, jclass, jstring specJson) {
    try {
        Json j = Json::parse(jstr(env, specJson));
        ModelSpec spec = parseModelSpec(j);
        auto m = std::make_shared<Model>(spec, 42);
        return storeModel(m);
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return 0;
    }
}

JNIEXPORT void JNICALL
Java_com_nnlab_pro_NativeEngine_nativeFreeModel(JNIEnv*, jclass, jlong h) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_models.erase(h);
}

JNIEXPORT jstring JNICALL
Java_com_nnlab_pro_NativeEngine_nativeModelSummary(JNIEnv* env, jclass, jlong h) {
    auto m = getModel(h);
    if (!m) { throwJava(env, "invalid model handle"); return nullptr; }
    return toJstr(env, m->summary().dump());
}

JNIEXPORT jlong JNICALL
Java_com_nnlab_pro_NativeEngine_nativeLoadCsv(JNIEnv* env, jclass, jstring path, jstring delim,
                                              jint targetCol, jstring featureCols, jstring scaler, jint maxSamples) {
    try {
        auto ds = std::make_shared<Dataset>(loadCsv(jstr(env, path), jstr(env, delim), targetCol,
                                                    jstr(env, featureCols), jstr(env, scaler), maxSamples));
        return storeDataset(ds);
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_com_nnlab_pro_NativeEngine_nativeLoadMnist(JNIEnv* env, jclass, jstring images, jstring labels, jint maxSamples) {
    try {
        auto ds = std::make_shared<Dataset>(loadMnist(jstr(env, images), jstr(env, labels), maxSamples));
        return storeDataset(ds);
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return 0;
    }
}

JNIEXPORT jstring JNICALL
Java_com_nnlab_pro_NativeEngine_nativeDatasetSummary(JNIEnv* env, jclass, jlong h) {
    auto ds = getDataset(h);
    if (!ds) { throwJava(env, "invalid dataset handle"); return nullptr; }
    return toJstr(env, datasetSummary(*ds).dump());
}

JNIEXPORT void JNICALL
Java_com_nnlab_pro_NativeEngine_nativeFreeDataset(JNIEnv*, jclass, jlong h) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_datasets.erase(h);
}

JNIEXPORT jstring JNICALL
Java_com_nnlab_pro_NativeEngine_nativeTrain(JNIEnv* env, jclass, jlong modelHandle, jlong datasetHandle,
                                            jstring configJson, jobject callback) {
    auto model = getModel(modelHandle);
    auto ds = getDataset(datasetHandle);
    if (!model || !ds) { throwJava(env, "invalid handle for training"); return nullptr; }
    try {
        TrainConfig cfg = parseTrainConfig(Json::parse(jstr(env, configJson)));
        jclass cbClass = callback ? env->GetObjectClass(callback) : nullptr;
        jmethodID cbMethod = cbClass ? env->GetMethodID(cbClass, "onProgress", "(Ljava/lang/String;)V") : nullptr;

        ProgressFn fn = nullptr;
        if (cbMethod) {
            fn = [env, callback, cbMethod](const Json& p) {
                jstring s = env->NewStringUTF(p.dump().c_str());
                env->CallVoidMethod(callback, cbMethod, s);
                env->DeleteLocalRef(s);
                if (env->ExceptionCheck()) env->ExceptionClear();
            };
        }
        TrainResult res = trainModel(*model, *ds, cfg, fn);
        Json out = Json::object();
        out["status"] = res.status;
        out["finalEpoch"] = res.finalEpoch;
        out["totalMs"] = res.totalMs;
        Json hist = Json::array();
        for (auto& r : res.history) {
            Json e = Json::object();
            e["epoch"] = r.epoch;
            e["trainLoss"] = r.trainLoss;
            e["valLoss"] = r.valLoss;
            e["trainAcc"] = r.trainAcc;
            e["valAcc"] = r.valAcc;
            e["ms"] = r.ms;
            hist.push(e);
        }
        out["history"] = hist;
        return toJstr(env, out.dump());
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return nullptr;
    }
}

JNIEXPORT void JNICALL
Java_com_nnlab_pro_NativeEngine_nativePause(JNIEnv*, jclass, jlong h) {
    auto m = getModel(h);
    if (m) m->pauseFlag.store(true);
}

JNIEXPORT void JNICALL
Java_com_nnlab_pro_NativeEngine_nativeResume(JNIEnv*, jclass, jlong h) {
    auto m = getModel(h);
    if (m) m->pauseFlag.store(false);
}

JNIEXPORT void JNICALL
Java_com_nnlab_pro_NativeEngine_nativeStop(JNIEnv*, jclass, jlong h) {
    auto m = getModel(h);
    if (m) m->stopFlag.store(true);
}

JNIEXPORT jstring JNICALL
Java_com_nnlab_pro_NativeEngine_nativeSaveCheckpoint(JNIEnv* env, jclass, jlong modelHandle,
                                                     jlong datasetHandle, jstring path) {
    auto m = getModel(modelHandle);
    if (!m) { throwJava(env, "invalid model handle"); return nullptr; }
    auto ds = getDataset(datasetHandle);
    try {
        if (ds) {
            m->scaler = ds->scaler;
            m->labelValues = ds->labelValues;
        }
        std::string p = jstr(env, path);
        writeFile(p, m->saveState().dump());
        Json out = Json::object();
        out["ok"] = true;
        out["path"] = p;
        out["bytes"] = (long long)readFile(p).size();
        return toJstr(env, out.dump());
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return nullptr;
    }
}

JNIEXPORT jlong JNICALL
Java_com_nnlab_pro_NativeEngine_nativeLoadCheckpoint(JNIEnv* env, jclass, jstring path) {
    try {
        Json j = Json::parse(readFile(jstr(env, path)));
        ModelSpec spec = parseModelSpec(j["spec"]);
        auto m = std::make_shared<Model>(spec, 42);
        m->loadState(j);
        return storeModel(m);
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return 0;
    }
}

JNIEXPORT jstring JNICALL
Java_com_nnlab_pro_NativeEngine_nativePredict(JNIEnv* env, jclass, jlong h, jstring featuresJson) {
    auto m = getModel(h);
    if (!m) { throwJava(env, "invalid model handle"); return nullptr; }
    try {
        Json j = Json::parse(jstr(env, featuresJson));
        std::vector<float> feats;
        if (j.isArr()) for (size_t i = 0; i < j.size(); ++i) feats.push_back((float)j[i].num);
        else throw std::runtime_error("features must be a JSON array");
        return toJstr(env, m->predictRow(feats).dump());
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return nullptr;
    }
}

JNIEXPORT jstring JNICALL
Java_com_nnlab_pro_NativeEngine_nativeEvaluate(JNIEnv* env, jclass, jlong modelHandle, jlong datasetHandle) {
    auto m = getModel(modelHandle);
    auto ds = getDataset(datasetHandle);
    if (!m || !ds) { throwJava(env, "invalid handle"); return nullptr; }
    try {
        bool classification = m->spec.task != "regression";
        std::vector<int> ids((size_t)ds->n);
        for (int i = 0; i < ds->n; ++i) ids[(size_t)i] = i;
        double lossSum = 0.0;
        long long seen = 0;
        long long correct = 0;
        int bs = 128;
        int batches = (int)std::ceil((double)ds->n / bs);
        for (int b = 0; b < batches; ++b) {
            TensorPtr xb, yreg;
            std::vector<int> yb;
            ds->getBatch(ids, b * bs, bs, xb, yb, yreg);
            if (xb->shape[0] <= 0) break;
            TensorPtr out = m->forward(xb);
            TensorPtr loss = classification ? crossEntropyLoss(out, yb) : mseLoss(out, yreg);
            lossSum += (double)loss->data[0] * xb->shape[0];
            seen += xb->shape[0];
            if (classification) {
                int C = out->shape[1];
                for (int i = 0; i < out->shape[0]; ++i) {
                    int best = 0;
                    for (int j = 1; j < C; ++j)
                        if (out->data[(size_t)i * C + j] > out->data[(size_t)i * C + best]) best = j;
                    if (best == yb[(size_t)i]) correct++;
                }
            }
        }
        Json out = Json::object();
        out["samples"] = seen;
        out["loss"] = seen > 0 ? lossSum / (double)seen : 0.0;
        out["accuracy"] = (seen > 0 && classification) ? (double)correct / (double)seen : 0.0;
        out["classification"] = classification;
        return toJstr(env, out.dump());
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return nullptr;
    }
}

JNIEXPORT jstring JNICALL
Java_com_nnlab_pro_NativeEngine_nativeGradientCheck(JNIEnv* env, jclass, jlong modelHandle, jlong datasetHandle) {
    auto m = getModel(modelHandle);
    auto ds = getDataset(datasetHandle);
    if (!m || !ds) { throwJava(env, "invalid handle"); return nullptr; }
    try {
        std::vector<int> ids;
        int take = std::min(ds->n, 8);
        for (int i = 0; i < take; ++i) ids.push_back(i);
        TensorPtr xb, yreg;
        std::vector<int> yb;
        ds->getBatch(ids, 0, take, xb, yb, yreg);
        bool classification = m->spec.task != "regression";
        auto compute = [&]() {
            TensorPtr out = m->forward(xb);
            return classification ? crossEntropyLoss(out, yb) : mseLoss(out, yreg);
        };
        for (auto& p : m->params) p->grad.reset();
        TensorPtr loss = compute();
        backward(loss);
        float maxRel = 0.0f;
        int checked = 0;
        for (auto& p : m->params) {
            if (!p->grad) continue;
            for (size_t i = 0; i < p->data.size(); i += std::max<size_t>(1, p->data.size() / 8)) {
                float orig = p->data[i];
                float eps = 1e-2f;
                p->data[i] = orig + eps;
                float lp = compute()->data[0];
                p->data[i] = orig - eps;
                float lm = compute()->data[0];
                p->data[i] = orig;
                float num = (lp - lm) / (2 * eps);
                float ana = p->grad->data[i];
                float denom = std::max(1e-3f, std::fabs(num) + std::fabs(ana));
                float rel = std::fabs(num - ana) / denom;
                if (rel > maxRel) maxRel = rel;
                checked++;
            }
        }
        Json out = Json::object();
        out["maxRelativeError"] = maxRel;
        out["checkedParameters"] = checked;
        out["passed"] = maxRel < 0.05f;
        return toJstr(env, out.dump());
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return nullptr;
    }
}

}
