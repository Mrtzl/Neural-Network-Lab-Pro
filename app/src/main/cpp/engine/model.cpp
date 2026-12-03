#include "model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

namespace nn {

Model::Model(const ModelSpec& s, int seed) : spec(s) {
    if (spec.layers.empty()) throw std::runtime_error("model has no layers");
    if (spec.inputDim <= 0) {
        for (const auto& l : spec.layers) {
            if (l.type == "linear" && l.in > 0) { spec.inputDim = l.in; break; }
        }
    }
    if (spec.inputDim <= 0) throw std::runtime_error("model input dimension unknown");
    std::mt19937 rng((unsigned)seed);
    int cur = spec.inputDim;
    for (const auto& ls : spec.layers) {
        if (ls.type == "linear") {
            if (ls.in != cur) throw std::runtime_error("layer input mismatch: expected " + std::to_string(cur) + " got " + std::to_string(ls.in));
            if (ls.out <= 0) throw std::runtime_error("linear output must be positive");
            cur = ls.out;
        }
        layers.push_back(makeLayer(ls, rng));
    }
    for (auto& l : layers)
        for (auto& p : l->params()) params.push_back(p);
}

TensorPtr Model::forward(const TensorPtr& x) {
    TensorPtr cur = x;
    for (auto& l : layers) cur = l->forward(cur);
    return cur;
}

int Model::paramCount() const {
    int total = 0;
    for (auto& p : params) total += p->size();
    return total;
}

bool Model::endsWithSoftmax() const {
    if (layers.empty()) return false;
    return layers.back()->type() == "softmax";
}

int Model::outputDim() const {
    if (!layers.empty()) {
        const Json info = layers.back()->info();
        if (info.has("out")) return info.getInt("out", 0);
    }
    return 0;
}

Json Model::summary() const {
    Json j = Json::object();
    j["name"] = spec.name;
    j["task"] = spec.task;
    j["inputDim"] = spec.inputDim;
    j["outputDim"] = outputDim();
    j["paramCount"] = paramCount();
    j["layerCount"] = (int)layers.size();
    j["endsWithSoftmax"] = endsWithSoftmax();
    Json arr = Json::array();
    for (size_t i = 0; i < layers.size(); ++i) {
        Json li = layers[i]->info();
        li["index"] = (int)i;
        arr.push(li);
    }
    j["layers"] = arr;
    return j;
}

Json Model::saveState() const {
    Json j = Json::object();
    j["format"] = "nnlab-model-v1";
    j["spec"] = modelSpecJson(spec);
    j["scaler"] = scaler.toJson();
    Json labels = Json::array();
    for (float v : labelValues) labels.push(v);
    j["labels"] = labels;
    Json ps = Json::array();
    for (auto& p : params) {
        Json a = Json::array();
        for (float v : p->data) a.push(v);
        ps.push(a);
    }
    j["params"] = ps;
    return j;
}

void Model::loadState(const Json& j) {
    const Json& ps = j["params"];
    if (!ps.isArr() || ps.size() != params.size())
        throw std::runtime_error("checkpoint parameter count mismatch");
    for (size_t k = 0; k < params.size(); ++k) {
        const Json& a = ps[k];
        if (!a.isArr() || a.size() != params[k]->data.size())
            throw std::runtime_error("checkpoint parameter size mismatch");
        for (size_t i = 0; i < a.size(); ++i) params[k]->data[i] = (float)a[i].num;
    }
    if (j.has("scaler")) scaler = Scaler::fromJson(j["scaler"]);
    labelValues.clear();
    const Json& labels = j["labels"];
    if (labels.isArr()) for (size_t i = 0; i < labels.size(); ++i) labelValues.push_back((float)labels[i].num);
}

Json Model::predictRow(const std::vector<float>& features) const {
    if ((int)features.size() != spec.inputDim)
        throw std::runtime_error("expected " + std::to_string(spec.inputDim) + " features, got " + std::to_string(features.size()));
    std::vector<float> row = scaler.transformRow(features);
    auto x = makeTensor({1, spec.inputDim}, row);
    Model* self = const_cast<Model*>(this);
    auto out = self->forward(x);
    Json j = Json::object();
    Json outputs = Json::array();
    int C = out->size();
    for (int i = 0; i < C; ++i) outputs.push(out->data[(size_t)i]);
    j["output"] = outputs;
    if (spec.task == "classification") {
        std::vector<float> probs((size_t)C, 0.0f);
        if (out->is_prob || endsWithSoftmax()) {
            for (int i = 0; i < C; ++i) probs[(size_t)i] = out->data[(size_t)i];
        } else {
            float mx = out->data[0];
            for (int i = 1; i < C; ++i) mx = std::max(mx, out->data[(size_t)i]);
            float sum = 0.0f;
            for (int i = 0; i < C; ++i) { probs[(size_t)i] = std::exp(out->data[(size_t)i] - mx); sum += probs[(size_t)i]; }
            for (int i = 0; i < C; ++i) probs[(size_t)i] /= sum;
        }
        int best = 0;
        for (int i = 1; i < C; ++i) if (probs[(size_t)i] > probs[(size_t)best]) best = i;
        Json pj = Json::array();
        for (float p : probs) pj.push(p);
        j["probs"] = pj;
        j["label"] = best;
        j["confidence"] = probs[(size_t)best];
        if (best < (int)labelValues.size()) j["labelValue"] = labelValues[(size_t)best];
    } else {
        j["value"] = out->data[0];
    }
    return j;
}

static float batchAccuracy(const TensorPtr& out, const std::vector<int>& labels, bool classification) {
    if (!classification) return 0.0f;
    int B = out->shape[0];
    int C = out->shape[1];
    int correct = 0;
    for (int i = 0; i < B; ++i) {
        int best = 0;
        const float* row = out->data.data() + (size_t)i * C;
        for (int j = 1; j < C; ++j) if (row[j] > row[best]) best = j;
        if (best == labels[(size_t)i]) correct++;
    }
    return B > 0 ? (float)correct / (float)B : 0.0f;
}

TrainResult trainModel(Model& model, Dataset& ds, const TrainConfig& cfg, const ProgressFn& progress) {
    if (ds.d != model.spec.inputDim)
        throw std::runtime_error("dataset has " + std::to_string(ds.d) + " features but model expects " + std::to_string(model.spec.inputDim));
    bool classification = model.spec.task != "regression";
    if (classification) {
        if (model.outputDim() != ds.classes)
            throw std::runtime_error("model output " + std::to_string(model.outputDim()) + " does not match dataset classes " + std::to_string(ds.classes));
        if (cfg.loss != "cross_entropy")
            throw std::runtime_error("classification requires cross_entropy loss");
    } else {
        if (model.outputDim() != 1) throw std::runtime_error("regression model output must be 1");
        if (cfg.loss != "mse") throw std::runtime_error("regression requires mse loss");
    }
    if (ds.n < 2) throw std::runtime_error("dataset too small");

    model.pauseFlag.store(false);
    model.stopFlag.store(false);

    std::vector<int> all((size_t)ds.n);
    std::iota(all.begin(), all.end(), 0);
    std::mt19937 rng((unsigned)cfg.seed);
    if (cfg.shuffle) std::shuffle(all.begin(), all.end(), rng);
    int valCount = (int)std::round((float)ds.n * cfg.valSplit);
    if (valCount >= ds.n) valCount = ds.n / 2;
    if (valCount < 0) valCount = 0;
    std::vector<int> valIds(all.begin(), all.begin() + valCount);
    std::vector<int> trainIds(all.begin() + valCount, all.end());
    if (trainIds.empty()) throw std::runtime_error("no training samples after split");

    auto optimizer = makeOptimizer(cfg.optimizer, model.params, cfg);
    auto t0 = std::chrono::steady_clock::now();
    TrainResult result;
    int batches = (int)std::ceil((double)trainIds.size() / (double)cfg.batchSize);
    int reportEvery = std::max(1, batches / 10);

    if (progress) {
        Json p = Json::object();
        p["status"] = "started";
        p["epochs"] = cfg.epochs;
        p["batches"] = batches;
        p["trainSamples"] = (int)trainIds.size();
        p["valSamples"] = (int)valIds.size();
        progress(p);
    }

    bool stopped = false;
    for (int epoch = 1; epoch <= cfg.epochs && !stopped; ++epoch) {
        auto e0 = std::chrono::steady_clock::now();
        if (cfg.shuffle) std::shuffle(trainIds.begin(), trainIds.end(), rng);
        double totalLoss = 0.0;
        long long seen = 0;
        double accSum = 0.0;
        int accN = 0;

        for (int b = 0; b < batches; ++b) {
            while (model.pauseFlag.load()) {
                if (model.stopFlag.load()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
            if (model.stopFlag.load()) { stopped = true; break; }
            int start = b * cfg.batchSize;
            TensorPtr xb, yreg;
            std::vector<int> yb;
            ds.getBatch(trainIds, start, cfg.batchSize, xb, yb, yreg);
            if (xb->shape[0] <= 0) break;
            TensorPtr out = model.forward(xb);
            TensorPtr loss;
            if (classification) loss = crossEntropyLoss(out, yb);
            else loss = mseLoss(out, yreg);
            float lv = loss->data[0];
            optimizer->zeroGrad();
            backward(loss);
            optimizer->step();
            totalLoss += (double)lv * xb->shape[0];
            seen += xb->shape[0];
            if (classification) { accSum += batchAccuracy(out, yb, true) * xb->shape[0]; accN += xb->shape[0]; }

            if (progress && (b % reportEvery == 0 || b == batches - 1)) {
                Json p = Json::object();
                p["status"] = "running";
                p["epoch"] = epoch;
                p["epochs"] = cfg.epochs;
                p["batch"] = b + 1;
                p["batches"] = batches;
                p["trainLoss"] = seen > 0 ? totalLoss / (double)seen : 0.0;
                p["trainAcc"] = accN > 0 ? accSum / (double)accN : 0.0;
                p["elapsedMs"] = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                p["lr"] = cfg.lr;
                progress(p);
            }
        }
        if (seen == 0) break;
        float trainLoss = (float)(totalLoss / (double)seen);
        float trainAcc = accN > 0 ? (float)(accSum / (double)accN) : 0.0f;

        double valLossSum = 0.0;
        long long valSeen = 0;
        double valAccSum = 0.0;
        int valAccN = 0;
        if (!valIds.empty()) {
            int vbatches = (int)std::ceil((double)valIds.size() / (double)cfg.batchSize);
            for (int b = 0; b < vbatches; ++b) {
                TensorPtr xb, yreg;
                std::vector<int> yb;
                ds.getBatch(valIds, b * cfg.batchSize, cfg.batchSize, xb, yb, yreg);
                if (xb->shape[0] <= 0) break;
                TensorPtr out = model.forward(xb);
                TensorPtr loss = classification ? crossEntropyLoss(out, yb) : mseLoss(out, yreg);
                valLossSum += (double)loss->data[0] * xb->shape[0];
                valSeen += xb->shape[0];
                if (classification) { valAccSum += batchAccuracy(out, yb, true) * xb->shape[0]; valAccN += xb->shape[0]; }
            }
        }
        float valLoss = valSeen > 0 ? (float)(valLossSum / (double)valSeen) : trainLoss;
        float valAcc = valAccN > 0 ? (float)(valAccSum / (double)valAccN) : trainAcc;

        EpochRecord rec;
        rec.epoch = epoch;
        rec.trainLoss = trainLoss;
        rec.valLoss = valLoss;
        rec.trainAcc = trainAcc;
        rec.valAcc = valAcc;
        rec.ms = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - e0).count();
        result.history.push_back(rec);
        result.finalEpoch = epoch;

        if (progress) {
            Json p = Json::object();
            p["status"] = stopped ? "stopped" : "epoch";
            p["epoch"] = epoch;
            p["epochs"] = cfg.epochs;
            p["batch"] = batches;
            p["batches"] = batches;
            p["trainLoss"] = trainLoss;
            p["valLoss"] = valLoss;
            p["trainAcc"] = trainAcc;
            p["valAcc"] = valAcc;
            p["elapsedMs"] = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            progress(p);
        }
        if (stopped) break;
    }

    result.status = stopped ? "stopped" : "completed";
    result.totalMs = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    if (progress) {
        Json p = Json::object();
        p["status"] = result.status;
        p["epoch"] = result.finalEpoch;
        p["epochs"] = cfg.epochs;
        p["elapsedMs"] = result.totalMs;
        progress(p);
    }
    return result;
}

}
