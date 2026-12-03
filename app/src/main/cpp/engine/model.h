#pragma once
#include "nn.h"
#include "dataset.h"
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nn {

class Model {
public:
    ModelSpec spec;
    std::vector<std::unique_ptr<Layer>> layers;
    std::vector<TensorPtr> params;
    Scaler scaler;
    std::vector<float> labelValues;
    std::atomic<bool> pauseFlag{false};
    std::atomic<bool> stopFlag{false};

    explicit Model(const ModelSpec& s, int seed = 42);
    TensorPtr forward(const TensorPtr& x);
    int paramCount() const;
    bool endsWithSoftmax() const;
    int outputDim() const;
    Json summary() const;
    Json saveState() const;
    void loadState(const Json& j);
    Json predictRow(const std::vector<float>& features) const;
};

struct EpochRecord {
    int epoch = 0;
    float trainLoss = 0.0f;
    float valLoss = 0.0f;
    float trainAcc = 0.0f;
    float valAcc = 0.0f;
    long long ms = 0;
};

struct TrainResult {
    std::string status = "completed";
    int finalEpoch = 0;
    long long totalMs = 0;
    std::vector<EpochRecord> history;
};

using ProgressFn = std::function<void(const Json&)>;

TrainResult trainModel(Model& model, Dataset& ds, const TrainConfig& cfg, const ProgressFn& progress);

}
