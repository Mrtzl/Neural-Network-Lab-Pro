#pragma once
#include "tensor.h"
#include "json.h"
#include <random>
#include <memory>
#include <string>
#include <vector>

namespace nn {

struct LayerSpec {
    std::string type;
    int in = 0;
    int out = 0;
};

struct ModelSpec {
    std::string name = "Model";
    int inputDim = 0;
    std::string task = "classification";
    std::vector<LayerSpec> layers;
};

ModelSpec parseModelSpec(const Json& j);
Json modelSpecJson(const ModelSpec& s);

struct Scaler {
    std::string type = "none";
    std::vector<float> mean, stdv, minv, maxv;
    void fit(const std::vector<float>& X, int n, int d);
    void transform(std::vector<float>& X, int n, int d) const;
    std::vector<float> transformRow(const std::vector<float>& row) const;
    Json toJson() const;
    static Scaler fromJson(const Json& j);
};

struct Layer {
    virtual ~Layer() = default;
    virtual TensorPtr forward(const TensorPtr& x) = 0;
    virtual std::vector<TensorPtr> params() = 0;
    virtual std::string type() const = 0;
    virtual Json info() const = 0;
};

std::unique_ptr<Layer> makeLayer(const LayerSpec& s, std::mt19937& rng);

struct TrainConfig {
    int epochs = 20;
    int batchSize = 32;
    float lr = 0.01f;
    std::string optimizer = "adam";
    float momentum = 0.9f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weightDecay = 0.0f;
    std::string loss = "cross_entropy";
    float valSplit = 0.2f;
    int seed = 42;
    bool shuffle = true;
};

TrainConfig parseTrainConfig(const Json& j);

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void step() = 0;
    virtual void zeroGrad() = 0;
};

std::unique_ptr<Optimizer> makeOptimizer(const std::string& name, const std::vector<TensorPtr>& params, const TrainConfig& cfg);

}
