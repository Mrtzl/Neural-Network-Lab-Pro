#include "nn.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nn {

ModelSpec parseModelSpec(const Json& j) {
    ModelSpec s;
    s.name = j.getStr("name", "Model");
    s.inputDim = j.getInt("inputDim", 0);
    s.task = j.getStr("task", "classification");
    const Json& layers = j["layers"];
    if (!layers.isArr()) throw std::runtime_error("model spec needs layers array");
    for (size_t i = 0; i < layers.size(); ++i) {
        LayerSpec ls;
        ls.type = layers[i].getStr("type", "");
        ls.in = layers[i].getInt("in", 0);
        ls.out = layers[i].getInt("out", 0);
        if (ls.type.empty()) throw std::runtime_error("layer type missing");
        s.layers.push_back(ls);
    }
    return s;
}

Json modelSpecJson(const ModelSpec& s) {
    Json j = Json::object();
    j["name"] = s.name;
    j["inputDim"] = s.inputDim;
    j["task"] = s.task;
    Json arr = Json::array();
    for (const auto& l : s.layers) {
        Json o = Json::object();
        o["type"] = l.type;
        if (l.type == "linear") {
            o["in"] = l.in;
            o["out"] = l.out;
        }
        arr.push(o);
    }
    j["layers"] = arr;
    return j;
}

void Scaler::fit(const std::vector<float>& X, int n, int d) {
    mean.assign((size_t)d, 0.0f);
    stdv.assign((size_t)d, 1.0f);
    minv.assign((size_t)d, 0.0f);
    maxv.assign((size_t)d, 1.0f);
    if (n <= 0 || d <= 0) return;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) mean[(size_t)j] += X[(size_t)i * d + j];
    for (int j = 0; j < d; ++j) mean[(size_t)j] /= (float)n;
    std::vector<float> var((size_t)d, 0.0f);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) {
            float diff = X[(size_t)i * d + j] - mean[(size_t)j];
            var[(size_t)j] += diff * diff;
        }
    for (int j = 0; j < d; ++j) {
        var[(size_t)j] /= (float)std::max(1, n);
        stdv[(size_t)j] = std::sqrt(var[(size_t)j]);
        if (stdv[(size_t)j] < 1e-6f) stdv[(size_t)j] = 1.0f;
    }
    for (int j = 0; j < d; ++j) { minv[(size_t)j] = X[(size_t)j]; maxv[(size_t)j] = X[(size_t)j]; }
    for (int i = 1; i < n; ++i)
        for (int j = 0; j < d; ++j) {
            float v = X[(size_t)i * d + j];
            minv[(size_t)j] = std::min(minv[(size_t)j], v);
            maxv[(size_t)j] = std::max(maxv[(size_t)j], v);
        }
    for (int j = 0; j < d; ++j)
        if (maxv[(size_t)j] - minv[(size_t)j] < 1e-6f) maxv[(size_t)j] = minv[(size_t)j] + 1.0f;
}

void Scaler::transform(std::vector<float>& X, int n, int d) const {
    if (type == "none") return;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) {
            float& v = X[(size_t)i * d + j];
            if (type == "standard") v = (v - mean[(size_t)j]) / stdv[(size_t)j];
            else if (type == "minmax") v = (v - minv[(size_t)j]) / (maxv[(size_t)j] - minv[(size_t)j]);
        }
}

std::vector<float> Scaler::transformRow(const std::vector<float>& row) const {
    std::vector<float> out = row;
    if (type == "none") return out;
    for (size_t j = 0; j < out.size() && j < mean.size(); ++j) {
        if (type == "standard") out[j] = (out[j] - mean[j]) / stdv[j];
        else if (type == "minmax") out[j] = (out[j] - minv[j]) / (maxv[j] - minv[j]);
    }
    return out;
}

Json Scaler::toJson() const {
    Json j = Json::object();
    j["type"] = type;
    auto vec = [](const std::vector<float>& v) {
        Json a = Json::array();
        for (float x : v) a.push(x);
        return a;
    };
    j["mean"] = vec(mean);
    j["std"] = vec(stdv);
    j["min"] = vec(minv);
    j["max"] = vec(maxv);
    return j;
}

Scaler Scaler::fromJson(const Json& j) {
    Scaler s;
    s.type = j.getStr("type", "none");
    auto load = [](const Json& a, std::vector<float>& v) {
        v.clear();
        if (a.isArr()) for (size_t i = 0; i < a.size(); ++i) v.push_back((float)a[i].num);
    };
    load(j["mean"], s.mean);
    load(j["std"], s.stdv);
    load(j["min"], s.minv);
    load(j["max"], s.maxv);
    return s;
}

struct LinearLayer : Layer {
    int in, out;
    TensorPtr W, b;
    LinearLayer(int in_, int out_, std::mt19937& rng) : in(in_), out(out_) {
        W = makeTensor({in, out}, 0.0f);
        b = makeTensor({out}, 0.0f);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        float limit = std::sqrt(6.0f / (float)(in + out));
        for (auto& v : W->data) v = dist(rng) * limit;
        W->requires_grad = true;
        b->requires_grad = true;
    }
    TensorPtr forward(const TensorPtr& x) override { return add(matmul(x, W), b); }
    std::vector<TensorPtr> params() override { return {W, b}; }
    std::string type() const override { return "linear"; }
    Json info() const override {
        Json j = Json::object();
        j["type"] = "linear";
        j["in"] = in;
        j["out"] = out;
        j["params"] = in * out + out;
        return j;
    }
};

struct ActivationLayer : Layer {
    std::string kind;
    explicit ActivationLayer(std::string k) : kind(std::move(k)) {}
    TensorPtr forward(const TensorPtr& x) override {
        if (kind == "relu") return relu(x);
        if (kind == "sigmoid") return sigmoid(x);
        if (kind == "tanh") return tanhAct(x);
        if (kind == "softmax") return softmaxRows(x);
        throw std::runtime_error("unknown activation: " + kind);
    }
    std::vector<TensorPtr> params() override { return {}; }
    std::string type() const override { return kind; }
    Json info() const override {
        Json j = Json::object();
        j["type"] = kind;
        j["params"] = 0;
        return j;
    }
};

std::unique_ptr<Layer> makeLayer(const LayerSpec& s, std::mt19937& rng) {
    if (s.type == "linear") return std::make_unique<LinearLayer>(s.in, s.out, rng);
    if (s.type == "relu" || s.type == "sigmoid" || s.type == "tanh" || s.type == "softmax")
        return std::make_unique<ActivationLayer>(s.type);
    throw std::runtime_error("unknown layer type: " + s.type);
}

TrainConfig parseTrainConfig(const Json& j) {
    TrainConfig c;
    c.epochs = std::max(1, j.getInt("epochs", 20));
    c.batchSize = std::max(1, j.getInt("batchSize", 32));
    c.lr = (float)j.getNum("lr", 0.01);
    c.optimizer = j.getStr("optimizer", "adam");
    c.momentum = (float)j.getNum("momentum", 0.9);
    c.beta1 = (float)j.getNum("beta1", 0.9);
    c.beta2 = (float)j.getNum("beta2", 0.999);
    c.eps = (float)j.getNum("eps", 1e-8);
    c.weightDecay = (float)j.getNum("weightDecay", 0.0);
    c.loss = j.getStr("loss", "cross_entropy");
    c.valSplit = (float)j.getNum("valSplit", 0.2);
    c.seed = j.getInt("seed", 42);
    c.shuffle = j.getBool("shuffle", true);
    if (c.valSplit < 0.0f) c.valSplit = 0.0f;
    if (c.valSplit > 0.9f) c.valSplit = 0.9f;
    return c;
}

struct SGDOptimizer : Optimizer {
    std::vector<TensorPtr> params;
    float lr, wd;
    SGDOptimizer(std::vector<TensorPtr> p, float lr_, float wd_) : params(std::move(p)), lr(lr_), wd(wd_) {}
    void step() override {
        for (auto& p : params) {
            if (!p->grad) continue;
            for (size_t i = 0; i < p->data.size(); ++i) {
                float g = p->grad->data[i] + wd * p->data[i];
                p->data[i] -= lr * g;
            }
        }
    }
    void zeroGrad() override { for (auto& p : params) p->grad.reset(); }
};

struct MomentumOptimizer : Optimizer {
    std::vector<TensorPtr> params;
    std::vector<TensorPtr> velocity;
    float lr, momentum, wd;
    MomentumOptimizer(std::vector<TensorPtr> p, float lr_, float m_, float wd_)
        : params(std::move(p)), lr(lr_), momentum(m_), wd(wd_) {
        for (auto& t : params) velocity.push_back(makeTensor(t->shape, 0.0f));
    }
    void step() override {
        for (size_t k = 0; k < params.size(); ++k) {
            auto& p = params[k];
            if (!p->grad) continue;
            auto& v = velocity[k];
            for (size_t i = 0; i < p->data.size(); ++i) {
                float g = p->grad->data[i] + wd * p->data[i];
                v->data[i] = momentum * v->data[i] + g;
                p->data[i] -= lr * v->data[i];
            }
        }
    }
    void zeroGrad() override { for (auto& p : params) p->grad.reset(); }
};

struct AdamOptimizer : Optimizer {
    std::vector<TensorPtr> params;
    std::vector<TensorPtr> m, v;
    float lr, b1, b2, eps, wd;
    int t = 0;
    AdamOptimizer(std::vector<TensorPtr> p, float lr_, float b1_, float b2_, float eps_, float wd_)
        : params(std::move(p)), lr(lr_), b1(b1_), b2(b2_), eps(eps_), wd(wd_) {
        for (auto& p : params) {
            m.push_back(makeTensor(p->shape, 0.0f));
            v.push_back(makeTensor(p->shape, 0.0f));
        }
    }
    void step() override {
        ++t;
        float c1 = 1.0f - std::pow(b1, (float)t);
        float c2 = 1.0f - std::pow(b2, (float)t);
        for (size_t k = 0; k < params.size(); ++k) {
            auto& p = params[k];
            if (!p->grad) continue;
            for (size_t i = 0; i < p->data.size(); ++i) {
                float g = p->grad->data[i] + wd * p->data[i];
                m[k]->data[i] = b1 * m[k]->data[i] + (1.0f - b1) * g;
                v[k]->data[i] = b2 * v[k]->data[i] + (1.0f - b2) * g * g;
                float mh = m[k]->data[i] / c1;
                float vh = v[k]->data[i] / c2;
                p->data[i] -= lr * mh / (std::sqrt(vh) + eps);
            }
        }
    }
    void zeroGrad() override { for (auto& p : params) p->grad.reset(); }
};

std::unique_ptr<Optimizer> makeOptimizer(const std::string& name, const std::vector<TensorPtr>& params, const TrainConfig& cfg) {
    if (name == "sgd") return std::make_unique<SGDOptimizer>(params, cfg.lr, cfg.weightDecay);
    if (name == "momentum") return std::make_unique<MomentumOptimizer>(params, cfg.lr, cfg.momentum, cfg.weightDecay);
    if (name == "adam") return std::make_unique<AdamOptimizer>(params, cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weightDecay);
    throw std::runtime_error("unknown optimizer: " + name);
}

}
