#pragma once
#include <vector>
#include <memory>
#include <functional>
#include <string>
#include <cmath>
#include <stdexcept>

namespace nn {

struct Tensor;
using TensorPtr = std::shared_ptr<Tensor>;

struct Tensor {
    std::vector<float> data;
    std::vector<int> shape;
    bool requires_grad = false;
    bool is_prob = false;
    TensorPtr grad;
    std::function<void()> backward_fn;
    std::vector<TensorPtr> inputs;

    Tensor() = default;
    explicit Tensor(std::vector<int> shp) : shape(std::move(shp)) {
        int n = 1;
        for (int s : shape) n *= s;
        data.assign((size_t)n, 0.0f);
    }
    int size() const {
        int n = 1;
        for (int s : shape) n *= s;
        return n;
    }
    int ndim() const { return (int)shape.size(); }
    float& operator[](size_t i) { return data[i]; }
    const float& operator[](size_t i) const { return data[i]; }
};

TensorPtr makeTensor(std::vector<int> shape, float fill = 0.0f);
TensorPtr makeTensor(std::vector<int> shape, std::vector<float> data);
TensorPtr onesLike(const TensorPtr& t);
TensorPtr zerosLike(const TensorPtr& t);
TensorPtr fromVector2D(const std::vector<float>& data, int rows, int cols);
void zeroGrad(const TensorPtr& t);
void accumulateGrad(const TensorPtr& t, const TensorPtr& g);

std::vector<int> broadcastShape(const std::vector<int>& a, const std::vector<int>& b);
std::vector<int> broadcastStrides(const std::vector<int>& shape, const std::vector<int>& outShape);

TensorPtr add(const TensorPtr& a, const TensorPtr& b);
TensorPtr sub(const TensorPtr& a, const TensorPtr& b);
TensorPtr mul(const TensorPtr& a, const TensorPtr& b);
TensorPtr divScalar(const TensorPtr& a, float s);
TensorPtr matmul(const TensorPtr& a, const TensorPtr& b);
TensorPtr transpose2d(const TensorPtr& a);
TensorPtr reshape(const TensorPtr& a, std::vector<int> shape);
TensorPtr sumAll(const TensorPtr& a);
TensorPtr meanAll(const TensorPtr& a);
TensorPtr relu(const TensorPtr& a);
TensorPtr sigmoid(const TensorPtr& a);
TensorPtr tanhAct(const TensorPtr& a);
TensorPtr softmaxRows(const TensorPtr& a);
TensorPtr mseLoss(const TensorPtr& pred, const TensorPtr& target);
TensorPtr crossEntropyLoss(const TensorPtr& logits, const std::vector<int>& labels);

void backward(const TensorPtr& root);

}
