#include "tensor.h"
#include <algorithm>
#include <cstring>
#include <unordered_set>
#include <limits>

namespace nn {

TensorPtr makeTensor(std::vector<int> shape, float fill) {
    auto t = std::make_shared<Tensor>(std::move(shape));
    if (fill != 0.0f) std::fill(t->data.begin(), t->data.end(), fill);
    return t;
}

TensorPtr makeTensor(std::vector<int> shape, std::vector<float> data) {
    auto t = std::make_shared<Tensor>(std::move(shape));
    t->data = std::move(data);
    return t;
}

TensorPtr onesLike(const TensorPtr& t) {
    auto r = makeTensor(t->shape, 1.0f);
    return r;
}

TensorPtr zerosLike(const TensorPtr& t) {
    return makeTensor(t->shape, 0.0f);
}

TensorPtr fromVector2D(const std::vector<float>& data, int rows, int cols) {
    return makeTensor({rows, cols}, data);
}

void zeroGrad(const TensorPtr& t) {
    if (t) t->grad.reset();
}

void accumulateGrad(const TensorPtr& t, const TensorPtr& g) {
    if (!t || !g) return;
    if (!t->grad) {
        t->grad = makeTensor(t->shape, 0.0f);
    }
    if (t->grad->data.size() != g->data.size()) return;
    for (size_t i = 0; i < g->data.size(); ++i) t->grad->data[i] += g->data[i];
}

std::vector<int> broadcastShape(const std::vector<int>& a, const std::vector<int>& b) {
    int nd = (int)std::max(a.size(), b.size());
    std::vector<int> out((size_t)nd);
    for (int i = 0; i < nd; ++i) {
        int da = i - (nd - (int)a.size());
        int db = i - (nd - (int)b.size());
        int sa = da >= 0 ? a[(size_t)da] : 1;
        int sb = db >= 0 ? b[(size_t)db] : 1;
        if (sa != sb && sa != 1 && sb != 1) throw std::runtime_error("shape mismatch in broadcast");
        out[(size_t)i] = std::max(sa, sb);
    }
    return out;
}

std::vector<int> broadcastStrides(const std::vector<int>& shape, const std::vector<int>& outShape) {
    int nd = (int)outShape.size();
    int offset = nd - (int)shape.size();
    std::vector<int> s(shape.size());
    int running = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        s[(size_t)i] = running;
        running *= shape[(size_t)i];
    }
    std::vector<int> strides((size_t)nd, 0);
    for (int i = 0; i < nd; ++i) {
        int di = i - offset;
        if (di >= 0 && shape[(size_t)di] != 1) strides[(size_t)i] = s[(size_t)di];
    }
    return strides;
}

static inline int broadcastOffset(int lin, const std::vector<int>& outShape, const std::vector<int>& strides) {
    int off = 0;
    int rem = lin;
    for (int d = (int)outShape.size() - 1; d >= 0; --d) {
        int sz = outShape[(size_t)d];
        int i = rem % sz;
        rem /= sz;
        off += i * strides[(size_t)d];
    }
    return off;
}

static TensorPtr reduceGrad(const TensorPtr& g, const std::vector<int>& targetShape) {
    auto r = makeTensor(targetShape, 0.0f);
    if (g->shape == targetShape) {
        for (size_t i = 0; i < g->data.size(); ++i) r->data[i] += g->data[i];
        return r;
    }
    auto st = broadcastStrides(targetShape, g->shape);
    for (int lin = 0; lin < g->size(); ++lin) {
        int off = broadcastOffset(lin, g->shape, st);
        r->data[(size_t)off] += g->data[(size_t)lin];
    }
    return r;
}

static TensorPtr rawBroadcastMul(const TensorPtr& a, const TensorPtr& b) {
    auto outShape = broadcastShape(a->shape, b->shape);
    auto sa = broadcastStrides(a->shape, outShape);
    auto sb = broadcastStrides(b->shape, outShape);
    auto out = makeTensor(outShape, 0.0f);
    for (int lin = 0; lin < out->size(); ++lin) {
        int oa = broadcastOffset(lin, outShape, sa);
        int ob = broadcastOffset(lin, outShape, sb);
        out->data[(size_t)lin] = a->data[(size_t)oa] * b->data[(size_t)ob];
    }
    return out;
}

static void matmulRaw(const float* A, const float* B, float* C, int M, int K, int N) {
    for (int i = 0; i < M; ++i) {
        float* c = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) c[j] = 0.0f;
        const float* arow = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            float av = arow[k];
            if (av == 0.0f) continue;
            const float* brow = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) c[j] += av * brow[j];
        }
    }
}

TensorPtr add(const TensorPtr& a, const TensorPtr& b) {
    auto outShape = broadcastShape(a->shape, b->shape);
    auto sa = broadcastStrides(a->shape, outShape);
    auto sb = broadcastStrides(b->shape, outShape);
    auto out = makeTensor(outShape, 0.0f);
    for (int lin = 0; lin < out->size(); ++lin) {
        int oa = broadcastOffset(lin, outShape, sa);
        int ob = broadcastOffset(lin, outShape, sb);
        out->data[(size_t)lin] = a->data[(size_t)oa] + b->data[(size_t)ob];
    }
    out->requires_grad = a->requires_grad || b->requires_grad;
    out->inputs = {a, b};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, b, oraw]() {
            if (!oraw->grad) return;
            accumulateGrad(a, reduceGrad(oraw->grad, a->shape));
            accumulateGrad(b, reduceGrad(oraw->grad, b->shape));
        };
    }
    return out;
}

TensorPtr sub(const TensorPtr& a, const TensorPtr& b) {
    auto outShape = broadcastShape(a->shape, b->shape);
    auto sa = broadcastStrides(a->shape, outShape);
    auto sb = broadcastStrides(b->shape, outShape);
    auto out = makeTensor(outShape, 0.0f);
    for (int lin = 0; lin < out->size(); ++lin) {
        int oa = broadcastOffset(lin, outShape, sa);
        int ob = broadcastOffset(lin, outShape, sb);
        out->data[(size_t)lin] = a->data[(size_t)oa] - b->data[(size_t)ob];
    }
    out->requires_grad = a->requires_grad || b->requires_grad;
    out->inputs = {a, b};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, b, oraw]() {
            if (!oraw->grad) return;
            auto ga = reduceGrad(oraw->grad, a->shape);
            accumulateGrad(a, ga);
            auto gb = reduceGrad(oraw->grad, b->shape);
            for (auto& v : gb->data) v = -v;
            accumulateGrad(b, gb);
        };
    }
    return out;
}

TensorPtr mul(const TensorPtr& a, const TensorPtr& b) {
    auto outShape = broadcastShape(a->shape, b->shape);
    auto sa = broadcastStrides(a->shape, outShape);
    auto sb = broadcastStrides(b->shape, outShape);
    auto out = makeTensor(outShape, 0.0f);
    for (int lin = 0; lin < out->size(); ++lin) {
        int oa = broadcastOffset(lin, outShape, sa);
        int ob = broadcastOffset(lin, outShape, sb);
        out->data[(size_t)lin] = a->data[(size_t)oa] * b->data[(size_t)ob];
    }
    out->requires_grad = a->requires_grad || b->requires_grad;
    out->inputs = {a, b};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, b, oraw]() {
            if (!oraw->grad) return;
            auto ga = rawBroadcastMul(oraw->grad, b);
            accumulateGrad(a, reduceGrad(ga, a->shape));
            auto gb = rawBroadcastMul(oraw->grad, a);
            accumulateGrad(b, reduceGrad(gb, b->shape));
        };
    }
    return out;
}

TensorPtr divScalar(const TensorPtr& a, float s) {
    auto out = makeTensor(a->shape, 0.0f);
    float inv = 1.0f / s;
    for (size_t i = 0; i < a->data.size(); ++i) out->data[i] = a->data[i] * inv;
    out->requires_grad = a->requires_grad;
    out->inputs = {a};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, oraw, inv]() {
            if (!oraw->grad) return;
            auto g = makeTensor(oraw->shape, 0.0f);
            for (size_t i = 0; i < g->data.size(); ++i) g->data[i] = oraw->grad->data[i] * inv;
            accumulateGrad(a, g);
        };
    }
    return out;
}

TensorPtr matmul(const TensorPtr& a, const TensorPtr& b) {
    if (a->ndim() != 2 || b->ndim() != 2) throw std::runtime_error("matmul expects 2D tensors");
    int M = a->shape[0], K = a->shape[1], K2 = b->shape[0], N = b->shape[1];
    if (K != K2) throw std::runtime_error("matmul inner dimension mismatch");
    auto out = makeTensor({M, N}, 0.0f);
    matmulRaw(a->data.data(), b->data.data(), out->data.data(), M, K, N);
    out->requires_grad = a->requires_grad || b->requires_grad;
    out->inputs = {a, b};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, b, oraw, M, K, N]() {
            if (!oraw->grad) return;
            const float* G = oraw->grad->data.data();
            if (a->requires_grad) {
                auto ga = makeTensor({M, K}, 0.0f);
                for (int i = 0; i < M; ++i) {
                    for (int j = 0; j < N; ++j) {
                        float g = G[(size_t)i * N + j];
                        if (g == 0.0f) continue;
                        for (int k = 0; k < K; ++k) ga->data[(size_t)i * K + k] += g * b->data[(size_t)k * N + j];
                    }
                }
                accumulateGrad(a, ga);
            }
            if (b->requires_grad) {
                auto gb = makeTensor({K, N}, 0.0f);
                for (int i = 0; i < M; ++i) {
                    for (int k = 0; k < K; ++k) {
                        float av = a->data[(size_t)i * K + k];
                        if (av == 0.0f) continue;
                        for (int j = 0; j < N; ++j) gb->data[(size_t)k * N + j] += av * G[(size_t)i * N + j];
                    }
                }
                accumulateGrad(b, gb);
            }
        };
    }
    return out;
}

TensorPtr transpose2d(const TensorPtr& a) {
    if (a->ndim() != 2) throw std::runtime_error("transpose2d expects 2D tensor");
    int M = a->shape[0], N = a->shape[1];
    auto out = makeTensor({N, M}, 0.0f);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j)
            out->data[(size_t)j * M + i] = a->data[(size_t)i * N + j];
    out->requires_grad = a->requires_grad;
    out->inputs = {a};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, oraw, M, N]() {
            if (!oraw->grad) return;
            auto g = makeTensor({M, N}, 0.0f);
            for (int i = 0; i < M; ++i)
                for (int j = 0; j < N; ++j)
                    g->data[(size_t)i * N + j] = oraw->grad->data[(size_t)j * M + i];
            accumulateGrad(a, g);
        };
    }
    return out;
}

TensorPtr reshape(const TensorPtr& a, std::vector<int> shape) {
    int n = 1;
    for (int s : shape) n *= s;
    if (n != a->size()) throw std::runtime_error("reshape size mismatch");
    auto out = makeTensor(shape, a->data);
    out->requires_grad = a->requires_grad;
    out->inputs = {a};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        std::vector<int> orig = a->shape;
        out->backward_fn = [a, oraw, orig]() {
            if (!oraw->grad) return;
            auto g = makeTensor(orig, oraw->grad->data);
            accumulateGrad(a, g);
        };
    }
    return out;
}

TensorPtr sumAll(const TensorPtr& a) {
    auto out = makeTensor({1}, 0.0f);
    float s = 0.0f;
    for (float v : a->data) s += v;
    out->data[0] = s;
    out->requires_grad = a->requires_grad;
    out->inputs = {a};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, oraw]() {
            if (!oraw->grad) return;
            auto g = makeTensor(a->shape, oraw->grad->data[0]);
            accumulateGrad(a, g);
        };
    }
    return out;
}

TensorPtr meanAll(const TensorPtr& a) {
    auto out = makeTensor({1}, 0.0f);
    float s = 0.0f;
    for (float v : a->data) s += v;
    float inv = 1.0f / (float)a->size();
    out->data[0] = s * inv;
    out->requires_grad = a->requires_grad;
    out->inputs = {a};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, oraw, inv]() {
            if (!oraw->grad) return;
            auto g = makeTensor(a->shape, oraw->grad->data[0] * inv);
            accumulateGrad(a, g);
        };
    }
    return out;
}

TensorPtr relu(const TensorPtr& a) {
    auto out = makeTensor(a->shape, 0.0f);
    for (size_t i = 0; i < a->data.size(); ++i) out->data[i] = a->data[i] > 0.0f ? a->data[i] : 0.0f;
    out->requires_grad = a->requires_grad;
    out->inputs = {a};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, oraw]() {
            if (!oraw->grad) return;
            auto g = makeTensor(a->shape, 0.0f);
            for (size_t i = 0; i < a->data.size(); ++i) g->data[i] = a->data[i] > 0.0f ? oraw->grad->data[i] : 0.0f;
            accumulateGrad(a, g);
        };
    }
    return out;
}

TensorPtr sigmoid(const TensorPtr& a) {
    auto out = makeTensor(a->shape, 0.0f);
    for (size_t i = 0; i < a->data.size(); ++i) {
        float x = a->data[i];
        out->data[i] = 1.0f / (1.0f + std::exp(-x));
    }
    out->requires_grad = a->requires_grad;
    out->inputs = {a};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, oraw]() {
            if (!oraw->grad) return;
            auto g = makeTensor(a->shape, 0.0f);
            for (size_t i = 0; i < a->data.size(); ++i) {
                float y = oraw->data[i];
                g->data[i] = oraw->grad->data[i] * y * (1.0f - y);
            }
            accumulateGrad(a, g);
        };
    }
    return out;
}

TensorPtr tanhAct(const TensorPtr& a) {
    auto out = makeTensor(a->shape, 0.0f);
    for (size_t i = 0; i < a->data.size(); ++i) out->data[i] = std::tanh(a->data[i]);
    out->requires_grad = a->requires_grad;
    out->inputs = {a};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, oraw]() {
            if (!oraw->grad) return;
            auto g = makeTensor(a->shape, 0.0f);
            for (size_t i = 0; i < a->data.size(); ++i) {
                float y = oraw->data[i];
                g->data[i] = oraw->grad->data[i] * (1.0f - y * y);
            }
            accumulateGrad(a, g);
        };
    }
    return out;
}

TensorPtr softmaxRows(const TensorPtr& a) {
    if (a->ndim() != 2) throw std::runtime_error("softmax expects 2D tensor");
    int B = a->shape[0], C = a->shape[1];
    auto out = makeTensor({B, C}, 0.0f);
    for (int i = 0; i < B; ++i) {
        const float* row = a->data.data() + (size_t)i * C;
        float* orow = out->data.data() + (size_t)i * C;
        float mx = row[0];
        for (int j = 1; j < C; ++j) mx = std::max(mx, row[j]);
        float sum = 0.0f;
        for (int j = 0; j < C; ++j) { orow[j] = std::exp(row[j] - mx); sum += orow[j]; }
        float inv = 1.0f / sum;
        for (int j = 0; j < C; ++j) orow[j] *= inv;
    }
    out->requires_grad = a->requires_grad;
    out->is_prob = true;
    out->inputs = {a};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [a, oraw, B, C]() {
            if (!oraw->grad) return;
            auto g = makeTensor({B, C}, 0.0f);
            for (int i = 0; i < B; ++i) {
                const float* y = oraw->data.data() + (size_t)i * C;
                const float* dy = oraw->grad->data.data() + (size_t)i * C;
                float dot = 0.0f;
                for (int j = 0; j < C; ++j) dot += dy[j] * y[j];
                for (int j = 0; j < C; ++j) g->data[(size_t)i * C + j] = y[j] * (dy[j] - dot);
            }
            accumulateGrad(a, g);
        };
    }
    return out;
}

TensorPtr mseLoss(const TensorPtr& pred, const TensorPtr& target) {
    if (pred->shape != target->shape) throw std::runtime_error("mse shape mismatch");
    int N = pred->size();
    auto out = makeTensor({1}, 0.0f);
    float s = 0.0f;
    for (int i = 0; i < N; ++i) {
        float d = pred->data[(size_t)i] - target->data[(size_t)i];
        s += d * d;
    }
    float inv = 1.0f / (float)N;
    out->data[0] = s * inv;
    out->requires_grad = pred->requires_grad || target->requires_grad;
    out->inputs = {pred, target};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        out->backward_fn = [pred, target, oraw, N, inv]() {
            if (!oraw->grad) return;
            float gs = oraw->grad->data[0] * 2.0f * inv;
            if (pred->requires_grad) {
                auto g = makeTensor(pred->shape, 0.0f);
                for (int i = 0; i < N; ++i) g->data[(size_t)i] = gs * (pred->data[(size_t)i] - target->data[(size_t)i]);
                accumulateGrad(pred, g);
            }
            if (target->requires_grad) {
                auto g = makeTensor(target->shape, 0.0f);
                for (int i = 0; i < N; ++i) g->data[(size_t)i] = -gs * (pred->data[(size_t)i] - target->data[(size_t)i]);
                accumulateGrad(target, g);
            }
        };
    }
    return out;
}

TensorPtr crossEntropyLoss(const TensorPtr& logits, const std::vector<int>& labels) {
    if (logits->ndim() != 2) throw std::runtime_error("cross entropy expects 2D logits");
    int B = logits->shape[0], C = logits->shape[1];
    if ((int)labels.size() != B) throw std::runtime_error("label count mismatch");
    auto out = makeTensor({1}, 0.0f);
    float loss = 0.0f;
    std::vector<float> probs((size_t)B * C, 0.0f);
    for (int i = 0; i < B; ++i) {
        int lab = labels[(size_t)i];
        if (lab < 0 || lab >= C) throw std::runtime_error("label out of range");
        const float* row = logits->data.data() + (size_t)i * C;
        float* prow = probs.data() + (size_t)i * C;
        if (logits->is_prob) {
            for (int j = 0; j < C; ++j) prow[j] = std::max(row[j], 1e-7f);
            loss += -std::log(prow[lab]);
        } else {
            float mx = row[0];
            for (int j = 1; j < C; ++j) mx = std::max(mx, row[j]);
            float sum = 0.0f;
            for (int j = 0; j < C; ++j) { prow[j] = std::exp(row[j] - mx); sum += prow[j]; }
            float inv = 1.0f / sum;
            for (int j = 0; j < C; ++j) prow[j] *= inv;
            loss += -(row[lab] - mx - std::log(sum));
        }
    }
    float invB = 1.0f / (float)B;
    out->data[0] = loss * invB;
    out->requires_grad = logits->requires_grad;
    out->inputs = {logits};
    if (out->requires_grad) {
        Tensor* oraw = out.get();
        bool wasProb = logits->is_prob;
        out->backward_fn = [logits, oraw, labels, probs, B, C, invB, wasProb]() {
            if (!oraw->grad) return;
            float gs = oraw->grad->data[0] * invB;
            auto g = makeTensor({B, C}, 0.0f);
            for (int i = 0; i < B; ++i) {
                int lab = labels[(size_t)i];
                for (int j = 0; j < C; ++j) {
                    float p = probs[(size_t)i * C + j];
                    if (wasProb) {
                        g->data[(size_t)i * C + j] = (j == lab) ? -gs / p : 0.0f;
                    } else {
                        float d = p;
                        if (j == lab) d -= 1.0f;
                        g->data[(size_t)i * C + j] = gs * d;
                    }
                }
            }
            accumulateGrad(logits, g);
        };
    }
    return out;
}

void backward(const TensorPtr& root) {
    if (!root) return;
    std::vector<TensorPtr> topo;
    std::unordered_set<Tensor*> visited;
    std::function<void(const TensorPtr&)> dfs = [&](const TensorPtr& t) {
        if (!t || visited.count(t.get())) return;
        visited.insert(t.get());
        for (auto& p : t->inputs) dfs(p);
        topo.push_back(t);
    };
    dfs(root);
    if (!root->grad) root->grad = onesLike(root);
    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        TensorPtr node = *it;
        if (node->backward_fn && node->requires_grad) node->backward_fn();
    }
}

}
