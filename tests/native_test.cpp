#include "json.h"
#include "tensor.h"
#include "nn.h"
#include "dataset.h"
#include "model.h"
#include <cstdio>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>

using namespace nn;

static int failures = 0;
static void check(bool cond, const std::string& name) {
    if (cond) std::printf("[PASS] %s\n", name.c_str());
    else { std::printf("[FAIL] %s\n", name.c_str()); failures++; }
}

static bool closef(float a, float b, float tol = 1e-3f) { return std::fabs(a - b) <= tol; }

static void testJson() {
    Json j = Json::object();
    j["name"] = "test";
    j["n"] = 3;
    j["arr"] = Json::array();
    j["arr"].push(1.5);
    j["arr"].push("x");
    std::string s = j.dump();
    Json k = Json::parse(s);
    check(k.getStr("name") == "test" && k.getInt("n") == 3 && k["arr"].size() == 2, "json roundtrip");
}

static void testTensorMath() {
    auto a = makeTensor({2, 2}, {1, 2, 3, 4});
    auto b = makeTensor({2, 2}, {5, 6, 7, 8});
    auto c = matmul(a, b);
    check(closef(c->data[0], 19) && closef(c->data[1], 22) && closef(c->data[2], 43) && closef(c->data[3], 50), "matmul values");
    auto d = add(a, makeTensor({2}, {10, 20}));
    check(closef(d->data[0], 11) && closef(d->data[1], 22) && closef(d->data[2], 13) && closef(d->data[3], 24), "broadcast add");
    auto t = transpose2d(a);
    check(t->shape[0] == 2 && closef(t->data[1], 3), "transpose");
    auto r = reshape(a, {4});
    check(r->size() == 4 && closef(r->data[3], 4), "reshape");
    auto sm = softmaxRows(makeTensor({1, 3}, {1, 2, 3}));
    float sum = sm->data[0] + sm->data[1] + sm->data[2];
    check(closef(sum, 1.0f, 1e-5f) && sm->data[2] > sm->data[1], "softmax");
}

static void testGradientCheck() {
    ModelSpec spec;
    spec.name = "gc";
    spec.task = "regression";
    spec.inputDim = 2;
    spec.layers = {{"linear", 2, 3}, {"tanh", 0, 0}, {"linear", 3, 1}};
    Model model(spec, 7);
    Dataset ds;
    ds.n = 4;
    ds.d = 2;
    ds.classes = 2;
    ds.X = {0.1f, 0.2f, 0.3f, -0.4f, -0.2f, 0.5f, 0.7f, 0.1f};
    ds.y = {0, 0, 1, 1};
    ds.yReg = {0.5f, -0.2f, 0.3f, 0.9f};
    ds.scaler.type = "none";

    auto computeLoss = [&]() {
        TensorPtr x = makeTensor({4, 2}, ds.X);
        TensorPtr y = makeTensor({4, 1}, ds.yReg);
        TensorPtr out = model.forward(x);
        return mseLoss(out, y);
    };

    for (auto& p : model.params) p->grad.reset();
    TensorPtr loss = computeLoss();
    backward(loss);
    float maxRel = 0.0f;
    for (size_t pi = 0; pi < model.params.size(); ++pi) {
        auto p = model.params[pi];
        if (!p->grad) { check(false, "missing grad"); return; }
        for (size_t i = 0; i < p->data.size(); i += 3) {
            float orig = p->data[i];
            float eps = 1e-2f;
            p->data[i] = orig + eps;
            float lp = computeLoss()->data[0];
            p->data[i] = orig - eps;
            float lm = computeLoss()->data[0];
            p->data[i] = orig;
            float num = (lp - lm) / (2 * eps);
            float ana = p->grad->data[i];
            float denom = std::max(1e-3f, std::fabs(num) + std::fabs(ana));
            float rel = std::fabs(num - ana) / denom;
            if (rel > maxRel) maxRel = rel;
        }
    }
    std::printf("       max relative grad error: %.5f\n", maxRel);
    check(maxRel < 0.05f, "gradient check");
}

static Dataset makeXor() {
    Dataset ds;
    ds.n = 4;
    ds.d = 2;
    ds.classes = 2;
    ds.X = {0, 0, 0, 1, 1, 0, 1, 1};
    ds.y = {0, 1, 1, 0};
    ds.yReg = {0, 1, 1, 0};
    ds.labelValues = {0, 1};
    ds.scaler.type = "none";
    ds.name = "xor";
    return ds;
}

static void testTraining() {
    ModelSpec spec;
    spec.name = "xor_mlp";
    spec.task = "classification";
    spec.inputDim = 2;
    spec.layers = {{"linear", 2, 8}, {"tanh", 0, 0}, {"linear", 8, 2}};
    Model model(spec, 11);
    Dataset ds = makeXor();
    TrainConfig cfg;
    cfg.epochs = 400;
    cfg.batchSize = 4;
    cfg.lr = 0.05f;
    cfg.optimizer = "adam";
    cfg.loss = "cross_entropy";
    cfg.valSplit = 0.0f;
    cfg.seed = 3;
    auto res = trainModel(model, ds, cfg, nullptr);
    check(res.status == "completed" && !res.history.empty(), "training completes");
    float first = res.history.front().trainLoss;
    float last = res.history.back().trainLoss;
    std::printf("       xor loss %.4f -> %.4f acc %.3f\n", first, last, res.history.back().trainAcc);
    check(last < 0.05f && res.history.back().trainAcc > 0.99f, "xor converges");

    std::string state = model.saveState().dump();
    Model model2(spec, 99);
    model2.loadState(Json::parse(state));
    auto p1 = model.predictRow({1, 0});
    auto p2 = model2.predictRow({1, 0});
    check(p1["label"].num == p2["label"].num && closef((float)p1["confidence"].num, (float)p2["confidence"].num), "checkpoint roundtrip");
}

static void testCsvAndScaler() {
    const char* path = "/tmp/nnlab_test.csv";
    std::ofstream f(path);
    f << "x1,x2,label\n";
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-2, 2);
    for (int i = 0; i < 200; ++i) {
        float a = u(rng), b = u(rng);
        int lab = (a * a + b * b > 1.5f) ? 1 : 0;
        f << a << "," << b << "," << lab << "\n";
    }
    f.close();
    Dataset ds = loadCsv(path, "auto", 2, "", "standard", 1000);
    check(ds.n == 200 && ds.d == 2 && ds.classes == 2, "csv load");
    check(ds.scaler.type == "standard" && ds.scaler.mean.size() == 2, "scaler fit");

    ModelSpec spec;
    spec.name = "csv_mlp";
    spec.task = "classification";
    spec.inputDim = 2;
    spec.layers = {{"linear", 2, 12}, {"relu", 0, 0}, {"linear", 12, 2}};
    Model model(spec, 2);
    TrainConfig cfg;
    cfg.epochs = 30;
    cfg.batchSize = 16;
    cfg.lr = 0.01f;
    cfg.optimizer = "adam";
    cfg.loss = "cross_entropy";
    cfg.valSplit = 0.2f;
    auto res = trainModel(model, ds, cfg, nullptr);
    std::printf("       csv val acc %.3f loss %.4f\n", res.history.back().valAcc, res.history.back().valLoss);
    check(res.history.back().valAcc > 0.8f, "csv training accuracy");
}

static void testMnistParser() {
    const char* ip = "/tmp/nnlab_test_images.idx";
    const char* lp = "/tmp/nnlab_test_labels.idx";
    {
        std::ofstream f(ip, std::ios::binary);
        unsigned char hdr[16] = {0,0,8,3, 0,0,0,10, 0,0,0,2, 0,0,0,2};
        f.write((char*)hdr, 16);
        for (int i = 0; i < 10 * 4; ++i) { unsigned char v = (unsigned char)(i * 7); f.write((char*)&v, 1); }
    }
    {
        std::ofstream f(lp, std::ios::binary);
        unsigned char hdr[8] = {0,0,8,1, 0,0,0,10};
        f.write((char*)hdr, 8);
        for (int i = 0; i < 10; ++i) { unsigned char v = (unsigned char)(i % 10); f.write((char*)&v, 1); }
    }
    Dataset ds = loadMnist(ip, lp, 0);
    check(ds.n == 10 && ds.d == 4 && ds.classes == 10 && ds.rows == 2 && ds.cols == 2, "mnist parser");
    TensorPtr xb, yr;
    std::vector<int> yb;
    std::vector<int> ids = {0, 1};
    ds.getBatch(ids, 0, 2, xb, yb, yr);
    check(xb->shape[0] == 2 && xb->shape[1] == 4 && closef(xb->data[0], 0.0f) && yb[0] == 0 && yb[1] == 1, "mnist batch");
}

int main() {
    std::printf("Neural Network Lab native engine tests\n");
    testJson();
    testTensorMath();
    testGradientCheck();
    testTraining();
    testCsvAndScaler();
    testMnistParser();
    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
