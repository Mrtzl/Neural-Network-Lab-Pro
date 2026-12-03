#pragma once
#include "nn.h"
#include <string>
#include <vector>

namespace nn {

struct Dataset {
    std::string name = "dataset";
    std::string sourceType = "csv";
    int n = 0;
    int d = 0;
    int classes = 0;
    std::vector<float> X;
    std::vector<int> y;
    std::vector<float> yReg;
    std::vector<unsigned char> images;
    std::vector<unsigned char> labels;
    int rows = 0;
    int cols = 0;
    Scaler scaler;
    std::vector<float> labelValues;

    void getBatch(const std::vector<int>& ids, int start, int count,
                  TensorPtr& xb, std::vector<int>& yb, TensorPtr& yreg) const;
};

Dataset loadCsv(const std::string& path, const std::string& delimiter, int targetCol,
                const std::string& featureCols, const std::string& scalerType, int maxSamples);
Dataset loadMnist(const std::string& imagesPath, const std::string& labelsPath, int maxSamples);
Json datasetSummary(const Dataset& ds);

}
