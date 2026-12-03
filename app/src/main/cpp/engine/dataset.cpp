#include "dataset.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <map>
#include <limits>
#include <stdexcept>

namespace nn {

static std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

static std::vector<std::string> splitLine(const std::string& line, char delim) {
    std::vector<std::string> out;
    std::string cur;
    bool q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (q) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; ++i; }
                else q = false;
            } else cur += c;
        } else {
            if (c == '"') q = true;
            else if (c == delim) { out.push_back(trim(cur)); cur.clear(); }
            else cur += c;
        }
    }
    out.push_back(trim(cur));
    return out;
}

static bool parseFloatStrict(const std::string& s, float& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str()) return false;
    while (*end && std::isspace((unsigned char)*end)) ++end;
    if (*end != '\0') return false;
    out = (float)v;
    return std::isfinite(v);
}

static char detectDelimiter(const std::string& line) {
    const char cands[4] = {',', ';', '\t', '|'};
    char best = ',';
    size_t bestCount = 0;
    for (char c : cands) {
        size_t cnt = (size_t)std::count(line.begin(), line.end(), c);
        if (cnt > bestCount) { bestCount = cnt; best = c; }
    }
    return best;
}

Dataset loadCsv(const std::string& path, const std::string& delimiter, int targetCol,
                const std::string& featureCols, const std::string& scalerType, int maxSamples) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open csv: " + path);
    Dataset ds;
    ds.sourceType = "csv";
    ds.name = path.substr(path.find_last_of("/\\") + 1);

    std::string firstLine;
    if (!std::getline(in, firstLine)) throw std::runtime_error("empty csv");
    if (!firstLine.empty() && firstLine.back() == '\r') firstLine.pop_back();
    char delim = delimiter.empty() || delimiter == "auto" ? detectDelimiter(firstLine) : delimiter[0];

    auto firstTokens = splitLine(firstLine, delim);
    bool hasHeader = false;
    for (const auto& t : firstTokens) {
        for (char c : t) if (std::isalpha((unsigned char)c)) { hasHeader = true; break; }
        if (hasHeader) break;
    }
    int ncols = (int)firstTokens.size();
    if (ncols < 2) throw std::runtime_error("csv needs at least 2 columns");
    if (targetCol < 0) targetCol = ncols - 1;
    if (targetCol >= ncols) throw std::runtime_error("target column out of range");

    std::vector<int> featCols;
    if (featureCols.empty()) {
        for (int j = 0; j < ncols; ++j) if (j != targetCol) featCols.push_back(j);
    } else {
        std::stringstream ss(featureCols);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            tok = trim(tok);
            if (tok.empty()) continue;
            int c = std::atoi(tok.c_str());
            if (c < 0 || c >= ncols) throw std::runtime_error("feature column out of range");
            if (c != targetCol) featCols.push_back(c);
        }
    }
    if (featCols.empty()) throw std::runtime_error("no feature columns selected");

    int cap = maxSamples > 0 ? maxSamples : 1000000;
    std::vector<std::vector<float>> raw;
    std::vector<float> rawTarget;
    std::vector<float> colSum((size_t)featCols.size(), 0.0f);
    std::vector<int> colCount((size_t)featCols.size(), 0);
    raw.reserve((size_t)std::min(cap, 4096));

    std::string line;
    while ((int)raw.size() < cap && std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto tokens = splitLine(line, delim);
        if ((int)tokens.size() < ncols) continue;
        float target = 0.0f;
        if (!parseFloatStrict(tokens[(size_t)targetCol], target)) continue;
        std::vector<float> row((size_t)featCols.size(), std::numeric_limits<float>::quiet_NaN());
        for (size_t k = 0; k < featCols.size(); ++k) {
            float v = 0.0f;
            if (parseFloatStrict(tokens[(size_t)featCols[k]], v)) {
                row[k] = v;
                colSum[k] += v;
                colCount[k]++;
            }
        }
        raw.push_back(std::move(row));
        rawTarget.push_back(target);
    }
    if (raw.empty()) throw std::runtime_error("no valid data rows in csv");

    for (size_t k = 0; k < featCols.size(); ++k) {
        float mean = colCount[k] > 0 ? colSum[k] / (float)colCount[k] : 0.0f;
        for (auto& r : raw) if (std::isnan(r[k])) r[k] = mean;
    }

    ds.n = (int)raw.size();
    ds.d = (int)featCols.size();
    ds.X.resize((size_t)ds.n * ds.d);
    for (int i = 0; i < ds.n; ++i)
        for (int j = 0; j < ds.d; ++j) ds.X[(size_t)i * ds.d + j] = raw[(size_t)i][(size_t)j];

    std::vector<float> uniq = rawTarget;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    ds.classes = (int)uniq.size();
    ds.labelValues = uniq;
    ds.y.resize((size_t)ds.n);
    ds.yReg.resize((size_t)ds.n);
    for (int i = 0; i < ds.n; ++i) {
        ds.yReg[(size_t)i] = rawTarget[(size_t)i];
        int idx = (int)(std::lower_bound(uniq.begin(), uniq.end(), rawTarget[(size_t)i]) - uniq.begin());
        ds.y[(size_t)i] = idx;
    }

    ds.scaler.type = scalerType.empty() ? "none" : scalerType;
    ds.scaler.fit(ds.X, ds.n, ds.d);
    ds.scaler.transform(ds.X, ds.n, ds.d);
    return ds;
}

static unsigned int readU32(std::ifstream& in) {
    unsigned char b[4];
    in.read((char*)b, 4);
    return ((unsigned int)b[0] << 24) | ((unsigned int)b[1] << 16) | ((unsigned int)b[2] << 8) | b[3];
}

Dataset loadMnist(const std::string& imagesPath, const std::string& labelsPath, int maxSamples) {
    std::ifstream imgs(imagesPath, std::ios::binary);
    if (!imgs) throw std::runtime_error("cannot open mnist images");
    unsigned int magic = readU32(imgs);
    if (magic != 2051) throw std::runtime_error("bad mnist image magic");
    unsigned int count = readU32(imgs);
    unsigned int rows = readU32(imgs);
    unsigned int cols = readU32(imgs);

    std::ifstream labs(labelsPath, std::ios::binary);
    if (!labs) throw std::runtime_error("cannot open mnist labels");
    unsigned int lmagic = readU32(labs);
    if (lmagic != 2049) throw std::runtime_error("bad mnist label magic");
    unsigned int lcount = readU32(labs);
    if (lcount != count) throw std::runtime_error("mnist count mismatch");

    int n = (int)count;
    int cap = maxSamples > 0 ? maxSamples : 1000000;
    if (n > cap) n = cap;
    size_t px = (size_t)rows * cols;

    Dataset ds;
    ds.sourceType = "mnist";
    ds.name = "MNIST";
    ds.n = n;
    ds.d = (int)px;
    ds.rows = (int)rows;
    ds.cols = (int)cols;
    ds.classes = 10;
    ds.images.resize((size_t)n * px);
    ds.labels.resize((size_t)n);
    ds.y.resize((size_t)n);
    ds.yReg.resize((size_t)n);
    ds.labelValues.clear();
    for (int c = 0; c < 10; ++c) ds.labelValues.push_back((float)c);
    for (int i = 0; i < n; ++i) {
        imgs.read((char*)ds.images.data() + (size_t)i * px, (std::streamsize)px);
        if (!imgs) throw std::runtime_error("truncated mnist images");
    }
    for (int i = 0; i < n; ++i) {
        unsigned char l = 0;
        labs.read((char*)&l, 1);
        if (!labs) throw std::runtime_error("truncated mnist labels");
        ds.labels[(size_t)i] = l;
        ds.y[(size_t)i] = (int)l;
        ds.yReg[(size_t)i] = (float)l;
    }
    ds.scaler.type = "none";
    return ds;
}

void Dataset::getBatch(const std::vector<int>& ids, int start, int count,
                       TensorPtr& xb, std::vector<int>& yb, TensorPtr& yreg) const {
    if (start < 0) start = 0;
    if (start + count > (int)ids.size()) count = (int)ids.size() - start;
    if (count < 0) count = 0;
    xb = makeTensor({count, d}, 0.0f);
    yb.resize((size_t)count);
    yreg = makeTensor({count, 1}, 0.0f);
    for (int i = 0; i < count; ++i) {
        int id = ids[(size_t)(start + i)];
        yb[(size_t)i] = y[(size_t)id];
        yreg->data[(size_t)i] = yReg[(size_t)id];
        if (sourceType == "mnist") {
            size_t base = (size_t)id * (size_t)d;
            for (int j = 0; j < d; ++j)
                xb->data[(size_t)i * d + j] = (float)images[base + (size_t)j] / 255.0f;
        } else {
            size_t base = (size_t)id * (size_t)d;
            for (int j = 0; j < d; ++j)
                xb->data[(size_t)i * d + j] = X[base + (size_t)j];
        }
    }
}

Json datasetSummary(const Dataset& ds) {
    Json j = Json::object();
    j["name"] = ds.name;
    j["type"] = ds.sourceType;
    j["samples"] = ds.n;
    j["features"] = ds.d;
    j["classes"] = ds.classes;
    j["scaler"] = ds.scaler.type;
    if (ds.sourceType == "mnist") {
        j["rows"] = ds.rows;
        j["cols"] = ds.cols;
    }
    Json counts = Json::array();
    std::vector<int> c((size_t)std::max(1, ds.classes), 0);
    for (int v : ds.y) if (v >= 0 && v < (int)c.size()) c[(size_t)v]++;
    for (int v : c) counts.push(v);
    j["classCounts"] = counts;
    return j;
}

}
