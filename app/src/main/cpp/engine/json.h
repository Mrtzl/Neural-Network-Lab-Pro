#pragma once
#include <string>
#include <vector>
#include <utility>
#include <sstream>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <stdexcept>

namespace nn {

class Json {
public:
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ };
    Type type = NUL;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    Json() {}
    Json(bool v) : type(BOOL), b(v) {}
    Json(double v) : type(NUM), num(v) {}
    Json(int v) : type(NUM), num(v) {}
    Json(long v) : type(NUM), num((double)v) {}
    Json(long long v) : type(NUM), num((double)v) {}
    Json(unsigned int v) : type(NUM), num((double)v) {}
    Json(unsigned long v) : type(NUM), num((double)v) {}
    Json(const char* v) : type(STR), str(v) {}
    Json(const std::string& v) : type(STR), str(v) {}

    static Json array() { Json j; j.type = ARR; return j; }
    static Json object() { Json j; j.type = OBJ; return j; }

    bool isNull() const { return type == NUL; }
    bool isObj() const { return type == OBJ; }
    bool isArr() const { return type == ARR; }
    bool isNum() const { return type == NUM; }
    bool isStr() const { return type == STR; }
    bool isBool() const { return type == BOOL; }

    Json& operator[](const std::string& k) {
        if (type != OBJ) { type = OBJ; obj.clear(); }
        for (auto& p : obj) if (p.first == k) return p.second;
        obj.emplace_back(k, Json());
        return obj.back().second;
    }
    const Json& operator[](const std::string& k) const {
        static const Json nullJson;
        if (type == OBJ) for (auto& p : obj) if (p.first == k) return p.second;
        return nullJson;
    }
    Json& operator[](size_t i) { return arr[i]; }
    const Json& operator[](size_t i) const { return arr[i]; }
    size_t size() const { return type == ARR ? arr.size() : obj.size(); }
    void push(const Json& v) { if (type != ARR) { type = ARR; arr.clear(); } arr.push_back(v); }

    bool has(const std::string& k) const {
        if (type != OBJ) return false;
        for (auto& p : obj) if (p.first == k) return true;
        return false;
    }
    std::string getStr(const std::string& k, const std::string& d = "") const {
        const Json& v = (*this)[k]; return v.isStr() ? v.str : d;
    }
    double getNum(const std::string& k, double d = 0) const {
        const Json& v = (*this)[k]; return v.isNum() ? v.num : d;
    }
    int getInt(const std::string& k, int d = 0) const { return (int)getNum(k, d); }
    bool getBool(const std::string& k, bool d = false) const {
        const Json& v = (*this)[k]; return v.isBool() ? v.b : d;
    }

    std::string dump() const { std::string o; write(o); return o; }

    static Json parse(const std::string& s) {
        size_t i = 0;
        Json j = parseValue(s, i);
        skip(s, i);
        return j;
    }

private:
    static void writeString(std::string& o, const std::string& s) {
        o += '"';
        for (char c : s) {
            switch (c) {
                case '"': o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\n': o += "\\n"; break;
                case '\r': o += "\\r"; break;
                case '\t': o += "\\t"; break;
                default:
                    if ((unsigned char)c < 0x20) {
                        char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char)c); o += buf;
                    } else o += c;
            }
        }
        o += '"';
    }
    void write(std::string& o) const {
        switch (type) {
            case NUL: o += "null"; break;
            case BOOL: o += b ? "true" : "false"; break;
            case NUM: {
                if (num == (long long)num && std::abs(num) < 1e15) {
                    char buf[32]; snprintf(buf, sizeof(buf), "%lld", (long long)num); o += buf;
                } else {
                    char buf[40]; snprintf(buf, sizeof(buf), "%.9g", num); o += buf;
                }
                break;
            }
            case STR: writeString(o, str); break;
            case ARR:
                o += '[';
                for (size_t i = 0; i < arr.size(); ++i) { if (i) o += ','; arr[i].write(o); }
                o += ']';
                break;
            case OBJ:
                o += '{';
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i) o += ',';
                    writeString(o, obj[i].first);
                    o += ':';
                    obj[i].second.write(o);
                }
                o += '}';
                break;
        }
    }
    static void skip(const std::string& s, size_t& i) {
        while (i < s.size() && std::isspace((unsigned char)s[i])) ++i;
    }
    static std::string parseString(const std::string& s, size_t& i) {
        std::string out;
        ++i;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return out;
            if (c == '\\') {
                if (i >= s.size()) break;
                char e = s[i++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (i + 4 <= s.size()) {
                            int code = (int)strtol(s.substr(i, 4).c_str(), nullptr, 16);
                            i += 4;
                            if (code < 0x80) out += (char)code;
                            else if (code < 0x800) {
                                out += (char)(0xC0 | (code >> 6));
                                out += (char)(0x80 | (code & 0x3F));
                            } else {
                                out += (char)(0xE0 | (code >> 12));
                                out += (char)(0x80 | ((code >> 6) & 0x3F));
                                out += (char)(0x80 | (code & 0x3F));
                            }
                        }
                        break;
                    }
                    default: out += e;
                }
            } else out += c;
        }
        throw std::runtime_error("invalid json string");
    }
    static Json parseValue(const std::string& s, size_t& i) {
        skip(s, i);
        if (i >= s.size()) throw std::runtime_error("unexpected end of json");
        char c = s[i];
        if (c == '{') {
            ++i;
            Json j = Json::object();
            skip(s, i);
            if (i < s.size() && s[i] == '}') { ++i; return j; }
            while (true) {
                skip(s, i);
                if (i >= s.size() || s[i] != '"') throw std::runtime_error("expected json key");
                std::string key = parseString(s, i);
                skip(s, i);
                if (i >= s.size() || s[i] != ':') throw std::runtime_error("expected ':'");
                ++i;
                j.obj.emplace_back(key, parseValue(s, i));
                skip(s, i);
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; break; }
                throw std::runtime_error("expected ',' or '}'");
            }
            return j;
        }
        if (c == '[') {
            ++i;
            Json j = Json::array();
            skip(s, i);
            if (i < s.size() && s[i] == ']') { ++i; return j; }
            while (true) {
                j.arr.push_back(parseValue(s, i));
                skip(s, i);
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; break; }
                throw std::runtime_error("expected ',' or ']'");
            }
            return j;
        }
        if (c == '"') return Json(parseString(s, i));
        if (c == 't' && s.compare(i, 4, "true") == 0) { i += 4; return Json(true); }
        if (c == 'f' && s.compare(i, 5, "false") == 0) { i += 5; return Json(false); }
        if (c == 'n' && s.compare(i, 4, "null") == 0) { i += 4; return Json(); }
        size_t start = i;
        if (s[i] == '-' || s[i] == '+') ++i;
        while (i < s.size() && (std::isdigit((unsigned char)s[i]) || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '-' || s[i] == '+')) ++i;
        if (start == i) throw std::runtime_error("invalid json value");
        return Json(std::strtod(s.substr(start, i - start).c_str(), nullptr));
    }
};

}
