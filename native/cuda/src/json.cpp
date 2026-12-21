#include "json.h"

#include <charconv>
#include <system_error>

namespace ecq::json {

const Value* Value::find(const std::string& key) const {
    if (kind != Kind::Object) return nullptr;
    auto it = member_index.find(key);
    return it == member_index.end() ? nullptr : &members[it->second].second;
}

namespace {

constexpr int kMaxDepth = 256;

struct Parser {
    const char* begin;
    const char* p;
    const char* end;
    std::string& err;
    int depth = 0;

    bool fail(const char* msg) {
        err = std::string("json: ") + msg + " at byte " + std::to_string(p - begin);
        return false;
    }

    void ws() {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
    }

    bool literal(const char* word, size_t n) {
        if (static_cast<size_t>(end - p) < n) return fail("truncated literal");
        for (size_t i = 0; i < n; ++i)
            if (p[i] != word[i]) return fail("invalid literal");
        p += n;
        return true;
    }

    static void put_utf8(std::string& s, uint32_t cp) {
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool hex4(uint32_t& v) {
        if (end - p < 4) return fail("truncated \\u escape");
        v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("bad hex digit in \\u escape");
        }
        return true;
    }

    bool string(std::string& s) {
        ++p;  // opening quote
        s.clear();
        for (;;) {
            if (p >= end) return fail("unterminated string");
            unsigned char c = static_cast<unsigned char>(*p);
            if (c == '"') {
                ++p;
                return true;
            }
            if (c < 0x20) return fail("control character in string");
            if (c != '\\') {
                s.push_back(static_cast<char>(c));
                ++p;
                continue;
            }
            ++p;
            if (p >= end) return fail("truncated escape");
            char e = *p++;
            switch (e) {
                case '"': s.push_back('"'); break;
                case '\\': s.push_back('\\'); break;
                case '/': s.push_back('/'); break;
                case 'b': s.push_back('\b'); break;
                case 'f': s.push_back('\f'); break;
                case 'n': s.push_back('\n'); break;
                case 'r': s.push_back('\r'); break;
                case 't': s.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (end - p < 6 || p[0] != '\\' || p[1] != 'u') return fail("unpaired high surrogate");
                        p += 2;
                        uint32_t lo = 0;
                        if (!hex4(lo)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) return fail("invalid low surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail("unpaired low surrogate");
                    }
                    put_utf8(s, cp);
                    break;
                }
                default: return fail("invalid escape");
            }
        }
    }

    static bool digit(char c) { return c >= '0' && c <= '9'; }

    bool number(Value& v) {
        const char* start = p;
        bool integral = true;
        if (p < end && *p == '-') ++p;
        if (p >= end) return fail("truncated number");
        if (*p == '0') {
            ++p;
        } else if (digit(*p)) {
            while (p < end && digit(*p)) ++p;
        } else {
            return fail("invalid number");
        }
        if (p < end && *p == '.') {
            integral = false;
            ++p;
            if (p >= end || !digit(*p)) return fail("digit expected after decimal point");
            while (p < end && digit(*p)) ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            integral = false;
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            if (p >= end || !digit(*p)) return fail("digit expected in exponent");
            while (p < end && digit(*p)) ++p;
        }
        v.kind = Kind::Number;
        auto rd = std::from_chars(start, p, v.number);
        if (rd.ec != std::errc() || rd.ptr != p) return fail("number out of range");
        if (integral) {
            auto ri = std::from_chars(start, p, v.integer);
            v.is_int = ri.ec == std::errc() && ri.ptr == p;
        }
        return true;
    }

    bool value(Value& v) {
        ws();
        if (p >= end) return fail("value expected");
        switch (*p) {
            case 'n': v.kind = Kind::Null; return literal("null", 4);
            case 't': v.kind = Kind::Bool; v.boolean = true; return literal("true", 4);
            case 'f': v.kind = Kind::Bool; v.boolean = false; return literal("false", 5);
            case '"': v.kind = Kind::String; return string(v.str);
            case '[': return array(v);
            case '{': return object(v);
            default: return number(v);
        }
    }

    bool array(Value& v) {
        if (++depth > kMaxDepth) return fail("nesting too deep");
        v.kind = Kind::Array;
        ++p;
        ws();
        if (p < end && *p == ']') {
            ++p;
            --depth;
            return true;
        }
        for (;;) {
            v.items.emplace_back();
            if (!value(v.items.back())) return false;
            ws();
            if (p >= end) return fail("unterminated array");
            if (*p == ',') {
                ++p;
                continue;
            }
            if (*p == ']') {
                ++p;
                --depth;
                return true;
            }
            return fail("',' or ']' expected");
        }
    }

    bool object(Value& v) {
        if (++depth > kMaxDepth) return fail("nesting too deep");
        v.kind = Kind::Object;
        ++p;
        ws();
        if (p < end && *p == '}') {
            ++p;
            --depth;
            return true;
        }
        for (;;) {
            ws();
            if (p >= end || *p != '"') return fail("object key expected");
            std::string key;
            if (!string(key)) return false;
            ws();
            if (p >= end || *p != ':') return fail("':' expected");
            ++p;
            Value member;
            if (!value(member)) return false;
            auto it = v.member_index.find(key);
            if (it != v.member_index.end()) {
                v.members[it->second].second = std::move(member);
            } else {
                v.member_index.emplace(key, v.members.size());
                v.members.emplace_back(std::move(key), std::move(member));
            }
            ws();
            if (p >= end) return fail("unterminated object");
            if (*p == ',') {
                ++p;
                continue;
            }
            if (*p == '}') {
                ++p;
                --depth;
                return true;
            }
            return fail("',' or '}' expected");
        }
    }
};

}  // namespace

bool parse(const char* data, size_t n, Value& out, std::string& err) {
    out = Value{};
    Parser ps{data, data, data + n, err};
    if (!ps.value(out)) return false;
    ps.ws();
    if (ps.p != ps.end) return ps.fail("trailing data after value");
    return true;
}

bool get_i64(const Value& obj, const std::string& key, int64_t& out, std::string& err) {
    const Value* v = obj.find(key);
    if (!v || !v->is_number() || !v->is_int) {
        err = "manifest: '" + key + "' missing or not an integer";
        return false;
    }
    out = v->integer;
    return true;
}

bool get_u64(const Value& obj, const std::string& key, uint64_t& out, std::string& err) {
    int64_t i;
    if (!get_i64(obj, key, i, err)) return false;
    if (i < 0) {
        err = "manifest: '" + key + "' is negative";
        return false;
    }
    out = static_cast<uint64_t>(i);
    return true;
}

bool get_string(const Value& obj, const std::string& key, std::string& out, std::string& err) {
    const Value* v = obj.find(key);
    if (!v || !v->is_string()) {
        err = "manifest: '" + key + "' missing or not a string";
        return false;
    }
    out = v->str;
    return true;
}

}  // namespace ecq::json
