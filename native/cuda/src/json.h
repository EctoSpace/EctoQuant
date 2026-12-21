// Minimal JSON reader for the .ecqf manifest trailer (RFC 8259). Numbers keep an exact int64 when the
// literal has no fraction or exponent, so tensor offsets above 2^53 stay exact.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ecq::json {

enum class Kind { Null, Bool, Number, String, Array, Object };

struct Value {
    Kind kind = Kind::Null;
    bool boolean = false;
    double number = 0.0;
    bool is_int = false;  // the literal was an integer that fits int64
    int64_t integer = 0;
    std::string str;
    std::vector<Value> items;                              // Array
    std::vector<std::pair<std::string, Value>> members;    // Object, in file order; a repeated key keeps the last value
    std::unordered_map<std::string, size_t> member_index;  // Object key to position in members

    bool is_null() const { return kind == Kind::Null; }
    bool is_object() const { return kind == Kind::Object; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_string() const { return kind == Kind::String; }
    bool is_number() const { return kind == Kind::Number; }

    // Object member lookup; nullptr when this is not an object or the key is absent.
    const Value* find(const std::string& key) const;
};

// Parses exactly one JSON value spanning [data, data + n), surrounding whitespace allowed.
bool parse(const char* data, size_t n, Value& out, std::string& err);

// Typed accessors for required fields. Each sets err (naming the key) and returns false on a missing key or a
// wrong type; get_u64 also refuses negative and non-integer numbers.
bool get_u64(const Value& obj, const std::string& key, uint64_t& out, std::string& err);
bool get_i64(const Value& obj, const std::string& key, int64_t& out, std::string& err);
bool get_string(const Value& obj, const std::string& key, std::string& out, std::string& err);

}  // namespace ecq::json
