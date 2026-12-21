// Byte-level BPE tokenizer for Hugging Face `tokenizer.json` (Qwen3.5 family): NFC normalizer, added-token
// matching on raw text, the model's Split regex pre-tokenizer (ICU via NSRegularExpression), GPT-2 byte map.
#pragma once

#import <Foundation/Foundation.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ecq {

class Tokenizer {
public:
    bool load(const std::string& tokenizer_json, std::string& err);
    std::vector<uint32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<uint32_t>& ids) const;
    std::string token_text(uint32_t id) const;
    int32_t id_of(const std::string& token) const;
    // "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" (thinking off)
    static std::string chat_prompt(const std::string& user);

private:
    void bpe(const std::string& piece_unicode, std::vector<uint32_t>& out) const;
    std::unordered_map<std::string, uint32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> merge_rank_;  // "a b" -> rank
    std::vector<std::pair<std::string, uint32_t>> added_;   // content, id (longest first)
    std::vector<bool> is_added_;
    std::string byte_enc_[256];
    std::unordered_map<uint32_t, uint8_t> byte_dec_;        // unicode code point -> byte
    NSRegularExpression* re_ = nil;
    mutable std::unordered_map<std::string, std::vector<uint32_t>> cache_;
};

}  // namespace ecq
