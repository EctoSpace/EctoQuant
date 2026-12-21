// Byte-level BPE tokenizer. See ecq_tokenizer.h.
#include "ecq_tokenizer.h"

#include <algorithm>
#include <climits>

namespace ecq {

static void append_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) {
        s.push_back((char)cp);
    } else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xF0 | (cp >> 18)));
        s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

// Split a UTF-8 string into code points (assumes valid UTF-8, as produced by the byte map).
static std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

static uint32_t first_cp(const std::string& s, size_t& i) {
    unsigned char c = (unsigned char)s[i];
    uint32_t cp;
    size_t n;
    if (c < 0x80) { cp = c; n = 1; }
    else if ((c >> 5) == 6) { cp = c & 0x1F; n = 2; }
    else if ((c >> 4) == 14) { cp = c & 0x0F; n = 3; }
    else { cp = c & 0x07; n = 4; }
    for (size_t k = 1; k < n; ++k) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
    i += n;
    return cp;
}

bool Tokenizer::load(const std::string& path, std::string& err) {
    NSData* d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!d) { err = "cannot read " + path; return false; }
    NSDictionary* j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
    if (!j) { err = "tokenizer.json parse failed"; return false; }
    NSDictionary* model = j[@"model"];
    if (![model[@"type"] isEqualToString:@"BPE"]) { err = "only BPE tokenizers are supported"; return false; }
    NSDictionary* vocab = model[@"vocab"];
    size_t maxid = 0;
    for (NSString* k in vocab) maxid = std::max<size_t>(maxid, [vocab[k] unsignedIntValue]);
    NSArray* added = j[@"added_tokens"];
    for (NSDictionary* a in added) maxid = std::max<size_t>(maxid, [a[@"id"] unsignedIntValue]);
    id_to_token_.assign(maxid + 1, "");
    is_added_.assign(maxid + 1, false);
    for (NSString* k in vocab) {
        uint32_t id = [vocab[k] unsignedIntValue];
        vocab_[k.UTF8String] = id;
        id_to_token_[id] = k.UTF8String;
    }
    uint32_t rank = 0;
    for (id m in model[@"merges"]) {
        std::string key;
        if ([m isKindOfClass:[NSString class]]) key = [(NSString*)m UTF8String];
        else key = std::string([((NSArray*)m)[0] UTF8String]) + " " + [((NSArray*)m)[1] UTF8String];
        merge_rank_.emplace(key, rank++);
    }
    for (NSDictionary* a in added) {
        uint32_t id = [a[@"id"] unsignedIntValue];
        std::string c = [a[@"content"] UTF8String];
        added_.push_back({c, id});
        id_to_token_[id] = c;
        is_added_[id] = true;
    }
    std::sort(added_.begin(), added_.end(), [](auto& x, auto& y) { return x.first.size() > y.first.size(); });

    // GPT-2 bytes_to_unicode
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<uint32_t> cs(bs.begin(), bs.end());
    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n++);
        }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
        std::string u;
        append_utf8(u, cs[i]);
        byte_enc_[bs[i]] = u;
        byte_dec_[cs[i]] = (uint8_t)bs[i];
    }

    NSString* pattern = nil;
    NSDictionary* pt = j[@"pre_tokenizer"];
    NSArray* seq = [pt[@"type"] isEqualToString:@"Sequence"] ? pt[@"pretokenizers"] : @[ pt ];
    for (NSDictionary* p in seq) {
        if ([p[@"type"] isEqualToString:@"Split"]) pattern = p[@"pattern"][@"Regex"];
    }
    if (!pattern) { err = "no Split regex pre-tokenizer found"; return false; }
    NSError* rerr = nil;
    re_ = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:&rerr];
    if (!re_) { err = "pre-tokenizer regex failed to compile"; return false; }
    return true;
}

void Tokenizer::bpe(const std::string& piece, std::vector<uint32_t>& out) const {
    auto hit = cache_.find(piece);
    if (hit != cache_.end()) {
        out.insert(out.end(), hit->second.begin(), hit->second.end());
        return;
    }
    std::vector<std::string> sym = utf8_chars(piece);
    while (sym.size() > 1) {
        uint32_t best = UINT32_MAX;
        size_t bi = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            auto it = merge_rank_.find(sym[i] + " " + sym[i + 1]);
            if (it != merge_rank_.end() && it->second < best) { best = it->second; bi = i; }
        }
        if (best == UINT32_MAX) break;
        std::vector<std::string> next;
        next.reserve(sym.size());
        const std::string a = sym[bi], b = sym[bi + 1];
        for (size_t i = 0; i < sym.size();) {
            if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) { next.push_back(a + b); i += 2; }
            else { next.push_back(sym[i]); i += 1; }
        }
        sym.swap(next);
    }
    std::vector<uint32_t> ids;
    for (auto& s : sym) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) ids.push_back(it->second);
        else {
            for (auto& c : utf8_chars(s)) {
                auto jt = vocab_.find(c);
                if (jt != vocab_.end()) ids.push_back(jt->second);
            }
        }
    }
    cache_[piece] = ids;
    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text_in) const {
    std::vector<uint32_t> out;
    std::vector<std::pair<std::string, int64_t>> segs;  // text, added id or -1
    size_t i = 0, start = 0;
    while (i < text_in.size()) {
        bool matched = false;
        for (auto& a : added_) {
            if (text_in.compare(i, a.first.size(), a.first) == 0) {
                if (i > start) segs.push_back({text_in.substr(start, i - start), -1});
                segs.push_back({a.first, a.second});
                i += a.first.size();
                start = i;
                matched = true;
                break;
            }
        }
        if (!matched) ++i;
    }
    if (start < text_in.size()) segs.push_back({text_in.substr(start), -1});
    for (auto& sg : segs) {
        if (sg.second >= 0) { out.push_back((uint32_t)sg.second); continue; }
        NSString* s = [[NSString stringWithUTF8String:sg.first.c_str()] precomposedStringWithCanonicalMapping];
        NSArray<NSTextCheckingResult*>* ms = [re_ matchesInString:s options:0 range:NSMakeRange(0, s.length)];
        for (NSTextCheckingResult* m in ms) {
            std::string piece = [[s substringWithRange:m.range] UTF8String];
            std::string u;
            for (unsigned char c : piece) u += byte_enc_[c];
            bpe(u, out);
        }
    }
    return out;
}

std::string Tokenizer::token_text(uint32_t id) const {
    if (id >= id_to_token_.size()) return "";
    if (is_added_[id]) return id_to_token_[id];
    const std::string& t = id_to_token_[id];
    std::string out;
    for (size_t i = 0; i < t.size();) {
        uint32_t cp = first_cp(t, i);
        auto it = byte_dec_.find(cp);
        if (it != byte_dec_.end()) out.push_back((char)it->second);
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids) const {
    std::string out;
    for (uint32_t id : ids) out += token_text(id);
    return out;
}

int32_t Tokenizer::id_of(const std::string& token) const {
    for (auto& a : added_) if (a.first == token) return (int32_t)a.second;
    auto it = vocab_.find(token);
    return it == vocab_.end() ? -1 : (int32_t)it->second;
}

std::string Tokenizer::chat_prompt(const std::string& user) {
    // The chat template renders message content through Jinja's |trim (Python str.strip()).
    NSString* s = [[NSString stringWithUTF8String:user.c_str()]
        stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    return "<|im_start|>user\n" + std::string(s.UTF8String) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

}  // namespace ecq
