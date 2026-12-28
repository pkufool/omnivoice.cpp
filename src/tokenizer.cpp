#include "tokenizer.h"
#include "higgs.h"

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/uchar.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <queue>
#include <stdexcept>

using icu::UnicodeString;

static std::string utf8(const UnicodeString & str) {
    std::string result;
    str.toUTF8String(result);
    return result;
}

static void check_icu(UErrorCode status) {
    if (U_FAILURE(status)) {
        throw std::runtime_error(u_errorName(status));
    }
}

static uint64_t pair_key(int32_t left, int32_t right) {
    return (uint64_t(left) << 32) | uint32_t(right);
}

void omnivoice_vocab::init_bytes() {
    // Qwen uses GPT-2's reversible byte alphabet, e.g. space -> U+0120.
    int next = 256;
    for (int i = 0; i < 256; ++i) {
        bool printable = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
        const auto it = ids.find(utf8(UnicodeString(UChar32(printable ? i : next++))));
        bytes[i] = it == ids.end() ? -1 : it->second;
    }
}

void omnivoice_vocab::add_merge(const std::string & left, const std::string & right, int rank) {
    uint64_t key = pair_key(ids.at(left), ids.at(right));
    merges.emplace(key, merge_rule{rank, ids.at(left + right)});
}

void omnivoice_vocab::encode_piece(const std::string & piece, std::vector<int32_t> & result) const {
    if (piece.empty()) return;
    // Keep stable indices while merging adjacent symbols. Only the two
    // neighbours of a merge can introduce new candidates.
    struct symbol { int32_t id; int prev, next; };
    std::vector<symbol> symbols;
    symbols.reserve(piece.size());
    using candidate = std::pair<int, int>; // rank, left index (leftmost wins ties)
    std::priority_queue<candidate, std::vector<candidate>, std::greater<candidate>> queue;
    auto offer = [&](int i) {
        if (i < 0 || symbols[i].next < 0) return;
        auto it = merges.find(pair_key(symbols[i].id, symbols[symbols[i].next].id));
        if (it != merges.end()) queue.emplace(it->second.rank, i);
    };

    for (unsigned char byte : piece) {
        if (bytes[byte] < 0) throw std::runtime_error("missing byte in tokenizer vocabulary");
        int i = (int)symbols.size();
        symbols.push_back({bytes[byte], i - 1, -1});
        if (i > 0) {
            symbols[i - 1].next = i;
            offer(i - 1);
        }
    }
    while (!queue.empty()) {
        auto [rank, i] = queue.top();
        queue.pop();
        auto & left = symbols[i];
        if (left.next < 0) continue;
        auto & right = symbols[left.next];
        auto it = merges.find(pair_key(left.id, right.id));
        if (it == merges.end() || it->second.rank != rank) continue;
        left.id = it->second.token;
        left.next = right.next;
        right.next = -1;
        if (left.next >= 0) symbols[left.next].prev = i;
        offer(left.prev);
        offer(i);
    }
    for (int i = 0; i >= 0; i = symbols[i].next) {
        result.push_back(symbols[i].id);
    }
}

std::vector<int32_t> omnivoice_vocab::tokenize(const std::string & text) const {
    UErrorCode status = U_ZERO_ERROR;
    const auto * nfc = icu::Normalizer2::getNFCInstance(status);
    check_icu(status);
    UnicodeString input = nfc->normalize(UnicodeString::fromUTF8(text), status);
    check_icu(status);

    // Isolate added tokens before Qwen's split. OmniVoice also tokenizes each
    // non-verbal tag on its own even when it is made up of several BPE tokens.
    const char * tags = R"(<\|\w+\|>|</?(?:tool_call|tool_response|think)>|\[(?:laughter|sigh|confirmation-en|question-(?:en|ah|oh|ei|yi)|surprise-(?:ah|oh|wa|yo)|dissatisfaction-hnn)\])";
    const char * split = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    icu::RegexMatcher special(UnicodeString::fromUTF8(tags), input, 0, status);
    icu::RegexMatcher words(UnicodeString::fromUTF8(split), 0, status);
    check_icu(status);

    std::vector<int32_t> result;
    auto encode = [&](const UnicodeString & segment) {
        words.reset(segment);
        while (words.find(status)) {
            encode_piece(utf8(words.group(status)), result);
        }
        check_icu(status);
    };
    int32_t start = 0;
    while (special.find(status)) {
        auto tag = special.group(status);
        auto it = ids.find(utf8(tag));
        if (it == ids.end() && tag[0] != '[') continue;
        encode(input.tempSubStringBetween(start, special.start(status)));
        if (it != ids.end()) result.push_back(it->second);
        else encode(tag);
        start = special.end(status);
    }
    check_icu(status);
    encode(input.tempSubString(start));
    return result;
}

std::string combine_text(const std::string & text, const std::string & ref_text) {
    UnicodeString input;
    if (!ref_text.empty()) input.append(UnicodeString::fromUTF8(ref_text).trim()).append(' ');
    input.append(UnicodeString::fromUTF8(text).trim());
    UnicodeString result;
    auto is_han = [](UChar32 cp) { return cp >= 0x4e00 && cp <= 0x9fff; };
    bool space = false;
    for (int i = 0; i < input.length();) {
        UChar32 cp = input.char32At(i);
        i += U16_LENGTH(cp);
        if (cp == '\n' || cp == '\r') continue;
        if (cp == ' ' || cp == '\t') {
            space = !result.isEmpty() && !is_han(result[result.length() - 1]);
            continue;
        }
        if (space && !is_han(cp)) result.append(' ');
        space = false;
        result.append(cp == 0xff08 ? '(' : cp == 0xff09 ? ')' : cp);
    }
    return utf8(result);
}

// Same weights as OmniVoice's RuleDurationEstimator, coalescing adjacent ranges.
static double weight(UChar32 cp) {
    const auto category = U_GET_GC_MASK(cp);
    if (cp == 0x0640 || (category & U_GC_M_MASK)) return 0;
    if (category & (U_GC_P_MASK | U_GC_S_MASK)) return 0.5;
    if (category & U_GC_Z_MASK) return 0.2;
    if (category & U_GC_N_MASK) return 3.5;

    static constexpr std::pair<UChar32, double> ranges[] = {
        {0x058f, 1}, {0x08ff, 1.5}, {0x0dff, 1.8}, {0x0eff, 1.5},
        {0x109f, 1.8}, {0x10ff, 1}, {0x11ff, 2.5}, {0x139f, 3},
        {0x177f, 1}, {0x17ff, 1.8}, {0x18ff, 1}, {0x1c7f, 1.8},
        {0x1cbf, 1}, {0x1cff, 1.8}, {0x1eff, 1}, {0x30ff, 2.2},
        {0x312f, 3}, {0x318f, 2.5}, {0xa4cf, 3}, {0xa7ff, 1},
        {0xa82f, 1.8}, {0xa87f, 1}, {0xa95f, 1.8}, {0xa97f, 2.5},
        {0xaaff, 1.8}, {0xab2f, 3}, {0xabbf, 1}, {0xabff, 1.8},
        {0xd7af, 2.5}, {0xfaff, 3}, {0xfdff, 1.5}, {0xfe6f, 1},
        {0xfeff, 1.5}, {0x20000, 1}, {0x10ffff, 3},
    };
    return std::lower_bound(std::begin(ranges), std::end(ranges), cp,
            [](const auto & range, UChar32 value) { return range.first < value; })->second;
}

static double total_weight(const std::string & text) {
    auto input = UnicodeString::fromUTF8(text);
    double total = 0;
    for (int i = 0; i < input.length();) {
        UChar32 cp = input.char32At(i);
        i += U16_LENGTH(cp);
        total += weight(cp);
    }
    return total;
}

double generation_frames(const std::string & text, const std::string & ref_text, int ref_frames,
                         float speed, float duration) {
    if (duration > 0) {
        // A decimal duration such as 4.2 s can land one float below its
        // exact 105-frame boundary. Preserve truncation for partial frames.
        float frames = std::nextafter(duration * higgs_codec::frames_per_second, INFINITY);
        return std::floor(std::max(1.0f, frames));
    }
    bool fallback = ref_frames <= 0 || ref_text.empty();
    double ref_weight = total_weight(fallback ? "Nice to meet you." : ref_text);
    if (ref_weight == 0) return 1;
    double frames = total_weight(text) / (ref_weight / (fallback ? 25 : ref_frames));
    if (frames < 50) frames = 50 * std::pow(frames / 50, 1.0 / 3);
    return std::floor(std::max(1.0, frames / speed));
}
