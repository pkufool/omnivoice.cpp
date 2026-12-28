#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct omnivoice_vocab {
    struct merge_rule {
        int rank;
        int32_t token;
    };

    std::unordered_map<std::string, int32_t> ids;
    std::unordered_map<uint64_t, merge_rule> merges;
    std::array<int32_t, 256> bytes;

    void init_bytes();
    void add_merge(const std::string & left, const std::string & right, int rank);
    std::vector<int32_t> tokenize(const std::string & text) const;

private:
    void encode_piece(const std::string & piece, std::vector<int32_t> & result) const;
};

std::string combine_text(const std::string & text, const std::string & ref_text);
double generation_frames(const std::string & text, const std::string & ref_text, int ref_frames,
                         float speed, float duration);
