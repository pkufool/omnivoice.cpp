#pragma once
#include <vector>

// Bound full-utterance HuBERT memory for reference clips.
constexpr int max_reference_seconds = 60;

std::vector<float> resample_mono(const float * input, int count, int from, int to);
std::vector<float> read_wav_mono(const char * path, int & rate);
