#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace webbiss {

struct SearchSample {
  uint32_t w[4] = {};  // 16 payload bytes as little-endian u32
};

struct SearchConfig {
  SearchSample sample;
  std::vector<uint32_t> prefixes;  // expected plaintext bytes 0..3, LE
  int threads = 128;
};

// Must be called once before any GPU work. Returns false with a message if no
// usable CUDA device is present.
bool InitGpu(int device, std::string* error);
void ShutdownGpu();
std::string GpuSummary();

// Search [start, end) and return every candidate that passes the prefix check.
// Both endpoints must be multiples of 32.
bool GpuSearch(const SearchConfig& cfg, uint64_t start, uint64_t end,
               std::vector<uint64_t>* survivors, std::string* error);

// Selftest helper that returns D(C0)[0..3] and the plaintext prefix P[0..3].
bool GpuDebugPlaintext(uint64_t ordinal, const SearchSample& sample,
                       uint8_t block[4], uint8_t prefix[4],
                       std::string* error);

// Host mirror of the WGSL format_control_word.
void FormatControlWord(uint64_t ordinal, uint8_t cw[8]);

}  // namespace webbiss
