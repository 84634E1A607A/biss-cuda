// webbiss_cuda -- native CUDA DVB-CSA1 control-word search.
//
// Subcommands: inspect, samples, selftest, search, verify, decrypt.

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "webbiss/csa_ref.h"
#include "webbiss/kernel.h"
#include "webbiss/ts.h"

namespace {

using webbiss::CsaKey;
using webbiss::Sample;
using webbiss::SearchSample;
using webbiss::TsInfo;

double NowSeconds() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

std::string Si(double v) {
  static const char* kSuffix[] = {"", "K", "M", "G", "T", "P"};
  int i = 0;
  while (v >= 1000.0 && i < 5) {
    v /= 1000.0;
    ++i;
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.2f%s", v, kSuffix[i]);
  return buf;
}

std::string FormatDuration(double seconds) {
  if (seconds < 0 || seconds > 1e9) return "--";
  const int64_t s = static_cast<int64_t>(seconds);
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d",
                static_cast<int>(s / 3600), static_cast<int>((s / 60) % 60),
                static_cast<int>(s % 60));
  return buf;
}

uint64_t Fnv1a(const uint8_t* p, size_t n) {
  uint64_t h = 0xCBF29CE484222325ull;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 0x100000001B3ull;
  }
  return h;
}

bool ParseU64(const std::string& s, uint64_t* out) {
  if (s.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
  if (errno || !end || *end) return false;
  *out = v;
  return true;
}

bool ParsePid(const std::string& s, int* out) {
  uint64_t v = 0;
  if (!ParseU64(s, &v) || v > 8191) return false;
  *out = static_cast<int>(v);
  return true;
}

// Accepts 50%, 0x1f2a or a decimal packet index.
bool ParseAt(const std::string& s, uint64_t total, uint64_t* out) {
  if (!s.empty() && s.back() == '%') {
    char* end = nullptr;
    const double pct = std::strtod(s.c_str(), &end);
    if (!end || *end != '%' || pct < 0 || pct > 100) return false;
    *out = static_cast<uint64_t>((static_cast<double>(total) * pct) / 100.0);
    return true;
  }
  return ParseU64(s, out);
}

std::string CwToHex(const uint8_t cw[8]) { return webbiss::HexBytes(cw, 8); }

std::string Key12(const uint8_t cw[8]) {
  const uint8_t k[6] = {cw[0], cw[1], cw[2], cw[4], cw[5], cw[6]};
  return webbiss::HexBytes(k, 6);
}

void PrintPrefix(const uint8_t p[4]) {
  std::printf("%02X%02X%02X%02X", p[0], p[1], p[2], p[3]);
}

struct Args {
  std::string cmd;
  std::string file;
  int pid = -1;
  std::string at = "50%";
  int count = 4;
  std::string prefix = "auto";
  uint64_t start = 0;
  uint64_t end = 1ull << 48;
  uint64_t chunk = 1ull << 32;
  std::string checkpoint;
  bool resume = false;
  std::string key;
  std::string out;
  int threads = 128;
  int device = 0;
  int selftest_iters = 2000;
  bool quick = false;
};

bool ParseArgs(int argc, char** argv, Args* a, std::string* error) {
  std::vector<std::string> pos;
  std::map<std::string, std::string> kv;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    if (s.rfind("--", 0) == 0) {
      std::string name = s.substr(2);
      std::string value;
      const size_t eq = name.find('=');
      if (eq != std::string::npos) {
        value = name.substr(eq + 1);
        name = name.substr(0, eq);
      } else if (name == "resume" || name == "quick") {
        value = "1";
      } else if (i + 1 < argc) {
        value = argv[++i];
      } else {
        *error = "missing value for --" + name;
        return false;
      }
      kv[name] = value;
    } else {
      pos.push_back(s);
    }
  }
  if (pos.empty()) {
    *error = "missing subcommand";
    return false;
  }
  a->cmd = pos[0];
  if (pos.size() > 1) a->file = pos[1];

  if (kv.count("pid") && !ParsePid(kv["pid"], &a->pid)) {
    *error = "bad --pid";
    return false;
  }
  if (kv.count("at")) a->at = kv["at"];
  if (kv.count("count")) a->count = std::atoi(kv["count"].c_str());
  if (kv.count("prefix")) a->prefix = kv["prefix"];
  if (kv.count("kernel")) {
    *error = "--kernel was removed. Search uses bitslice.";
    return false;
  }
  if (kv.count("start") && !ParseU64(kv["start"], &a->start)) {
    *error = "bad --start";
    return false;
  }
  if (kv.count("end") && !ParseU64(kv["end"], &a->end)) {
    *error = "bad --end";
    return false;
  }
  if (kv.count("chunk") && !ParseU64(kv["chunk"], &a->chunk)) {
    *error = "bad --chunk";
    return false;
  }
  if (kv.count("checkpoint")) a->checkpoint = kv["checkpoint"];
  if (kv.count("resume")) a->resume = true;
  if (kv.count("key")) a->key = kv["key"];
  if (kv.count("out")) a->out = kv["out"];
  if (kv.count("threads")) a->threads = std::atoi(kv["threads"].c_str());
  if (kv.count("device")) a->device = std::atoi(kv["device"].c_str());
  if (kv.count("iterations")) a->selftest_iters = std::atoi(kv["iterations"].c_str());
  if (kv.count("quick")) a->quick = true;
  return true;
}

void Usage() {
  std::printf(
      "webbiss_cuda -- native CUDA DVB-CSA1 control-word search\n\n"
      "  inspect  <file.ts> [--pid N] [--at 50%%]\n"
      "  samples  <file.ts> --pid N [--at 50%%] [--count 4]\n"
      "  selftest [--quick] [--iterations N] [--device N]\n"
      "  search   <file.ts> --pid N [--at 50%%] [--prefix auto|hex[,hex..]]\n"
      "           [--start 0] [--end 0x1000000000000]\n"
      "           [--chunk 0x100000000] [--checkpoint FILE] [--resume]\n"
      "           [--device N] [--threads N]\n"
      "  verify   <file.ts> --pid N --key <12hex|16hex> [--at 50%%]\n"
      "  decrypt  <file.ts> --pid N --key <12hex|16hex> --out clear.ts [--at 50%%]\n\n"
      "Prefixes are four plaintext bytes (8 hex chars). 'auto' learns the PES\n"
      "prefix from a clear stream of the same type in the same multiplex.\n");
}

// ---------------------------------------------------------------- prefixes

bool ParsePrefixList(const std::string& text, const uint8_t auto_prefix[4],
                     std::vector<uint32_t>* out, std::string* error) {
  out->clear();
  if (text == "auto" || text.empty()) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= uint32_t(auto_prefix[i]) << (8 * i);
    out->push_back(v);
    return true;
  }
  size_t pos = 0;
  while (pos <= text.size()) {
    const size_t comma = text.find(',', pos);
    std::string part = text.substr(pos, comma == std::string::npos ? std::string::npos
                                                                   : comma - pos);
    pos = (comma == std::string::npos) ? text.size() + 1 : comma + 1;
    if (part.empty()) continue;
    uint8_t bytes[4] = {auto_prefix[0], auto_prefix[1], auto_prefix[2],
                        auto_prefix[3]};
    if (part.size() == 6) {
      uint8_t p3[3];
      if (!webbiss::ParseHex(part, p3, 3)) {
        *error = "bad prefix '" + part + "'";
        return false;
      }
      bytes[0] = p3[0];
      bytes[1] = p3[1];
      bytes[2] = p3[2];
    } else if (part.size() == 8) {
      if (!webbiss::ParseHex(part, bytes, 4)) {
        *error = "bad prefix '" + part + "'";
        return false;
      }
    } else {
      *error = "prefix must be 6 or 8 hex chars";
      return false;
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= uint32_t(bytes[i]) << (8 * i);
    out->push_back(v);
    if (out->size() >= 4) break;
  }
  if (out->empty()) {
    *error = "empty prefix list";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------- verify

bool VerifyOrdinal(uint64_t ordinal, const std::vector<Sample>& samples,
                   const std::vector<uint32_t>& prefixes, uint8_t cw_out[8]) {
  webbiss::FormatControlWord(ordinal, cw_out);
  const CsaKey key = CsaKey::FromCw(cw_out);
  for (const auto& s : samples) {
    uint8_t buf[16];
    std::memcpy(buf, s.bytes, 16);
    webbiss::DecryptPayloadN(key, buf, 16);
    bool prefix_ok = false;
    for (uint32_t p : prefixes) {
      if (std::memcmp(buf, &p, 4) == 0) {
        prefix_ok = true;
        break;
      }
    }
    if (!prefix_ok) return false;
    if ((buf[6] & 0xC0) != 0x80) return false;
  }
  return true;
}

// ---------------------------------------------------------------- checkpoint

struct Checkpoint {
  uint64_t next = 0;
  double elapsed = 0;
  bool valid = false;
};

bool ReadCheckpoint(const std::string& path, uint64_t size, int pid,
                    uint64_t samples_hash, const std::string& prefix,
                    Checkpoint* out) {
  std::ifstream in(path);
  if (!in) return false;
  std::map<std::string, std::string> kv;
  std::string line;
  while (std::getline(in, line)) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    kv[line.substr(0, eq)] = line.substr(eq + 1);
  }
  if (kv["version"] != "1") return false;
  if (kv["size"] != std::to_string(size)) return false;
  if (kv["pid"] != std::to_string(pid)) return false;
  if (kv["prefix"] != prefix) return false;
  if (kv["samples_hash"] != std::to_string(samples_hash)) return false;
  uint64_t next = 0;
  if (!ParseU64(kv["next"], &next)) return false;
  out->next = next;
  out->elapsed = std::atof(kv["elapsed_s"].c_str());
  out->valid = true;
  return true;
}

bool WriteCheckpoint(const std::string& path, uint64_t size, int pid,
                     uint64_t samples_hash, const std::string& prefix,
                     uint64_t next, double elapsed) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::trunc);
    if (!out) return false;
    out << "version=1\n"
        << "size=" << size << "\n"
        << "pid=" << pid << "\n"
        << "prefix=" << prefix << "\n"
        << "samples_hash=" << samples_hash << "\n"
        << "next=" << next << "\n"
        << "elapsed_s=" << elapsed << "\n";
  }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

// ---------------------------------------------------------------- commands

int CmdInspect(const Args& a) {
  TsInfo info;
  if (!webbiss::InspectTs(a.file, a.pid, &info)) {
    std::fprintf(stderr, "inspect failed: %s\n", info.error.c_str());
    return 1;
  }
  std::printf("file:        %s\n", a.file.c_str());
  std::printf("size:        %" PRIu64 " bytes\n", info.file_size);
  std::printf("packets:     %" PRIu64 " (sync offset %d)\n", info.packet_count,
              info.sync_offset);
  if (a.pid >= 0) {
    std::printf("pid:         %d (0x%04X)\n", a.pid, a.pid);
    std::printf("stream_type: %d\n", info.stream_type);
    std::printf("pmt_pid:     %d  ecm_pid: %d\n", info.pmt_pid, info.ecm_pid);
    std::printf("scrambled:   %s\n", info.scrambled ? "yes" : "no");
    std::printf("prefix:      ");
    PrintPrefix(info.suggested_prefix);
    std::printf("  (%s)\n", info.suggested_prefix_source.c_str());
    std::printf("parity runs: %zu\n", info.runs.size());
    for (const auto& r : info.runs) {
      std::printf("  packets %" PRIu64 "..%" PRIu64 "  sc=%d  pusi=%" PRIu64 "\n",
                  r.start_packet, r.end_packet, r.sc, r.pusi);
    }
  }
  std::printf("CA systems:  ");
  for (size_t i = 0; i < info.ca_system_ids.size(); ++i) {
    std::printf("%s0x%04X", i ? ", " : "", info.ca_system_ids[i]);
  }
  std::printf("\nPIDs:\n");
  for (const auto& st : info.pids) {
    std::printf("  %5d (0x%04X)  packets=%-9" PRIu64 " clear=%-9" PRIu64
                " even=%-9" PRIu64 " odd=%-9" PRIu64 " pusi=%" PRIu64 "\n",
                st.pid, st.pid, st.packets, st.sc[0], st.sc[2], st.sc[3],
                st.pusi);
  }
  return 0;
}

int CmdSamples(const Args& a) {
  if (a.pid < 0) {
    std::fprintf(stderr, "samples requires --pid\n");
    return 1;
  }
  TsInfo info;
  if (!webbiss::InspectTs(a.file, a.pid, &info)) {
    std::fprintf(stderr, "inspect failed: %s\n", info.error.c_str());
    return 1;
  }
  uint64_t near = 0;
  if (!ParseAt(a.at, info.packet_count, &near)) {
    std::fprintf(stderr, "bad --at\n");
    return 1;
  }
  std::vector<Sample> samples;
  std::string err;
  if (!webbiss::ExtractSamples(a.file, a.pid, near, a.count, &samples, &info,
                              &err)) {
    std::fprintf(stderr, "samples failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("pid=%d stream_type=%d scrambled=%s prefix=", a.pid,
              info.stream_type, info.scrambled ? "yes" : "no");
  PrintPrefix(info.suggested_prefix);
  std::printf(" (%s)\n", info.suggested_prefix_source.c_str());
  for (const auto& s : samples) {
    std::printf("  packet=%-9" PRIu64 " off=%u sc=%d  %s\n", s.packet_index,
                s.payload_offset, s.sc, webbiss::HexBytes(s.bytes, 16).c_str());
  }
  return 0;
}

int CmdSelftest(const Args& a) {
  std::mt19937_64 rng(0x5eed1234);
  int failures = 0;

  // 1. BISS key <-> CW round trip.
  for (int i = 0; i < 200; ++i) {
    uint8_t k6[6], cw[8], back[6];
    for (auto& b : k6) b = static_cast<uint8_t>(rng());
    webbiss::Biss12ToCw(k6, cw);
    webbiss::CwToBiss12(cw, back);
    if (std::memcmp(k6, back, 6) != 0) {
      std::fprintf(stderr, "FAIL biss round trip\n");
      ++failures;
      break;
    }
    if (cw[3] != uint8_t(k6[0] + k6[1] + k6[2]) ||
        cw[7] != uint8_t(k6[3] + k6[4] + k6[5])) {
      std::fprintf(stderr, "FAIL cw checksum\n");
      ++failures;
      break;
    }
  }

  // 2. CSA encrypt/decrypt round trip.
  for (int i = 0; i < 200; ++i) {
    uint8_t cw[8], plain[184], buf[184];
    for (auto& b : cw) b = static_cast<uint8_t>(rng());
    for (auto& b : plain) b = static_cast<uint8_t>(rng());
    plain[0] = 0;
    plain[1] = 0;
    plain[2] = 1;
    plain[3] = 0xE0;
    std::memcpy(buf, plain, sizeof(buf));
    const CsaKey key = CsaKey::FromCw(cw);
    webbiss::EncryptPayloadN(key, buf, sizeof(buf));
    if (std::memcmp(buf, plain, sizeof(buf)) == 0) {
      std::fprintf(stderr, "FAIL encrypt did nothing\n");
      ++failures;
      break;
    }
    webbiss::DecryptPayloadN(key, buf, sizeof(buf));
    if (std::memcmp(buf, plain, sizeof(buf)) != 0) {
      std::fprintf(stderr, "FAIL csa round trip\n");
      ++failures;
      break;
    }
  }
  std::printf("cpu round trips: %s\n", failures ? "FAIL" : "ok");

  // 3. GPU debug cross-check.
  std::string err;
  if (!webbiss::InitGpu(a.device, &err)) {
    std::fprintf(stderr, "selftest: %s\n", err.c_str());
    return 1;
  }
  std::printf("device: %s\n", webbiss::GpuSummary().c_str());

  const int iters = a.quick ? 200 : a.selftest_iters;
  webbiss::GpuDebugBuffer debug_buffer;
  int gpu_bad = 0;
  for (int i = 0; i < iters; ++i) {
    const uint64_t ord = rng() & ((1ull << 48) - 1);
    SearchSample s;
    for (auto& w : s.w) w = static_cast<uint32_t>(rng());
    uint8_t blk[4], pref[4];
    if (!debug_buffer.ReadPlaintext(ord, s, blk, pref, &err)) {
      std::fprintf(stderr, "selftest gpu: %s\n", err.c_str());
      return 1;
    }
    uint8_t cw[8];
    webbiss::FormatControlWord(ord, cw);
    const CsaKey key = CsaKey::FromCw(cw);
    uint8_t cpu_blk[8];
    std::memcpy(cpu_blk, s.w, sizeof(cpu_blk));
    webbiss::BlockDecrypt(key.sched, cpu_blk);
    uint8_t buf[16];
    std::memcpy(buf, s.w, sizeof(buf));
    webbiss::DecryptPayloadN(key, buf, sizeof(buf));
    if (std::memcmp(blk, cpu_blk, sizeof(blk)) != 0 ||
        std::memcmp(pref, buf, sizeof(pref)) != 0) {
      ++gpu_bad;
      if (gpu_bad <= 3) {
        std::fprintf(
            stderr,
            "MISMATCH ord=%012" PRIX64 " s=%08X,%08X,%08X,%08X "
            "gpu_block=%s cpu_block=%s gpu_prefix=%s cpu_prefix=%s\n",
            ord, s.w[0], s.w[1], s.w[2], s.w[3],
            webbiss::HexBytes(blk, sizeof(blk)).c_str(),
            webbiss::HexBytes(cpu_blk, sizeof(blk)).c_str(),
            webbiss::HexBytes(pref, sizeof(pref)).c_str(),
            webbiss::HexBytes(buf, sizeof(pref)).c_str());
      }
    }
  }
  std::printf("gpu debug cross-check: %d/%d ok\n", iters - gpu_bad, iters);
  failures += gpu_bad;

  // 4. Synthetic known-answer test through the search kernel.
  {
    const uint64_t ord = 0x1234567890ABull;
    uint8_t cw[8], plain[184];
    webbiss::FormatControlWord(ord, cw);
    for (auto& b : plain) b = static_cast<uint8_t>(rng());
    plain[0] = 0;
    plain[1] = 0;
    plain[2] = 1;
    plain[3] = 0xE0;
    plain[6] = 0x80;
    plain[7] = 0xC0;
    const CsaKey key = CsaKey::FromCw(cw);
    webbiss::EncryptPayloadN(key, plain, sizeof(plain));
    const uint64_t base = ord & ~31ull;
    webbiss::SearchConfig cfg;
    std::memcpy(cfg.sample.w, plain, sizeof(cfg.sample.w));
    cfg.prefixes = {0xE0010000u};

    std::vector<uint64_t> surv;
    if (!webbiss::GpuSearch(cfg, base, base + 32, &surv, &err)) {
      std::fprintf(stderr, "selftest search: %s\n", err.c_str());
      return 1;
    }
    const bool found = std::find(surv.begin(), surv.end(), ord) != surv.end();
    std::printf("synthetic KAT: %s (%zu survivors)\n",
                found ? "ok" : "FAIL", surv.size());
    if (!found) ++failures;

    cfg.prefixes = {0xE0010001u};
    if (!webbiss::GpuSearch(cfg, base, base + 32, &surv, &err)) {
      std::fprintf(stderr, "selftest wrong-prefix search: %s\n", err.c_str());
      return 1;
    }
    const bool wrong_found = std::find(surv.begin(), surv.end(), ord) != surv.end();
    std::printf("wrong-prefix rejection: %s\n", wrong_found ? "FAIL" : "ok");
    if (wrong_found) ++failures;

    std::vector<Sample> samples(1);
    std::memcpy(samples[0].bytes, cfg.sample.w, sizeof(cfg.sample.w));
    uint8_t out_cw[8];
    if (!VerifyOrdinal(ord, samples, {0xE0010000u}, out_cw)) {
      std::fprintf(stderr, "FAIL synthetic verify\n");
      ++failures;
    }
  }

  webbiss::ShutdownGpu();
  std::printf("selftest: %s\n", failures ? "FAILED" : "PASSED");
  return failures ? 1 : 0;
}

int CmdSearch(const Args& a) {
  if (a.pid < 0) {
    std::fprintf(stderr, "search requires --pid\n");
    return 1;
  }
  TsInfo info;
  if (!webbiss::InspectTs(a.file, a.pid, &info)) {
    std::fprintf(stderr, "inspect failed: %s\n", info.error.c_str());
    return 1;
  }
  uint64_t near = 0;
  if (!ParseAt(a.at, info.packet_count, &near)) {
    std::fprintf(stderr, "bad --at\n");
    return 1;
  }
  std::vector<Sample> samples;
  std::string err;
  if (!webbiss::ExtractSamples(a.file, a.pid, near, a.count, &samples, &info,
                              &err)) {
    std::fprintf(stderr, "samples failed: %s\n", err.c_str());
    return 1;
  }
  std::vector<uint32_t> prefixes;
  if (!ParsePrefixList(a.prefix, info.suggested_prefix, &prefixes, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }

  std::printf("file:      %s\n", a.file.c_str());
  std::printf("pid:       %d (0x%04X)  stream_type=%d  ecm=%d\n", a.pid, a.pid,
              info.stream_type, info.ecm_pid);
  std::printf("samples:   %zu from packet %" PRIu64 "\n", samples.size(),
              samples[0].packet_index);
  std::printf("prefixes:  ");
  for (size_t i = 0; i < prefixes.size(); ++i) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&prefixes[i]);
    if (i) std::printf(", ");
    std::printf("%02X%02X%02X%02X", b[0], b[1], b[2], b[3]);
  }
  std::printf(" (%s)\n", a.prefix == "auto" ? info.suggested_prefix_source.c_str()
                                             : "explicit");

  webbiss::SearchConfig cfg;
  std::memcpy(cfg.sample.w, samples.front().bytes, sizeof(cfg.sample.w));
  cfg.prefixes = prefixes;
  cfg.threads = a.threads;

  if (!webbiss::InitGpu(a.device, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  std::printf("device:    %s\n", webbiss::GpuSummary().c_str());

  uint64_t start = a.start & ~31ull;
  uint64_t end = (a.end + 31) & ~31ull;
  if (end > (1ull << 48)) end = 1ull << 48;
  uint64_t chunk = a.chunk & ~31ull;
  if (!chunk) chunk = 32;

  uint8_t hash_bytes[64 * 16];
  size_t hn = 0;
  for (const auto& s : samples) {
    std::memcpy(hash_bytes + hn, s.bytes, 16);
    hn += 16;
  }
  const uint64_t samples_hash = Fnv1a(hash_bytes, hn);
  char prefix_text[32];
  std::snprintf(prefix_text, sizeof(prefix_text), "%08X", prefixes[0]);

  uint64_t cur = start;
  double elapsed = 0;
  if (a.resume && !a.checkpoint.empty()) {
    Checkpoint cp;
    if (ReadCheckpoint(a.checkpoint, info.file_size, a.pid, samples_hash,
                       prefix_text, &cp) &&
        cp.next >= start && cp.next <= end) {
      cur = cp.next;
      elapsed = cp.elapsed;
      std::printf("resume:    from ordinal 0x%" PRIX64 "\n", cur);
    } else {
      std::printf("resume:    checkpoint unusable, starting at 0x%" PRIX64 "\n",
                  start);
    }
  }

  const uint64_t run_start = cur;
  const double t_start = NowSeconds();
  uint64_t total_keys = end - start;
  uint64_t done = cur - start;
  int found_count = 0;
  uint8_t found_cw[8] = {};
  uint64_t found_ord = 0;
  uint64_t survivors_total = 0;

  while (cur < end) {
    const uint64_t cend = std::min(cur + chunk, end);
    const double t0 = NowSeconds();
    std::vector<uint64_t> surv;
    if (!webbiss::GpuSearch(cfg, cur, cend, &surv, &err)) {
      std::fprintf(stderr, "search failed at 0x%" PRIX64 ": %s\n", cur,
                   err.c_str());
      return 1;
    }
    const double dt = NowSeconds() - t0;
    elapsed += dt;
    done += cend - cur;
    survivors_total += surv.size();

    for (uint64_t ord : surv) {
      uint8_t cw[8];
      if (VerifyOrdinal(ord, samples, prefixes, cw)) {
        ++found_count;
        if (found_count == 1) {
          found_ord = ord;
          std::memcpy(found_cw, cw, 8);
        }
        std::printf("\n*** MATCH *** ordinal=0x%012" PRIX64 " cw=%s key12=%s\n",
                    ord, CwToHex(cw).c_str(), Key12(cw).c_str());
      }
    }

    const double rate = (cend - cur) / (dt > 1e-9 ? dt : 1e-9);
    const uint64_t remain = end - cend;
    const double eta = rate > 1 ? remain / rate : -1;
    const double pct = 100.0 * static_cast<double>(done) / static_cast<double>(total_keys ? total_keys : 1);
    std::printf("\r[%6.2f%%] 0x%012" PRIX64 "/0x%012" PRIX64
                "  %s keys/s  elapsed %s  ETA %s  surv=%" PRIu64 "   ",
                pct, cend, end, Si(rate).c_str(),
                FormatDuration(elapsed).c_str(), FormatDuration(eta).c_str(),
                survivors_total);
    std::fflush(stdout);

    if (!a.checkpoint.empty()) {
      if (!WriteCheckpoint(a.checkpoint, info.file_size, a.pid, samples_hash,
                           prefix_text, cend, elapsed)) {
        std::fprintf(stderr, "\nwarning: cannot write checkpoint %s\n",
                     a.checkpoint.c_str());
      }
    }
    cur = cend;
    if (found_count) break;
  }
  std::printf("\n");
  const double wall = NowSeconds() - t_start;
  const uint64_t run_keys = cur - run_start;
  std::printf("search %s: covered 0x%" PRIX64 "..0x%" PRIX64
              " (%" PRIu64 " keys) in %.1f s (%.2f G keys/s), survivors=%" PRIu64
              "\n",
              found_count ? "hit" : (cur >= end ? "exhausted" : "stopped"), run_start,
              cur, run_keys, wall,
              wall > 0 ? static_cast<double>(run_keys) / wall / 1e9 : 0.0,
              survivors_total);

  if (found_count) {
    std::printf("CW:   %s\n", CwToHex(found_cw).c_str());
    std::printf("BISS: %s\n", Key12(found_cw).c_str());
    std::printf("ordinal: 0x%012" PRIX64 "\n", found_ord);
  }
  webbiss::ShutdownGpu();
  return found_count ? 0 : 2;
}

int CmdVerify(const Args& a) {
  if (a.pid < 0 || a.key.empty()) {
    std::fprintf(stderr, "verify requires --pid and --key\n");
    return 1;
  }
  CsaKey key;
  std::string err;
  if (!webbiss::ParseKey(a.key, &key, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  TsInfo info;
  if (!webbiss::InspectTs(a.file, a.pid, &info)) {
    std::fprintf(stderr, "inspect failed: %s\n", info.error.c_str());
    return 1;
  }
  uint64_t near = 0;
  if (!ParseAt(a.at, info.packet_count, &near)) {
    std::fprintf(stderr, "bad --at\n");
    return 1;
  }
  uint64_t start = near, end = info.packet_count;
  for (const auto& r : info.runs) {
    if (near >= r.start_packet && near < r.end_packet) {
      start = r.start_packet;
      end = r.end_packet;
      break;
    }
  }
  uint64_t scrambled = 0, pusi = 0;
  const uint64_t ok = webbiss::CountPesOk(a.file, a.pid, key, start, end,
                                          &scrambled, &pusi, &err);
  std::printf("key:       %s (cw %s)\n", CwToHex(key.cw).c_str(),
              a.key.c_str());
  std::printf("range:     packets %" PRIu64 "..%" PRIu64 "\n", start, end);
  std::printf("scrambled: %" PRIu64 "  PUSI: %" PRIu64 "  PES-valid: %" PRIu64
              "\n",
              scrambled, pusi, ok);
  if (pusi) {
    std::printf("valid rate: %.2f%%\n", 100.0 * double(ok) / double(pusi));
  }
  return (pusi && ok * 100 >= pusi * 95) ? 0 : 1;
}

int CmdDecrypt(const Args& a) {
  if (a.pid < 0 || a.key.empty() || a.out.empty()) {
    std::fprintf(stderr, "decrypt requires --pid, --key and --out\n");
    return 1;
  }
  CsaKey key;
  std::string err;
  if (!webbiss::ParseKey(a.key, &key, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  TsInfo info;
  if (!webbiss::InspectTs(a.file, a.pid, &info)) {
    std::fprintf(stderr, "inspect failed: %s\n", info.error.c_str());
    return 1;
  }
  uint64_t near = 0;
  if (!ParseAt(a.at, info.packet_count, &near)) {
    std::fprintf(stderr, "bad --at\n");
    return 1;
  }
  uint64_t start = near, end = info.packet_count;
  for (const auto& r : info.runs) {
    if (near >= r.start_packet && near < r.end_packet) {
      start = r.start_packet;
      end = r.end_packet;
      break;
    }
  }
  uint64_t decrypted = 0, pes_ok = 0;
  const std::vector<int> pids = {a.pid};
  if (!webbiss::DecryptRange(a.file, a.out, pids, key, start, end, &decrypted,
                            &pes_ok, &err)) {
    std::fprintf(stderr, "decrypt failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("wrote %s\n", a.out.c_str());
  std::printf("packets %" PRIu64 "..%" PRIu64 "  decrypted=%" PRIu64
              "  PES-valid=%" PRIu64 "\n",
              start, end, decrypted, pes_ok);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  std::string err;
  if (!ParseArgs(argc, argv, &a, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    Usage();
    return 1;
  }
  if (a.cmd == "inspect") return CmdInspect(a);
  if (a.cmd == "samples") return CmdSamples(a);
  if (a.cmd == "selftest") return CmdSelftest(a);
  if (a.cmd == "search") return CmdSearch(a);
  if (a.cmd == "verify") return CmdVerify(a);
  if (a.cmd == "decrypt") return CmdDecrypt(a);
  if (a.cmd == "help" || a.cmd == "--help" || a.cmd == "-h") {
    Usage();
    return 0;
  }
  std::fprintf(stderr, "unknown subcommand: %s\n", a.cmd.c_str());
  Usage();
  return 1;
}
