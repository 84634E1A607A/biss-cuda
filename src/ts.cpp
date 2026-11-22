#include "webbiss/ts.h"

#include <algorithm>
#include <cstring>
#include <map>

namespace webbiss {
namespace {

constexpr size_t kReadChunk = 1u << 20;

class PacketReader {
 public:
  ~PacketReader() {
    if (f_) std::fclose(f_);
  }

  bool Open(const std::string& path, std::string* error, int* sync_offset,
            uint64_t* file_size) {
    f_ = std::fopen(path.c_str(), "rb");
    if (!f_) {
      *error = "cannot open " + path;
      return false;
    }
    if (std::fseek(f_, 0, SEEK_END) != 0) {
      *error = "seek failed";
      return false;
    }
    const long size = std::ftell(f_);
    if (size < 0) {
      *error = "tell failed";
      return false;
    }
    *file_size = static_cast<uint64_t>(size);
    if (std::fseek(f_, 0, SEEK_SET) != 0) {
      *error = "seek failed";
      return false;
    }

    std::vector<uint8_t> head(std::min<uint64_t>(*file_size, kReadChunk));
    if (!head.empty() && std::fread(head.data(), 1, head.size(), f_) != head.size()) {
      *error = "short read";
      return false;
    }
    int off = -1;
    for (size_t i = 0; i + 376 < head.size(); ++i) {
      if (head[i] == 0x47 && head[i + 188] == 0x47 && head[i + 376] == 0x47) {
        off = static_cast<int>(i);
        break;
      }
    }
    if (off < 0) {
      *error = "MPEG-TS sync not found";
      return false;
    }
    *sync_offset = off;
    sync_ = off;
    total_ = (*file_size - off) / kTsPacket;
    if (std::fseek(f_, off, SEEK_SET) != 0) {
      *error = "seek failed";
      return false;
    }
    buf_.resize(kReadChunk);
    pos_ = 0;
    len_ = 0;
    return true;
  }

  bool Next(uint8_t* pkt) {
    if (index_ >= total_) return false;
    if (len_ - pos_ < kTsPacket) {
      std::memmove(buf_.data(), buf_.data() + pos_, len_ - pos_);
      len_ -= pos_;
      pos_ = 0;
      const size_t got = std::fread(buf_.data() + len_, 1, buf_.size() - len_, f_);
      len_ += got;
      if (len_ < kTsPacket) {
        total_ = index_;
        return false;
      }
    }
    std::memcpy(pkt, buf_.data() + pos_, kTsPacket);
    pos_ += kTsPacket;
    ++index_;
    return true;
  }

  uint64_t total() const { return total_; }
  uint64_t index() const { return index_; }
  int sync() const { return sync_; }
  void Reset() {
    std::fseek(f_, sync_, SEEK_SET);
    pos_ = 0;
    len_ = 0;
    index_ = 0;
  }

 private:
  FILE* f_ = nullptr;
  std::vector<uint8_t> buf_;
  size_t pos_ = 0;
  size_t len_ = 0;
  uint64_t index_ = 0;
  uint64_t total_ = 0;
  int sync_ = 0;
};

struct SectionAssembler {
  std::vector<uint8_t> buf;
  bool started = false;

  void Reset() {
    buf.clear();
    started = false;
  }

  bool Feed(const uint8_t* payload, size_t len, bool pusi,
            std::vector<uint8_t>* out) {
    if (pusi) {
      if (len < 1) return false;
      const size_t ptr = payload[0];
      if (ptr + 1 > len) {
        Reset();
        return false;
      }
      buf.assign(payload + 1 + ptr, payload + len);
      started = true;
    } else {
      if (!started) return false;
      buf.insert(buf.end(), payload, payload + len);
    }
    if (buf.size() < 3) return false;
    const size_t sl = ((buf[1] & 0x0F) << 8) | buf[2];
    const size_t total = 3 + sl;
    if (total > 4096) {
      Reset();
      return false;
    }
    if (buf.size() < total) return false;
    out->assign(buf.begin(), buf.begin() + total);
    buf.erase(buf.begin(), buf.begin() + total);
    if (buf.empty()) started = false;
    return true;
  }
};

int PacketPid(const uint8_t* p) { return ((p[1] & 0x1F) << 8) | p[2]; }
int PacketSc(const uint8_t* p) { return (p[3] >> 6) & 3; }
int PacketAfc(const uint8_t* p) { return (p[3] >> 4) & 3; }
bool PacketPusi(const uint8_t* p) { return (p[1] & 0x40) != 0; }
uint32_t LoadBe32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}

struct CaDescriptor {
  uint16_t system_id = 0;
  int pid = -1;
};

std::vector<CaDescriptor> ParseCaDescriptors(const uint8_t* d, size_t len) {
  std::vector<CaDescriptor> out;
  size_t i = 0;
  while (i + 2 <= len) {
    const uint8_t tag = d[i];
    const size_t alen = d[i + 1];
    if (i + 2 + alen > len) break;
    if (tag == 0x09 && alen >= 4) {
      CaDescriptor ca;
      ca.system_id = static_cast<uint16_t>((d[i + 2] << 8) | d[i + 3]);
      ca.pid = ((d[i + 4] & 0x1F) << 8) | d[i + 5];
      out.push_back(ca);
    }
    i += 2 + alen;
  }
  return out;
}

struct PmtStream {
  int pid = 0;
  int stream_type = 0;
  int ecm_pid = -1;
};

struct PmtInfo {
  int program = 0;
  int pmt_pid = -1;
  int pcr_pid = -1;
  std::vector<PmtStream> streams;
  std::vector<uint16_t> program_ca;
};

bool ParsePat(const std::vector<uint8_t>& sec, std::vector<int>* pmt_pids) {
  if (sec.size() < 12 || sec[0] != 0x00) return false;
  const size_t len = sec.size() - 4;
  for (size_t i = 8; i + 4 <= len; i += 4) {
    const int program = (sec[i] << 8) | sec[i + 1];
    if (program == 0) continue;
    const int pid = ((sec[i + 2] & 0x1F) << 8) | sec[i + 3];
    pmt_pids->push_back(pid);
  }
  return true;
}

bool ParseCat(const std::vector<uint8_t>& sec, std::vector<uint16_t>* ids) {
  if (sec.size() < 12 || sec[0] != 0x01) return false;
  const auto cas = ParseCaDescriptors(sec.data() + 8, sec.size() - 4 - 8);
  for (const auto& ca : cas) ids->push_back(ca.system_id);
  return true;
}

bool ParsePmt(const std::vector<uint8_t>& sec, PmtInfo* out) {
  if (sec.size() < 16 || sec[0] != 0x02) return false;
  const size_t len = sec.size() - 4;
  out->program = (sec[3] << 8) | sec[4];
  out->pcr_pid = ((sec[8] & 0x1F) << 8) | sec[9];
  const size_t pil = ((sec[10] & 0x0F) << 8) | sec[11];
  if (12 + pil > len) return false;
  for (const auto& ca : ParseCaDescriptors(sec.data() + 12, pil)) {
    out->program_ca.push_back(ca.system_id);
  }
  size_t i = 12 + pil;
  while (i + 5 <= len) {
    PmtStream s;
    s.stream_type = sec[i];
    s.pid = ((sec[i + 1] & 0x1F) << 8) | sec[i + 2];
    const size_t eil = ((sec[i + 3] & 0x0F) << 8) | sec[i + 4];
    if (i + 5 + eil > len) break;
    for (const auto& ca : ParseCaDescriptors(sec.data() + i + 5, eil)) {
      if (s.ecm_pid < 0) s.ecm_pid = ca.pid;
    }
    out->streams.push_back(s);
    i += 5 + eil;
  }
  return true;
}

bool IsVideoType(int t) {
  return t == 0x01 || t == 0x02 || t == 0x10 || t == 0x1B || t == 0x24 ||
         t == 0x42 || t == 0xD1 || t == 0xEA;
}
bool IsAudioType(int t) {
  return t == 0x03 || t == 0x04 || t == 0x0F || t == 0x11 || t == 0x81 ||
         t == 0x87;
}

void GuessPrefix(int stream_type, uint8_t out[4]) {
  out[0] = 0x00;
  out[1] = 0x00;
  out[2] = 0x01;
  if (IsVideoType(stream_type)) {
    out[3] = 0xE0;
  } else if (IsAudioType(stream_type)) {
    out[3] = 0xBD;
  } else {
    out[3] = 0x00;
  }
}

}  // namespace

int TsPayloadOffset(const uint8_t* pkt) {
  if (pkt[0] != 0x47) return -1;
  const int afc = PacketAfc(pkt);
  if (afc == 1) return 4;
  if (afc != 3) return -1;
  const int off = 5 + pkt[4];
  return off <= 188 ? off : -1;
}

bool InspectTs(const std::string& path, int pid, TsInfo* info) {
  *info = TsInfo{};
  info->requested_pid = pid;

  PacketReader reader;
  std::string err;
  if (!reader.Open(path, &err, &info->sync_offset, &info->file_size)) {
    info->error = err;
    return false;
  }
  info->packet_count = reader.total();

  // ---- Pass 1 (limited): PSI to learn PAT/PMT/CAT. ----
  std::vector<int> pmt_pids;
  std::vector<PmtInfo> pmts;
  std::map<int, SectionAssembler> asm_;
  std::vector<uint16_t> cat_ids;
  const uint64_t psi_limit = std::min<uint64_t>(reader.total(), 600000);
  bool have_pat = false;

  uint8_t pkt[kTsPacket];
  for (uint64_t i = 0; i < psi_limit; ++i) {
    if (!reader.Next(pkt)) break;
    const int p = PacketPid(pkt);
    if (p != 0 && p != 1 && !(have_pat && std::find(pmt_pids.begin(), pmt_pids.end(), p) != pmt_pids.end())) {
      continue;
    }
    const int off = TsPayloadOffset(pkt);
    if (off < 0) continue;
    const bool pusi = PacketPusi(pkt);
    std::vector<uint8_t> sec;
    if (!asm_[p].Feed(pkt + off, 188 - off, pusi, &sec)) continue;
    if (p == 0) {
      std::vector<int> found;
      if (ParsePat(sec, &found)) {
        have_pat = true;
        for (int v : found) {
          if (std::find(pmt_pids.begin(), pmt_pids.end(), v) == pmt_pids.end()) {
            pmt_pids.push_back(v);
          }
        }
      }
    } else if (p == 1) {
      ParseCat(sec, &cat_ids);
    } else {
      PmtInfo pmt;
      if (ParsePmt(sec, &pmt)) {
        pmt.pmt_pid = p;
        pmts.push_back(pmt);
      }
    }
  }
  info->ca_system_ids = cat_ids;

  // Locate the requested PID inside the PMTs.
  if (pid >= 0) {
    for (const auto& pmt : pmts) {
      for (const auto& s : pmt.streams) {
        if (s.pid != pid) continue;
        info->stream_type = s.stream_type;
        info->pmt_pid = pmt.pmt_pid;
        info->ecm_pid = s.ecm_pid;
        for (uint16_t id : pmt.program_ca) info->ca_system_ids.push_back(id);
        break;
      }
      if (info->stream_type >= 0) break;
    }
  }

  // ---- Pass 2 (full): per-PID stats, parity runs, clear-stream prefixes. ----
  std::vector<PidStat> stats(8192);
  for (int i = 0; i < 8192; ++i) stats[i].pid = i;
  std::map<int, std::map<uint32_t, int>> prefixes;
  int cur_sc = -1;
  uint64_t run_start = 0, run_pusi = 0;
  int prev_cc = -1;
  bool have_cc = false;

  reader.Reset();
  const uint64_t total = reader.total();
  for (uint64_t i = 0; i < total; ++i) {
    if (!reader.Next(pkt)) break;
    const int p = PacketPid(pkt);
    const int sc = PacketSc(pkt);
    PidStat& st = stats[p];
    ++st.packets;
    ++st.sc[sc];
    const bool pusi = PacketPusi(pkt);
    if (pusi) ++st.pusi;

    if (pid >= 0 && p == pid) {
      const int afc = PacketAfc(pkt);
      const int cc = pkt[3] & 0x0F;
      const bool disc = (afc == 2 || afc == 3) && pkt[4] > 0 && (pkt[5] & 0x80);
      bool boundary = disc || (sc != cur_sc);
      if (afc == 0) {
        boundary = true;
        have_cc = false;
      }
      if (!boundary && have_cc) {
        if (cc == prev_cc || cc != ((prev_cc + 1) & 0x0F)) boundary = true;
      }
      if (boundary) {
        if (cur_sc >= 0) {
          info->runs.push_back({run_start, i, cur_sc, run_pusi});
        }
        run_start = i;
        run_pusi = 0;
        cur_sc = sc;
        have_cc = false;
      }
      if (pusi) ++run_pusi;
      if (afc == 1 || afc == 3) {
        prev_cc = cc;
        have_cc = true;
      }
    }

    if (sc == 0 && pusi) {
      const int off = TsPayloadOffset(pkt);
      if (off >= 0 && off + 4 <= 188 && pkt[off] == 0 && pkt[off + 1] == 0 &&
          pkt[off + 2] == 1) {
        const uint32_t pref = LoadBe32(pkt + off);
        auto& m = prefixes[p];
        if (m.size() < 32 || m.count(pref)) ++m[pref];
      }
    }
  }
  if (pid >= 0 && cur_sc >= 0) {
    info->runs.push_back({run_start, total, cur_sc, run_pusi});
  }

  info->pids.clear();
  for (const auto& st : stats) {
    if (st.packets) info->pids.push_back(st);
  }
  info->scrambled = pid >= 0 && stats[pid].sc[2] + stats[pid].sc[3] > 0;

  // Choose a clear reference stream with the same stream type.
  int ref_pid = -1;
  int best = -1;
  for (const auto& pmt : pmts) {
    for (const auto& s : pmt.streams) {
      if (s.pid == pid) continue;
      if (info->stream_type >= 0 && s.stream_type != info->stream_type) continue;
      if (stats[s.pid].sc[0] == 0) continue;
      if (!prefixes.count(s.pid)) continue;
      for (const auto& kv : prefixes[s.pid]) {
        if (kv.second > best) {
          best = kv.second;
          ref_pid = s.pid;
        }
      }
    }
  }
  if (pid >= 0 && prefixes.count(pid) && !prefixes[pid].empty()) {
    int local_best = -1;
    for (const auto& kv : prefixes[pid]) {
      if (kv.second > local_best) {
        local_best = kv.second;
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&kv.first);
        info->suggested_prefix[0] = b[3];
        info->suggested_prefix[1] = b[2];
        info->suggested_prefix[2] = b[1];
        info->suggested_prefix[3] = b[0];
        info->suggested_prefix_source = "target PID clear packets";
      }
    }
  } else if (ref_pid >= 0) {
    int local_best = -1;
    uint32_t best_pref = 0;
    for (const auto& kv : prefixes[ref_pid]) {
      if (kv.second > local_best) {
        local_best = kv.second;
        best_pref = kv.first;
      }
    }
    info->suggested_prefix[0] = static_cast<uint8_t>(best_pref >> 24);
    info->suggested_prefix[1] = static_cast<uint8_t>(best_pref >> 16);
    info->suggested_prefix[2] = static_cast<uint8_t>(best_pref >> 8);
    info->suggested_prefix[3] = static_cast<uint8_t>(best_pref);
    info->suggested_prefix_source = "clear PID " + std::to_string(ref_pid);
  } else {
    GuessPrefix(info->stream_type, info->suggested_prefix);
    info->suggested_prefix_source = "stream_type heuristic";
  }

  info->ok = true;
  return true;
}

bool ExtractSamples(const std::string& path, int pid, uint64_t near_packet,
                    int count, std::vector<Sample>* samples, TsInfo* info,
                    std::string* error) {
  if (!InspectTs(path, pid, info)) {
    *error = info->error;
    return false;
  }
  if (count < 1) count = 1;
  if (count > 16) count = 16;

  if (info->runs.empty()) {
    *error = "no packets for PID " + std::to_string(pid);
    return false;
  }
  const ParityRun* run = nullptr;
  for (const auto& r : info->runs) {
    if (near_packet >= r.start_packet && near_packet < r.end_packet) {
      run = &r;
      break;
    }
  }
  if (!run) {
    run = &info->runs.back();
    near_packet = run->start_packet;
  }
  if (run->sc != 2 && run->sc != 3) {
    *error = "selected run is not scrambled";
    return false;
  }

  PacketReader reader;
  std::string err;
  int sync = 0;
  uint64_t size = 0;
  if (!reader.Open(path, &err, &sync, &size)) {
    *error = err;
    return false;
  }

  // Seek to run.start by skipping packets.
  uint8_t pkt[kTsPacket];
  for (uint64_t i = 0; i < run->start_packet; ++i) {
    if (!reader.Next(pkt)) break;
  }

  samples->clear();
  int prev_cc = -1;
  bool have_cc = false;
  int sc_seen = -1;
  uint64_t i = run->start_packet;
  const uint64_t end = std::min(run->end_packet, reader.total());
  // Two passes: from near_packet to the run end, then from the run start.
  std::vector<uint64_t> order;
  order.reserve(2);
  const uint64_t near = std::min(std::max(near_packet, run->start_packet), end - 1);
  order.push_back(near);
  order.push_back(run->start_packet);

  for (uint64_t start : order) {
    reader.Reset();
    for (uint64_t k = 0; k < start; ++k) {
      if (!reader.Next(pkt)) break;
    }
    prev_cc = -1;
    have_cc = false;
    for (i = start; i < end && static_cast<int>(samples->size()) < count; ++i) {
      if (!reader.Next(pkt)) break;
      if (PacketPid(pkt) != pid) continue;
      const int afc = PacketAfc(pkt);
      const int cc = pkt[3] & 0x0F;
      const bool pusi = PacketPusi(pkt);
      const bool contig = have_cc && cc == ((prev_cc + 1) & 0x0F);
      if (afc == 1 || afc == 3) {
        prev_cc = cc;
        have_cc = true;
      }
      if (!pusi || !contig) continue;
      const int off = TsPayloadOffset(pkt);
      if (off < 0 || off + 16 > 188) continue;
      const int sc = PacketSc(pkt);
      if (sc != 2 && sc != 3) continue;
      if (sc_seen < 0) sc_seen = sc;
      if (sc != sc_seen) continue;
      Sample s;
      s.packet_index = i;
      s.payload_offset = static_cast<uint32_t>(off);
      s.sc = sc;
      std::memcpy(s.bytes, pkt + off, 16);
      samples->push_back(s);
    }
    if (static_cast<int>(samples->size()) >= count) break;
  }

  if (samples->empty()) {
    *error = "no contiguous PUSI samples found in the selected run";
    return false;
  }
  // De-duplicate (the two passes can overlap).
  std::vector<Sample> uniq;
  for (const auto& s : *samples) {
    bool dup = false;
    for (const auto& u : uniq) {
      if (u.packet_index == s.packet_index) {
        dup = true;
        break;
      }
    }
    if (!dup) uniq.push_back(s);
  }
  *samples = std::move(uniq);
  return true;
}

uint64_t CountPesOk(const std::string& path, int pid, const CsaKey& key,
                    uint64_t start_packet, uint64_t end_packet,
                    uint64_t* scrambled_packets, uint64_t* pusi_packets,
                    std::string* error) {
  *scrambled_packets = 0;
  *pusi_packets = 0;
  PacketReader reader;
  int sync = 0;
  uint64_t size = 0;
  std::string err;
  if (!reader.Open(path, &err, &sync, &size)) {
    *error = err;
    return 0;
  }
  const uint64_t total = reader.total();
  if (end_packet == 0 || end_packet > total) end_packet = total;
  if (start_packet > total) return 0;
  uint8_t pkt[kTsPacket];
  for (uint64_t i = 0; i < start_packet; ++i) {
    if (!reader.Next(pkt)) break;
  }
  uint64_t ok = 0;
  for (uint64_t i = start_packet; i < end_packet; ++i) {
    if (!reader.Next(pkt)) break;
    if (PacketPid(pkt) != pid) continue;
    const int sc = PacketSc(pkt);
    if (sc != 2 && sc != 3) continue;
    const int off = TsPayloadOffset(pkt);
    if (off < 0 || off + 8 > 188) continue;
    ++*scrambled_packets;
    uint8_t payload[kTsPayloadMax];
    const size_t len = 188 - off;
    std::memcpy(payload, pkt + off, len);
    DecryptPayloadN(key, payload, len);
    if (PacketPusi(pkt)) {
      ++*pusi_packets;
      if (LooksLikePes(payload, len)) ++ok;
    }
  }
  return ok;
}

bool DecryptRange(const std::string& in_path, const std::string& out_path,
                  const std::vector<int>& pids, const CsaKey& key,
                  uint64_t start_packet, uint64_t end_packet,
                  uint64_t* decrypted_packets, uint64_t* pes_ok,
                  std::string* error) {
  *decrypted_packets = 0;
  *pes_ok = 0;
  PacketReader reader;
  int sync = 0;
  uint64_t size = 0;
  if (!reader.Open(in_path, error, &sync, &size)) return false;
  const uint64_t total = reader.total();
  if (end_packet == 0 || end_packet > total) end_packet = total;

  FILE* out = std::fopen(out_path.c_str(), "wb");
  if (!out) {
    *error = "cannot open output " + out_path;
    return false;
  }
  uint8_t pkt[kTsPacket];
  uint8_t payload[kTsPayloadMax];
  for (uint64_t i = 0; i < total; ++i) {
    if (!reader.Next(pkt)) break;
    if (i >= start_packet && i < end_packet) {
      const int p = PacketPid(pkt);
      if (std::find(pids.begin(), pids.end(), p) != pids.end()) {
        const int sc = PacketSc(pkt);
        const int off = TsPayloadOffset(pkt);
        if ((sc == 2 || sc == 3) && off >= 0 && off + 8 <= 188) {
          const size_t len = 188 - off;
          std::memcpy(payload, pkt + off, len);
          DecryptPayloadN(key, payload, len);
          std::memcpy(pkt + off, payload, len);
          pkt[3] &= 0x3F;  // clear transport_scrambling_control
          ++*decrypted_packets;
          if (PacketPusi(pkt) && LooksLikePes(payload, len)) ++*pes_ok;
        }
      }
    }
    if (std::fwrite(pkt, 1, kTsPacket, out) != kTsPacket) {
      *error = "write failed";
      std::fclose(out);
      return false;
    }
  }
  std::fclose(out);
  return true;
}

}  // namespace webbiss
