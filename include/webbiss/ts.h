#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "webbiss/csa_ref.h"

namespace webbiss {

struct PidStat {
  int pid = 0;
  uint64_t packets = 0;
  uint64_t sc[4] = {0, 0, 0, 0};
  uint64_t pusi = 0;
};

struct ParityRun {
  uint64_t start_packet = 0;
  uint64_t end_packet = 0;  // exclusive
  int sc = 0;
  uint64_t pusi = 0;
};

struct Sample {
  uint64_t packet_index = 0;
  uint32_t payload_offset = 0;
  int sc = 0;
  uint8_t bytes[16] = {};
};

struct TsInfo {
  bool ok = false;
  std::string error;
  uint64_t file_size = 0;
  uint64_t packet_count = 0;
  int sync_offset = 0;
  std::vector<PidStat> pids;
  std::vector<ParityRun> runs;  // requested PID only
  std::vector<std::string> services;
  int requested_pid = -1;
  int stream_type = -1;
  int pmt_pid = -1;
  int ecm_pid = -1;
  std::vector<uint16_t> ca_system_ids;
  bool scrambled = false;
  uint8_t suggested_prefix[4] = {0, 0, 1, 0xE0};
  std::string suggested_prefix_source;
};

bool InspectTs(const std::string& path, int pid, TsInfo* info);

bool ExtractSamples(const std::string& path, int pid, uint64_t near_packet,
                    int count, std::vector<Sample>* samples, TsInfo* info,
                    std::string* error);

uint64_t CountPesOk(const std::string& path, int pid, const CsaKey& key,
                    uint64_t start_packet, uint64_t end_packet,
                    uint64_t* scrambled_packets, uint64_t* pusi_packets,
                    std::string* error);

bool DecryptRange(const std::string& in_path, const std::string& out_path,
                  const std::vector<int>& pids, const CsaKey& key,
                  uint64_t start_packet, uint64_t end_packet,
                  uint64_t* decrypted_packets, uint64_t* pes_ok,
                  std::string* error);

// Payload offset inside a TS packet, or -1 when the packet has no payload.
int TsPayloadOffset(const uint8_t* pkt);

}  // namespace webbiss
