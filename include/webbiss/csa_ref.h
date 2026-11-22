// Reference DVB-CSA1 implementation.
//
// This is a direct port of the independent decoder embedded in WebBiss
// tools.html (<script id="decrypt-worker-source">).  It is used as the
// golden reference for self-tests and for verifying recovered control words.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace webbiss {

constexpr size_t kCsaBlock = 8;
constexpr size_t kTsPacket = 188;
constexpr size_t kTsPayloadMax = 184;
constexpr size_t kCsaSchedule = 56;

struct CsaKey {
  uint8_t cw[8] = {};
  uint8_t sched[kCsaSchedule] = {};

  static CsaKey FromCw(const uint8_t cw[8]);
  // 12-hex BISS-style key: cw = [k0,k1,k2,sum, k3,k4,k5,sum].
  static CsaKey FromBiss12(const uint8_t key6[6]);
};

class StreamCipher {
 public:
  StreamCipher(const CsaKey& key, const uint8_t iv[8]);
  void GenerateBlock(uint8_t out[8]);

 private:
  void Step(uint8_t t, uint8_t e, bool absorb);
  void Shift(uint8_t* s, uint8_t v);

  uint8_t a_[10];
  uint8_t b_[10];
  uint8_t x_ = 0, y_ = 0, z_ = 0, d_ = 0, e_ = 0, f_ = 0;
  uint8_t p_ = 0, q_ = 0, r_ = 0;
};

void BlockDecrypt(const uint8_t sched[kCsaSchedule], uint8_t block[8]);
void BlockEncrypt(const uint8_t sched[kCsaSchedule], uint8_t block[8]);

// Decrypt/encrypt `len` bytes in place.  len must be a multiple of 8 and >= 8.
void DecryptPayloadN(const CsaKey& key, uint8_t* payload, size_t len);
void EncryptPayloadN(const CsaKey& key, uint8_t* payload, size_t len);

// CW <-> 12-hex key helpers.
void Biss12ToCw(const uint8_t key6[6], uint8_t cw[8]);
void CwToBiss12(const uint8_t cw[8], uint8_t key6[6]);

bool ParseHex(const std::string& text, uint8_t* out, size_t len);
std::string HexBytes(const uint8_t* data, size_t len, bool upper = true);
// Accepts 12 hex (BISS key) or 16 hex (full CW).
bool ParseKey(const std::string& text, CsaKey* key, std::string* error);

// True when the buffer begins like an MPEG PES packet.
bool LooksLikePes(const uint8_t* p, size_t len);

}  // namespace webbiss
