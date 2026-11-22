#include "webbiss/csa_ref.h"

#include <cstring>

#include "webbiss/tables.h"

namespace webbiss {
namespace {

inline uint8_t PermByte(uint8_t x) {
  return static_cast<uint8_t>(255 & (((41 & x) << 1) | ((2 & x) << 6) |
                                     ((4 & x) << 3) | ((16 & x) >> 2) |
                                     ((64 & x) >> 6) | ((128 & x) >> 4)));
}

inline int HexNibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

}  // namespace

CsaKey CsaKey::FromCw(const uint8_t cw[8]) {
  CsaKey key{};
  std::memcpy(key.cw, cw, 8);

  uint8_t n[kCsaSchedule] = {};
  std::memcpy(n + 48, cw, 8);
  for (int t = 5; t >= 0; --t) {
    const int r = 8 * t;
    const int s = r + 8;
    for (int bit = 0; bit < 64; ++bit) {
      if (!((n[s + bit / 8] >> (7 - bit % 8)) & 1)) continue;
      const int o = kKeyPermRaw[bit] - 1;
      n[r + o / 8] |= static_cast<uint8_t>(1u << (7 - o % 8));
    }
  }
  for (int t = 0; t < 7; ++t) {
    for (int i = 0; i < 8; ++i) key.sched[8 * t + i] = n[8 * t + i] ^ t;
  }
  return key;
}

CsaKey CsaKey::FromBiss12(const uint8_t key6[6]) {
  uint8_t cw[8];
  Biss12ToCw(key6, cw);
  return FromCw(cw);
}

void Biss12ToCw(const uint8_t key6[6], uint8_t cw[8]) {
  cw[0] = key6[0];
  cw[1] = key6[1];
  cw[2] = key6[2];
  cw[3] = static_cast<uint8_t>(key6[0] + key6[1] + key6[2]);
  cw[4] = key6[3];
  cw[5] = key6[4];
  cw[6] = key6[5];
  cw[7] = static_cast<uint8_t>(key6[3] + key6[4] + key6[5]);
}

void CwToBiss12(const uint8_t cw[8], uint8_t key6[6]) {
  key6[0] = cw[0];
  key6[1] = cw[1];
  key6[2] = cw[2];
  key6[3] = cw[4];
  key6[4] = cw[5];
  key6[5] = cw[6];
}

void BlockDecrypt(const uint8_t sched[kCsaSchedule], uint8_t b[8]) {
  for (int o = 55; o >= 0; --o) {
    const uint8_t s0 = b[0], s1 = b[1], s2 = b[2], s3 = b[3];
    const uint8_t s4 = b[4], s5 = b[5], s6 = b[6], s7 = b[7];
    const uint8_t y = kBlockSbox[sched[o] ^ s6];
    const uint8_t p = s7 ^ y;
    b[0] = p;
    b[1] = s0;
    b[2] = static_cast<uint8_t>(s1 ^ p);
    b[3] = static_cast<uint8_t>(s2 ^ p);
    b[4] = static_cast<uint8_t>(s3 ^ p);
    b[5] = s4;
    b[6] = static_cast<uint8_t>(s5 ^ PermByte(y));
    b[7] = s6;
  }
}

void BlockEncrypt(const uint8_t sched[kCsaSchedule], uint8_t b[8]) {
  for (int o = 0; o < 56; ++o) {
    const uint8_t n0 = b[0], n1 = b[1], n2 = b[2], n3 = b[3];
    const uint8_t n4 = b[4], n5 = b[5], n6 = b[6], s6 = b[7];
    const uint8_t y = kBlockSbox[sched[o] ^ s6];
    b[0] = n1;
    b[1] = static_cast<uint8_t>(n2 ^ n0);
    b[2] = static_cast<uint8_t>(n3 ^ n0);
    b[3] = static_cast<uint8_t>(n4 ^ n0);
    b[4] = n5;
    b[5] = static_cast<uint8_t>(n6 ^ PermByte(y));
    b[6] = s6;
    b[7] = static_cast<uint8_t>(n0 ^ y);
  }
}

StreamCipher::StreamCipher(const CsaKey& key, const uint8_t iv[8]) {
  std::memset(a_, 0, sizeof(a_));
  std::memset(b_, 0, sizeof(b_));
  for (int i = 0; i < 4; ++i) {
    a_[2 * i] = static_cast<uint8_t>((key.cw[i] >> 4) & 0xF);
    a_[2 * i + 1] = static_cast<uint8_t>(key.cw[i] & 0xF);
    b_[2 * i] = static_cast<uint8_t>((key.cw[i + 4] >> 4) & 0xF);
    b_[2 * i + 1] = static_cast<uint8_t>(key.cw[i + 4] & 0xF);
  }
  for (int t = 0; t < 8; ++t) {
    const uint8_t hi = static_cast<uint8_t>((iv[t] >> 4) & 0xF);
    const uint8_t lo = static_cast<uint8_t>(iv[t] & 0xF);
    for (int j = 0; j < 4; ++j) {
      Step((j & 1) ? lo : hi, (j & 1) ? hi : lo, true);
    }
  }
}

void StreamCipher::Shift(uint8_t* s, uint8_t v) {
  for (int i = 9; i > 0; --i) s[i] = s[i - 1];
  s[0] = static_cast<uint8_t>(v & 0xF);
}

void StreamCipher::Step(uint8_t t, uint8_t e, bool absorb) {
  const auto bit = [](uint8_t v, int k) { return static_cast<uint8_t>((v >> k) & 1); };
  const uint8_t* a = a_;
  const uint8_t* b = b_;

  const uint8_t s0 = kStreamSbox[32 * 0 + (bit(a[3], 0) << 4 | bit(a[0], 2) << 3 |
                                          bit(a[5], 1) << 2 | bit(a[6], 3) << 1 |
                                          bit(a[8], 0))];
  const uint8_t s1 = kStreamSbox[32 * 1 + (bit(a[1], 1) << 4 | bit(a[2], 2) << 3 |
                                          bit(a[5], 3) << 2 | bit(a[6], 0) << 1 |
                                          bit(a[8], 1))];
  const uint8_t s2 = kStreamSbox[32 * 2 + (bit(a[0], 3) << 4 | bit(a[1], 0) << 3 |
                                          bit(a[4], 1) << 2 | bit(a[4], 3) << 1 |
                                          bit(a[5], 2))];
  const uint8_t s3 = kStreamSbox[32 * 3 + (bit(a[2], 3) << 4 | bit(a[0], 1) << 3 |
                                          bit(a[1], 3) << 2 | bit(a[3], 2) << 1 |
                                          bit(a[7], 0))];
  const uint8_t s4 = kStreamSbox[32 * 4 + (bit(a[4], 2) << 4 | bit(a[3], 3) << 3 |
                                          bit(a[5], 0) << 2 | bit(a[7], 1) << 1 |
                                          bit(a[8], 2))];
  const uint8_t s5 = kStreamSbox[32 * 5 + (bit(a[2], 1) << 4 | bit(a[3], 1) << 3 |
                                          bit(a[4], 0) << 2 | bit(a[6], 2) << 1 |
                                          bit(a[8], 3))];
  const uint8_t s6 = kStreamSbox[32 * 6 + (bit(a[1], 2) << 4 | bit(a[2], 0) << 3 |
                                          bit(a[6], 1) << 2 | bit(a[7], 2) << 1 |
                                          bit(a[7], 3))];
  const uint8_t dd = static_cast<uint8_t>(
      (bit(b[8], 2) ^ bit(b[5], 3) ^ bit(b[2], 1) ^ bit(b[7], 0)) |
      ((bit(b[4], 3) ^ bit(b[7], 2) ^ bit(b[3], 0) ^ bit(b[4], 1)) << 1) |
      ((bit(b[5], 0) ^ bit(b[7], 1) ^ bit(b[2], 3) ^ bit(b[3], 2)) << 2) |
      ((bit(b[2], 0) ^ bit(b[5], 1) ^ bit(b[6], 2) ^ bit(b[8], 3)) << 3));

  uint8_t y = static_cast<uint8_t>(a_[9] ^ x_);
  uint8_t pv = static_cast<uint8_t>(b_[6] ^ b_[9] ^ y_);
  if (absorb) {
    y ^= static_cast<uint8_t>(d_ ^ t);
    pv ^= e;
  }
  if (p_ != 0) pv = static_cast<uint8_t>(((pv << 1) & 0xF) | (pv >> 3));
  d_ = static_cast<uint8_t>(e_ ^ z_ ^ dd);
  const uint8_t saved_f = f_;
  if (q_ != 0) {
    const uint8_t sum = static_cast<uint8_t>(z_ + e_ + r_);
    f_ = static_cast<uint8_t>(sum & 0xF);
    r_ = static_cast<uint8_t>(sum >> 4);
  } else {
    f_ = e_;
  }
  e_ = saved_f;
  Shift(a_, y);
  Shift(b_, pv);
  x_ = static_cast<uint8_t>((s0 >> 1 & 1) | ((s1 >> 1 & 1) << 1) | ((s2 & 1) << 2) |
                            ((s3 & 1) << 3));
  y_ = static_cast<uint8_t>((s2 >> 1 & 1) | ((s3 >> 1 & 1) << 1) | ((s4 & 1) << 2) |
                            ((s5 & 1) << 3));
  z_ = static_cast<uint8_t>((s4 >> 1 & 1) | ((s5 >> 1 & 1) << 1) | ((s0 & 1) << 2) |
                            ((s1 & 1) << 3));
  p_ = static_cast<uint8_t>(s6 >> 1);
  q_ = static_cast<uint8_t>(s6 & 1);
}

void StreamCipher::GenerateBlock(uint8_t out[8]) {
  for (int k = 0; k < 8; ++k) {
    uint8_t n = 0;
    for (int t = 0; t < 4; ++t) {
      Step(0, 0, false);
      const int sh = 6 - 2 * t;
      const uint8_t b0 = static_cast<uint8_t>((d_ >> 2 & 1) ^ (d_ >> 3 & 1));
      const uint8_t b1 = static_cast<uint8_t>((1 & d_) ^ (d_ >> 1 & 1));
      n |= static_cast<uint8_t>((b0 << (sh + 1)) | (b1 << sh));
    }
    out[k] = n;
  }
}

void DecryptPayloadN(const CsaKey& key, uint8_t* payload, size_t len) {
  if (len < 8) return;
  StreamCipher st(key, payload);
  uint8_t ks[8];
  for (size_t i = 8; i < len; i += 8) {
    st.GenerateBlock(ks);
    const size_t n = (len - i < 8) ? (len - i) : 8;
    for (size_t j = 0; j < n; ++j) payload[i + j] ^= ks[j];
  }
  // Only complete 8-byte blocks go through the block cipher, matching the
  // reference decoder (a trailing partial block is stream-XORed only).
  for (size_t n = 0; n + 8 <= len; n += 8) {
    if (n > 0) {
      for (size_t j = 0; j < 8; ++j) payload[n - 8 + j] ^= payload[n + j];
    }
    BlockDecrypt(key.sched, payload + n);
  }
}

void EncryptPayloadN(const CsaKey& key, uint8_t* payload, size_t len) {
  if (len < 8 || (len % 8) != 0) return;
  // Invert chaining + block decryption from the last block backwards.
  for (size_t bi = len / 8; bi-- > 0;) {
    const size_t n = bi * 8;
    if (n + 8 < len) {
      for (size_t j = 0; j < 8; ++j) payload[n + j] ^= payload[n + 8 + j];
    }
    BlockEncrypt(key.sched, payload + n);
  }
  // payload now holds Y; C[0..7] = Y[0..7].
  StreamCipher st(key, payload);
  uint8_t ks[8];
  for (size_t i = 8; i + 8 <= len; i += 8) {
    st.GenerateBlock(ks);
    for (size_t j = 0; j < 8; ++j) payload[i + j] ^= ks[j];
  }
}

bool ParseHex(const std::string& text, uint8_t* out, size_t len) {
  std::string clean;
  clean.reserve(text.size());
  for (char c : text) {
    if (c == ' ' || c == ':' || c == '-') continue;
    clean.push_back(c);
  }
  if (clean.size() != len * 2) return false;
  for (size_t i = 0; i < len; ++i) {
    const int hi = HexNibble(clean[2 * i]);
    const int lo = HexNibble(clean[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  return true;
}

std::string HexBytes(const uint8_t* data, size_t len, bool upper) {
  static const char* kUpper = "0123456789ABCDEF";
  static const char* kLower = "0123456789abcdef";
  const char* digits = upper ? kUpper : kLower;
  std::string out;
  out.reserve(len * 2);
  for (size_t i = 0; i < len; ++i) {
    out.push_back(digits[data[i] >> 4]);
    out.push_back(digits[data[i] & 0xF]);
  }
  return out;
}

bool ParseKey(const std::string& text, CsaKey* key, std::string* error) {
  std::string clean;
  for (char c : text) {
    if (c == ' ' || c == ':' || c == '-') continue;
    clean.push_back(c);
  }
  if (clean.size() == 12) {
    uint8_t k[6];
    if (!ParseHex(clean, k, 6)) {
      *error = "key is not valid hex";
      return false;
    }
    *key = CsaKey::FromBiss12(k);
    return true;
  }
  if (clean.size() == 16) {
    uint8_t cw[8];
    if (!ParseHex(clean, cw, 8)) {
      *error = "key is not valid hex";
      return false;
    }
    *key = CsaKey::FromCw(cw);
    return true;
  }
  *error = "key must be 12 hex (BISS key) or 16 hex (control word)";
  return false;
}

bool LooksLikePes(const uint8_t* p, size_t len) {
  if (len < 4) return false;
  if (p[0] != 0 || p[1] != 0 || p[2] != 1) return false;
  const uint8_t sid = p[3];
  if (sid < 0xBC) return false;
  if (len >= 8) {
    // MPEG-2 PES: byte 6 top bits must be '10'.
    if ((p[6] & 0xC0) != 0x80) return false;
  }
  return true;
}

}  // namespace webbiss
