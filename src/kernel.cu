// DVB-CSA1 bitsliced block and stream search, derived from WebBiss WGSL.
//
// Each thread owns 32 candidate ordinals (one per bit of a uint32 lane mask).
// Stage 1 checks the first N plaintext bytes of one PES sample; surviving
// ordinals are emitted for CPU verification against the remaining samples.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>

#include "topo284.h"
#include "webbiss/kernel.h"

namespace webbiss {
namespace {

constexpr size_t kMaxSurvivors = 1u << 20;

uint64_t* g_survivors = nullptr;
unsigned long long* g_survivor_count = nullptr;
int* g_overflow = nullptr;
std::string g_summary;

bool CudaOk(cudaError_t rc, const char* what, std::string* error) {
  if (rc == cudaSuccess) return true;
  *error = std::string(what) + ": " + cudaGetErrorString(rc);
  return false;
}

constexpr uint32_t kAllLanes = 0xFFFFFFFFu;

struct U4 {
  uint32_t x, y, z, w;
};

__device__ __forceinline__ U4 X4(U4 a, U4 b) {
  return U4{a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w};
}
struct PtPlanes {
  uint32_t p[8][8];  // [byte of s0/s1][bit], each 0 or 0xFFFFFFFF
};

__device__ __forceinline__ uint32_t BN(uint32_t v) {
  return ~v;
}

struct P2 {
  uint32_t a, b;
};

__device__ __forceinline__ P2 BS1(uint32_t fa, uint32_t fb, uint32_t fc,
                                 uint32_t fd, uint32_t fe) {
  const uint32_t t0 = fa ^ (fb ^ BN((((fa | fb) ^ fc) | (fc ^ fd))));
  const uint32_t t1 = (fa | fb) ^ BN(fc & (fa | (fb ^ fd)));
  const uint32_t t2 = fa ^ ((fb & fd) ^ ((fa & fd) | fc));
  const uint32_t t3 = (fa & fc) ^ (fa ^ ((fa & fb) | fd));
  return P2{t0 ^ (fe & t1), t2 ^ (fe & t3)};
}

__device__ __forceinline__ P2 BS2(uint32_t fa, uint32_t fb, uint32_t fc,
                                 uint32_t fd, uint32_t fe) {
  const uint32_t t0 = fa ^ ((fb & (fc | fd)) ^ (fc ^ BN(fd)));
  const uint32_t t1 = (fa & (fb ^ fd)) | ((fa | fb) & fc);
  const uint32_t t2 = (fb & fd) ^ ((fa & fd) | (fb ^ BN(fc)));
  const uint32_t t3 = (fa & fd) | (fa ^ (fb ^ (fc & fd)));
  return P2{t0 ^ (fe & t1), t2 ^ (fe & t3)};
}

__device__ __forceinline__ P2 BS3(uint32_t fa, uint32_t fb, uint32_t fc,
                                 uint32_t fd, uint32_t fe) {
  const uint32_t t0 = fa ^ (fb ^ ((fc & (fa | fd)) ^ fd));
  const uint32_t t1 = (fa & fc) ^ ((fa ^ fd) | ((fb | fc) ^ BN(fd)));
  const uint32_t t2 = fa ^ (((fb ^ fc) & fd) ^ fc);
  return P2{t0 ^ (BN(fe) & t1), t2 ^ fe};
}

__device__ __forceinline__ P2 BS4(uint32_t fa, uint32_t fb, uint32_t fc,
                                 uint32_t fd, uint32_t fe) {
  const uint32_t t0 = fa ^ (((fc & (fa ^ fd)) | (fb ^ (fc | BN(fd)))));
  const uint32_t t1 = (fa & fb) ^ (fb ^ (((fa | fc) & fd) ^ fc));
  const uint32_t t2 = fa ^ ((fb & fc) | (((fa & (fb ^ fd)) | fc) ^ fd));
  const uint32_t tsa = t0 ^ (fe & (t1 ^ t0));
  return P2{tsa, (tsa ^ t2) ^ fe};
}

__device__ __forceinline__ P2 BS5(uint32_t fa, uint32_t fb, uint32_t fc,
                                 uint32_t fd, uint32_t fe) {
  const uint32_t t0 = ((fa & (fb | fc)) ^ fb) | (((fa ^ fc) | fd) ^ kAllLanes);
  const uint32_t t1 = fb ^ ((fc ^ fd) & (fc ^ (fb | (fa ^ fd))));
  const uint32_t t2 = (fa & fc) ^ (fb ^ (((fb | (fa ^ fc))) & fd));
  const uint32_t t3 = ((fa ^ fb) & (fc ^ kAllLanes)) | fd;
  return P2{t0 ^ (fe & t1), t2 ^ (fe & t3)};
}

__device__ __forceinline__ P2 BS6(uint32_t fa, uint32_t fb, uint32_t fc,
                                 uint32_t fd, uint32_t fe) {
  const uint32_t t0 = ((fa & fc) & fd) ^ ((fb & (fa | fd)) ^ fc);
  const uint32_t t1 = BN(((fa ^ fc) & fd));
  const uint32_t t2 = (fa & (fb | fc)) ^ (fb ^ ((fb & fc) | fd));
  const uint32_t t3 = fc & ((fa & (fb ^ fd)) ^ (fb | fd));
  return P2{t0 ^ (fe & t1), t2 ^ (fe & t3)};
}

__device__ __forceinline__ P2 BS7(uint32_t fa, uint32_t fb, uint32_t fc,
                                 uint32_t fd, uint32_t fe) {
  const uint32_t t0 = fb ^ ((fc & fd) | (fa ^ (fc ^ fd)));
  const uint32_t t1 = (fb | fd) & ((fa & fc) | (fb ^ (fc ^ fd)));
  const uint32_t t2 = (fa | fb) ^ ((fc & (fb | fd)) ^ fd);
  const uint32_t t3 = fd | ((fa & fc) ^ kAllLanes);
  return P2{t0 ^ (fe & t1), t2 ^ (fe & t3)};
}

__device__ __forceinline__ uint32_t Xor3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

__device__ __forceinline__ U4 Extra(U4 B2, U4 B3, U4 B4, U4 B5, U4 B6, U4 B7,
                                    U4 B8) {
  // Four-input XORs fused into XOR3+XOR (2 LOP3 each instead of 3).
  return U4{Xor3(Xor3(B8.z, B5.w, B2.y), B7.x, 0),
            Xor3(Xor3(B4.w, B7.z, B3.x), B4.y, 0),
            Xor3(Xor3(B5.x, B7.y, B2.w), B3.z, 0),
            Xor3(Xor3(B2.x, B5.y, B6.z), B8.w, 0)};
}

__device__ __forceinline__ U4 TNB(U4 nb, uint32_t p) {
  return U4{nb.x ^ ((nb.x ^ nb.w) & p), nb.y ^ ((nb.y ^ nb.x) & p),
            nb.z ^ ((nb.z ^ nb.y) & p), nb.w ^ ((nb.w ^ nb.z) & p)};
}

__device__ __forceinline__ void CDef(const U4& Zin, const U4& Ein,
                                     const U4& Fin, const U4& extra,
                                     uint32_t q, uint32_t& r, U4& D, U4& nE,
                                     U4& nF) {
  const U4 Z = Zin, E = Ein, F = Fin;
  uint32_t c = r;
  uint32_t zx, ze, f0, f1, f2, f3;
  zx = Z.x ^ E.x;
  ze = Z.x & E.x;
  f0 = E.x ^ (q & (Z.x ^ c));
  D.x = extra.x ^ zx;
  c = ze | (zx & c);
  zx = Z.y ^ E.y;
  ze = Z.y & E.y;
  f1 = E.y ^ (q & (Z.y ^ c));
  D.y = extra.y ^ zx;
  c = ze | (zx & c);
  zx = Z.z ^ E.z;
  ze = Z.z & E.z;
  f2 = E.z ^ (q & (Z.z ^ c));
  D.z = extra.z ^ zx;
  c = ze | (zx & c);
  zx = Z.w ^ E.w;
  ze = Z.w & E.w;
  f3 = E.w ^ (q & (Z.w ^ c));
  D.w = extra.w ^ zx;
  c = ze | (zx & c);
  nE = F;
  nF = U4{f0, f1, f2, f3};
  r = r ^ (q & (c ^ r));
}

template <bool ABSORB>
__device__ __forceinline__ void Step(U4* A, U4* B, U4& D, U4& E, U4& F, U4& Xv,
                                     U4& Yv, U4& Zv, uint32_t& p, uint32_t& q,
                                     uint32_t& r, U4 ain, U4 bin) {
  const U4 extra = Extra(B[2], B[3], B[4], B[5], B[6], B[7], B[8]);
  U4 nextA = X4(A[9], Xv);
  U4 nextB = X4(X4(B[6], B[9]), Yv);
  if (ABSORB) {
    nextA = X4(nextA, X4(D, ain));
    nextB = X4(nextB, bin);
  }
  nextB = TNB(nextB, p);
  CDef(Zv, E, F, extra, q, r, D, E, F);

  const P2 s1 = BS1(A[0].z, A[5].y, A[6].w, A[8].x, A[3].x);
  const P2 s2 = BS2(A[2].z, A[5].w, A[6].x, A[8].y, A[1].y);
  const P2 s3 = BS3(A[1].x, A[4].y, A[4].w, A[5].z, A[0].w);
  const P2 s4 = BS4(A[0].y, A[1].w, A[3].z, A[7].x, A[2].w);
  const P2 s5 = BS5(A[3].w, A[5].x, A[7].y, A[8].z, A[4].z);
  const P2 s6 = BS6(A[3].y, A[4].x, A[6].z, A[8].w, A[2].y);
  const P2 s7 = BS7(A[2].x, A[6].y, A[7].z, A[7].w, A[1].z);
  Xv = U4{s1.a, s2.a, s3.b, s4.b};
  Yv = U4{s3.a, s4.a, s5.b, s6.b};
  Zv = U4{s5.a, s6.a, s1.b, s2.b};
  p = s7.a;
  q = s7.b;

#pragma unroll
  for (int k = 9; k > 0; --k) {
    A[k] = A[k - 1];
    B[k] = B[k - 1];
  }
  A[0] = nextA;
  B[0] = nextB;
}

// Key planes in the WGSL layout: planes[byte][stream_bit], with
// stream_bit = (logical_bit + 4) & 7 and bytes 3/7 filled with checksums.
__device__ __forceinline__ void BuildKeyPlanes(uint64_t group,
                                               uint32_t planes[8][8]) {
  const uint32_t kCounters[5] = {0xAAAAAAAAu, 0xCCCCCCCCu, 0xF0F0F0F0u,
                                 0xFF00FF00u, 0xFFFF0000u};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) planes[i][j] = 0;
  }
#pragma unroll
  for (int bit = 0; bit < 48; ++bit) {
    const uint32_t gbit = static_cast<uint32_t>((group >> bit) & 1ull);
    const uint32_t plane = (bit < 5) ? kCounters[bit] : (0u - gbit);
    const int chunk = bit >> 3;
    const int byte = (chunk < 3) ? (6 - chunk) : (5 - chunk);
    const int sb = ((bit & 7) + 4) & 7;
    planes[byte][sb] = plane;
  }
  // fill_checksum_planes: add three byte planes into a fourth.
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int b0 = half * 4, b1 = b0 + 1, b2 = b0 + 2, ob = b0 + 3;
    uint32_t carry01 = 0, carry012 = 0;
#pragma unroll
    for (int bit = 0; bit < 8; ++bit) {
      const int sb = (bit + 4) & 7;
      const uint32_t a = planes[b0][sb], b = planes[b1][sb];
      const uint32_t c = planes[b2][sb];
      const uint32_t s01 = a ^ b ^ carry01;
      carry01 = (a & b) | (carry01 & (a ^ b));
      planes[ob][sb] = s01 ^ c ^ carry012;
      carry012 = (s01 & c) | (carry012 & (s01 ^ c));
    }
  }
}

__device__ __forceinline__ void InitStreamFromPlanes(const uint32_t planes[8][8],
                                                     U4* A, U4* B) {
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    A[i] = U4{0, 0, 0, 0};
    B[i] = U4{0, 0, 0, 0};
  }
#pragma unroll
  for (int byte = 0; byte < 8; ++byte) {
    for (int q = 0; q < 2; ++q) {
      const U4 v{planes[byte][4 * q], planes[byte][4 * q + 1],
                 planes[byte][4 * q + 2], planes[byte][4 * q + 3]};
      if (byte < 4) {
        A[2 * byte + q] = v;
      } else {
        B[2 * (byte - 4) + q] = v;
      }
    }
  }
}

// Absorb the IV and produce the first plaintext bytes for all lanes.
// A/B must already hold the key planes.  Returns the surviving lane mask
// (union over up to four expected prefixes) when do_filter is set.
__device__ __forceinline__ uint32_t CheckStream(
    uint32_t s2, const uint32_t prefs[4],
    const uint32_t block[4][8], U4* A, U4* B, uint32_t* ks_out, int ks_lane,
    bool do_filter, const PtPlanes& pt) {
  U4 D{0, 0, 0, 0}, E{0, 0, 0, 0}, F{0, 0, 0, 0};
  U4 Xv{0, 0, 0, 0}, Yv{0, 0, 0, 0}, Zv{0, 0, 0, 0};
  uint32_t p = 0, q = 0, r = 0;

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const U4 in1{pt.p[i][4], pt.p[i][5], pt.p[i][6], pt.p[i][7]};
    const U4 in2{pt.p[i][0], pt.p[i][1], pt.p[i][2], pt.p[i][3]};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bool odd = (j & 1) != 0;
      Step<true>(A, B, D, E, F, Xv, Yv, Zv, p, q, r,
                       odd ? in2 : in1, odd ? in1 : in2);
    }
  }

  uint32_t masks[4] = {kAllLanes, kAllLanes, kAllLanes, kAllLanes};
#pragma unroll
  for (int bi = 0; bi < 4; ++bi) {
    uint32_t op[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      Step<false>(A, B, D, E, F, Xv, Yv, Zv, p, q, r,
                        U4{0, 0, 0, 0}, U4{0, 0, 0, 0});
      const uint32_t t0 = D.x ^ D.y;
      const uint32_t t1 = D.z ^ D.w;
      op[7] = op[5];
      op[6] = op[4];
      op[5] = op[3];
      op[4] = op[2];
      op[3] = op[1];
      op[2] = op[0];
      op[1] = t1;
      op[0] = t0;
    }
    if (ks_out) {
      uint32_t byte = 0;
#pragma unroll
      for (int bit = 0; bit < 8; ++bit) byte |= ((op[bit] >> ks_lane) & 1u) << bit;
      ks_out[bi] = byte;
    }
    if (!do_filter) continue;
    const uint32_t c = (s2 >> (8 * bi)) & 0xFF;
#pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      const uint32_t e = (prefs[pi] >> (8 * bi)) & 0xFF;
      const uint32_t m = masks[pi];
      uint32_t mismatch = 0;
#pragma unroll
      for (int bit = 0; bit < 8; ++bit) {
        const uint32_t cp = ((c >> bit) & 1) ? m : 0u;
        const uint32_t ep = ((e >> bit) & 1) ? m : 0u;
        mismatch |= block[bi][bit] ^ op[bit] ^ cp ^ ep;
      }
      masks[pi] &= ~mismatch;
    }
    if (!ks_out && (masks[0] | masks[1] | masks[2] | masks[3]) == 0) break;
  }
  if (!do_filter) return kAllLanes;
  return masks[0] | masks[1] | masks[2] | masks[3];
}

// Bitsliced block decryption across 32 lanes (WGSL "Bit Slice" mode).
// Produces D(C0)[0..3] as bit planes in `out`.
__device__ __forceinline__ void BsBlockDecrypt(const uint32_t planes[8][8],
                                               const PtPlanes& pt,
                                               uint32_t out[4][8]) {
  uint32_t kbits[64];
#pragma unroll
  for (int b = 0; b < 64; ++b) {
    const int bit = 7 - (b & 7);
    kbits[b] = planes[b >> 3][(bit + 4) & 7];
  }

  uint32_t r1[8], r2[8], r3[8], r4[8];
  uint32_t r5[8], r6[8], r7[8], r8[8];
#pragma unroll
  for (int bit = 0; bit < 8; ++bit) {
    r1[bit] = pt.p[0][bit];
    r2[bit] = pt.p[1][bit];
    r3[bit] = pt.p[2][bit];
    r4[bit] = pt.p[3][bit];
    r5[bit] = pt.p[4][bit];
    r6[bit] = pt.p[5][bit];
    r7[bit] = pt.p[6][bit];
    r8[bit] = pt.p[7][bit];
  }

#pragma unroll 1
  for (int g_step = 0; g_step < 7; ++g_step) {
    const uint32_t g = 6 - g_step;
    const uint32_t g0 = (g & 1) ? kAllLanes : 0u;
    const uint32_t g1 = (g & 2) ? kAllLanes : 0u;
    const uint32_t g2 = (g & 4) ? kAllLanes : 0u;
#pragma unroll 1
    for (int j_step = 0; j_step < 8; ++j_step) {
      const int base = (7 - j_step) * 8;
      detail::Topo284BlockRound(
          kbits[base + 7], kbits[base + 6], kbits[base + 5], kbits[base + 4],
          kbits[base + 3], kbits[base + 2], kbits[base + 1], kbits[base], g0,
          g1, g2, r1, r2, r3, r4, r5, r6, r7, r8);
    }
    if (g > 0) detail::Topo284KeyPermute(kbits);
  }
  for (int i = 0; i < 8; ++i) {
    out[0][i] = r1[i];
    out[1][i] = r2[i];
    out[2][i] = r3[i];
    out[3][i] = r4[i];
  }
}

__global__ void __launch_bounds__(128, 3) SearchKernel(
    uint64_t base, uint64_t count, uint32_t s2,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint64_t* survivors, unsigned long long* survivor_count,
    unsigned long long max_survivors, int* overflow, PtPlanes pt) {
  const uint64_t gid =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t group = base + gid * 32ull;
  if (group >= base + count) return;

  const uint32_t prefs[4] = {p0, p1, p2, p3};
  uint32_t planes[8][8];
  BuildKeyPlanes(group, planes);
  uint32_t block[4][8];
  BsBlockDecrypt(planes, pt, block);

  U4 A[10], B[10];
  InitStreamFromPlanes(planes, A, B);
  uint32_t hit = CheckStream(s2, prefs, block, A, B, nullptr, 0, true, pt);
  while (hit) {
    const int lane = __ffs(hit) - 1;
    hit &= hit - 1;
    const unsigned long long idx = atomicAdd(survivor_count, 1ull);
    if (idx < max_survivors) {
      survivors[idx] = group + static_cast<uint64_t>(lane);
    } else {
      *overflow = 1;
    }
  }
}

__global__ void DebugKernel(uint64_t ordinal, uint32_t s2, uint8_t* out_block,
                            uint8_t* out_prefix, PtPlanes pt) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint64_t group = ordinal & ~31ull;
  const int lane = static_cast<int>(ordinal & 31);
  uint32_t planes[8][8];
  BuildKeyPlanes(group, planes);
  uint32_t block[4][8];
  BsBlockDecrypt(planes, pt, block);
  for (int bi = 0; bi < 4; ++bi) {
    uint32_t byte = 0;
    for (int bit = 0; bit < 8; ++bit) byte |= ((block[bi][bit] >> lane) & 1u) << bit;
    out_block[bi] = static_cast<uint8_t>(byte);
  }
  U4 A[10], B[10];
  InitStreamFromPlanes(planes, A, B);
  const uint32_t no_prefs[4] = {0, 0, 0, 0};
  uint32_t ks[4] = {0, 0, 0, 0};
  CheckStream(s2, no_prefs, block, A, B, ks, lane, false, pt);
  for (int bi = 0; bi < 4; ++bi) {
    const uint32_t c = (s2 >> (8 * bi)) & 0xFF;
    out_prefix[bi] =
        static_cast<uint8_t>(ks[bi] ^ c ^ out_block[bi]);
  }
}

PtPlanes MakePtPlanes(const SearchSample& sample) {
  PtPlanes pt{};
  for (int b = 0; b < 8; ++b) {
    const uint32_t byte = (b < 4)
                              ? ((sample.w[0] >> (8 * b)) & 0xFFu)
                              : ((sample.w[1] >> (8 * (b - 4))) & 0xFFu);
    for (int bit = 0; bit < 8; ++bit) {
      pt.p[b][bit] = ((byte >> bit) & 1u) ? 0xFFFFFFFFu : 0u;
    }
  }
  return pt;
}

}  // namespace

void FormatControlWord(uint64_t ordinal, uint8_t cw[8]) {
  // Ordinal bytes are laid out big-endian; the checksum bytes sit at 3 and 7.
  cw[0] = static_cast<uint8_t>((ordinal >> 40) & 0xFF);
  cw[1] = static_cast<uint8_t>((ordinal >> 32) & 0xFF);
  cw[2] = static_cast<uint8_t>((ordinal >> 24) & 0xFF);
  cw[4] = static_cast<uint8_t>((ordinal >> 16) & 0xFF);
  cw[5] = static_cast<uint8_t>((ordinal >> 8) & 0xFF);
  cw[6] = static_cast<uint8_t>(ordinal & 0xFF);
  cw[3] = static_cast<uint8_t>(cw[0] + cw[1] + cw[2]);
  cw[7] = static_cast<uint8_t>(cw[4] + cw[5] + cw[6]);
}

bool InitGpu(int device, std::string* error) {
  int count = 0;
  if (!CudaOk(cudaGetDeviceCount(&count), "cudaGetDeviceCount", error)) return false;
  if (count == 0) {
    *error = "no CUDA devices";
    return false;
  }
  if (device < 0 || device >= count) {
    *error = "invalid CUDA device index";
    return false;
  }
  if (!CudaOk(cudaSetDevice(device), "cudaSetDevice", error)) return false;

  cudaDeviceProp prop{};
  if (!CudaOk(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties", error)) {
    return false;
  }
  char line[512];
  std::snprintf(line, sizeof(line), "%s (sm_%d%d, %d MB, %d SMs)", prop.name,
                prop.major, prop.minor,
                static_cast<int>(prop.totalGlobalMem >> 20),
                prop.multiProcessorCount);
  g_summary = line;

  if (CudaOk(cudaMalloc(&g_survivors, kMaxSurvivors * sizeof(uint64_t)),
             "cudaMalloc survivors", error) &&
      CudaOk(cudaMalloc(&g_survivor_count, sizeof(unsigned long long)),
             "cudaMalloc count", error) &&
      CudaOk(cudaMalloc(&g_overflow, sizeof(int)), "cudaMalloc overflow", error)) {
    return true;
  }
  ShutdownGpu();
  return false;
}

void ShutdownGpu() {
  if (g_survivors) cudaFree(g_survivors);
  if (g_survivor_count) cudaFree(g_survivor_count);
  if (g_overflow) cudaFree(g_overflow);
  g_survivors = nullptr;
  g_survivor_count = nullptr;
  g_overflow = nullptr;
}

std::string GpuSummary() { return g_summary; }

bool GpuSearch(const SearchConfig& cfg, uint64_t start, uint64_t end,
               std::vector<uint64_t>* survivors, std::string* error) {
  survivors->clear();
  if (!g_survivors) {
    *error = "GPU not initialized";
    return false;
  }
  if (cfg.prefixes.empty()) {
    *error = "no expected prefix";
    return false;
  }
  if ((start & 31ull) != 0 || (end & 31ull) != 0) {
    *error = "search range must be a multiple of 32";
    return false;
  }
  const SearchSample& sample = cfg.sample;
  uint32_t prefs[4] = {cfg.prefixes[0], cfg.prefixes[0], cfg.prefixes[0],
                       cfg.prefixes[0]};
  for (size_t i = 0; i < cfg.prefixes.size() && i < 4; ++i) prefs[i] = cfg.prefixes[i];
  const int threads = (cfg.threads > 0) ? std::min(cfg.threads, 128) : 128;
  constexpr uint64_t launch = 1ull << 30;

  if (!CudaOk(cudaMemset(g_survivor_count, 0, sizeof(unsigned long long)),
              "reset count", error)) {
    return false;
  }
  if (!CudaOk(cudaMemset(g_overflow, 0, sizeof(int)), "reset overflow", error)) {
    return false;
  }

  const PtPlanes pt = MakePtPlanes(sample);

  uint64_t cur = start;
  while (cur < end) {
    const uint64_t n = std::min<uint64_t>(launch, end - cur);
    const uint64_t groups = n / 32;
    const int blocks = static_cast<int>((groups + threads - 1) / threads);
    SearchKernel<<<blocks, threads>>>(
        cur, n, sample.w[2], prefs[0], prefs[1], prefs[2], prefs[3],
        g_survivors, g_survivor_count,
        kMaxSurvivors, g_overflow, pt);
    if (!CudaOk(cudaGetLastError(), "search launch", error)) return false;
    cur += n;
  }
  if (!CudaOk(cudaDeviceSynchronize(), "search sync", error)) return false;

  unsigned long long count = 0;
  int overflow = 0;
  if (!CudaOk(cudaMemcpy(&count, g_survivor_count, sizeof(count),
                         cudaMemcpyDeviceToHost),
              "copy count", error)) {
    return false;
  }
  if (!CudaOk(cudaMemcpy(&overflow, g_overflow, sizeof(overflow),
                         cudaMemcpyDeviceToHost),
              "copy overflow", error)) {
    return false;
  }
  if (overflow || count > kMaxSurvivors) {
    *error = "survivor buffer overflow";
    return false;
  }
  survivors->resize(count);
  if (count) {
    if (!CudaOk(cudaMemcpy(survivors->data(), g_survivors,
                           count * sizeof(uint64_t), cudaMemcpyDeviceToHost),
                "copy survivors", error)) {
      return false;
    }
  }
  return true;
}

GpuDebugBuffer::~GpuDebugBuffer() {
  if (bytes_) cudaFree(bytes_);
}

bool GpuDebugBuffer::ReadPlaintext(uint64_t ordinal, const SearchSample& sample,
                                   uint8_t block[4], uint8_t prefix[4],
                                   std::string* error) {
  uint8_t result[8];
  if (!bytes_ && !CudaOk(cudaMalloc(&bytes_, sizeof(result)), "malloc debug result", error)) {
    return false;
  }
  DebugKernel<<<1, 1>>>(ordinal, sample.w[2], bytes_, bytes_ + 4, MakePtPlanes(sample));
  if (!CudaOk(cudaGetLastError(), "debug launch", error) ||
      !CudaOk(cudaMemcpy(result, bytes_, sizeof(result), cudaMemcpyDeviceToHost),
              "copy debug result", error)) {
    return false;
  }
  std::copy_n(result, 4, block);
  std::copy_n(result + 4, 4, prefix);
  return true;
}

bool GpuDebugPlaintext(uint64_t ordinal, const SearchSample& sample,
                       uint8_t block[4], uint8_t prefix[4],
                       std::string* error) {
  GpuDebugBuffer buffer;
  return buffer.ReadPlaintext(ordinal, sample, block, prefix, error);
}

}  // namespace webbiss
