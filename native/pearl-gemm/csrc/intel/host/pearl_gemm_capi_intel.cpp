#include "blake3_sycl.hpp"
#include "sycl_runtime.hpp"
#include "../../capi/pearl_gemm_capi.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {

constexpr int kHeaderBytes = 640;
constexpr int kSyncBytes = 8;
constexpr int kXmxM = 8;
constexpr int kXmxN = 16;
constexpr int kXmxK = 32;
constexpr int kCtaM = 128;
constexpr int kCtaN = 256;
constexpr int kProofTile = 16;
constexpr int kTranscriptSlots = 16;
#ifndef AKOYA_INTEL_XMX_SG
#define AKOYA_INTEL_XMX_SG 16
#endif
constexpr int kSubgroupSize = AKOYA_INTEL_XMX_SG;
constexpr int kSubgroupsPerWorkgroup = 16;
constexpr int kWorkgroupSize = kSubgroupSize * kSubgroupsPerWorkgroup;
static_assert(kSubgroupSize == 16 || kSubgroupSize == 32,
              "AKOYA_INTEL_XMX_SG must be 16 or 32");

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

struct SeedBytes {
  uint8_t v[32];
};

struct IntelWorkspace {
  PearlCapiWorkspaceParams params{};
  bool installed = false;
  uint8_t* d_header = nullptr;
  uint32_t* d_B_vnni = nullptr;
  uint32_t* d_esimd_transcript = nullptr;
  size_t esimd_transcript_words = 0;
  int B_vnni_n = 0;
  int B_vnni_k = 0;
};

sycl::queue& qref(void* stream) { return *akoya::intel::as_queue(stream); }

int profile_budget() {
  static int budget = [] {
    const char* env = std::getenv("AKOYA_INTEL_PROFILE");
    if (!env || !*env || std::strcmp(env, "0") == 0) return 0;
    const char* count = std::getenv("AKOYA_INTEL_PROFILE_COUNT");
    if (!count || !*count) return 4;
    int parsed = std::atoi(count);
    return parsed > 0 ? parsed : 4;
  }();
  return budget;
}

bool take_profile_slot() {
  static std::atomic<int> remaining{profile_budget()};
  int old = remaining.load(std::memory_order_relaxed);
  while (old > 0) {
    if (remaining.compare_exchange_weak(old, old - 1, std::memory_order_relaxed))
      return true;
  }
  return false;
}

bool use_esimd_n16() {
  static bool enabled = [] {
    const char* env = std::getenv("AKOYA_INTEL_ESIMD_N16");
    return env && *env && std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

size_t esimd_transcript_words_for(int m, int n, int k, int r) {
  if (m <= 0 || n <= 0 || k <= 0 || r != 128) return 0;
  if ((m % kCtaM) != 0 || (n % kCtaN) != 0 || (k % kXmxK) != 0) return 0;
  const size_t cta_m_count = static_cast<size_t>(m / kCtaM);
  const size_t cta_n_count = static_cast<size_t>(n / kCtaN);
  const size_t groups_per_cta = static_cast<size_t>(kCtaN / kProofTile);
  const size_t proof_rows_per_group = static_cast<size_t>(kCtaM / kProofTile);
  return cta_m_count * cta_n_count * groups_per_cta *
         proof_rows_per_group * kTranscriptSlots;
}

uint64_t splitmix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

uint32_t load32_host(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

bool is_power_of_two(long x) { return x > 0 && (x & (x - 1)) == 0; }

void tensor_hash_submit(sycl::queue& q, const uint8_t* data, uint32_t len,
                        uint8_t* out, const uint8_t* key, uint8_t* roots,
                        uint8_t* leaf_cvs) {
  long nchunks = (static_cast<long>(len) + b3::CHUNK_SIZE - 1) / b3::CHUNK_SIZE;
  if (nchunks > 1 && roots && is_power_of_two(nchunks)) {
    const uint32_t* key_words = reinterpret_cast<const uint32_t*>(key);
    uint32_t* cvs = reinterpret_cast<uint32_t*>(roots);

    q.parallel_for(sycl::range<1>(static_cast<size_t>(nchunks)), [=](sycl::id<1> id) {
      long i = static_cast<long>(id[0]);
      long off = i * b3::CHUNK_SIZE;
      long rem = static_cast<long>(len) - off;
      uint32_t cv[8];
      if (rem >= static_cast<long>(b3::CHUNK_SIZE)) {
        b3::chunk_cv(data + off, static_cast<uint64_t>(i), key_words, false, cv);
      } else {
        b3::init_cv(cv, key_words);
        int nb = static_cast<int>((rem + 63) / 64);
        if (nb < 1) nb = 1;
        for (int b = 0; b < nb; ++b) {
          uint32_t block[16];
          uint8_t buf[64];
          for (int j = 0; j < 64; ++j)
            buf[j] = (off + b * 64 + j < len) ? data[off + b * 64 + j] : 0;
          for (int j = 0; j < 16; ++j) block[j] = b3::load_le32(buf + j * 4);
          int blen = static_cast<int>(rem) - b * 64;
          if (blen > 64) blen = 64;
          if (blen < 0) blen = 0;
          uint32_t f = key_words ? b3::KEYED_HASH : 0;
          if (b == 0) f |= b3::CHUNK_START;
          if (b == nb - 1) f |= b3::CHUNK_END;
          b3::compress(cv, block, static_cast<uint64_t>(i), static_cast<uint32_t>(blen), f);
        }
      }
      for (int j = 0; j < 8; ++j) cvs[i * 8 + j] = cv[j];
      if (leaf_cvs) b3::cv_to_bytes(cv, leaf_cvs + i * 32);
    });

    long level = nchunks;
    while (level > 1) {
      long half = level >> 1;
      q.parallel_for(sycl::range<1>(static_cast<size_t>(half)), [=](sycl::id<1> id) {
        long i = static_cast<long>(id[0]);
        uint32_t cv[8];
        b3::parent_cv(cvs + (2 * i) * 8, cvs + (2 * i + 1) * 8,
                      key_words, half == 1, cv);
        for (int j = 0; j < 8; ++j) cvs[i * 8 + j] = cv[j];
      });
      level = half;
    }

    q.submit([&](sycl::handler& h) {
      h.single_task([=] { b3::cv_to_bytes(cvs, out); });
    });
    return;
  }

  q.submit([&](sycl::handler& h) {
    h.single_task([=] {
      const uint32_t* key_words = reinterpret_cast<const uint32_t*>(key);
      uint32_t* cvs = reinterpret_cast<uint32_t*>(roots);
      if (nchunks <= 1) {
        b3::hash_small(data, static_cast<int>(len), key_words, out);
        if (leaf_cvs) {
          for (int i = 0; i < 32; ++i) leaf_cvs[i] = out[i];
        }
        return;
      }

      for (long i = 0; i < nchunks; ++i) {
        long off = i * b3::CHUNK_SIZE;
        long rem = static_cast<long>(len) - off;
        uint32_t cv[8];
        if (rem >= static_cast<long>(b3::CHUNK_SIZE)) {
          b3::chunk_cv(data + off, static_cast<uint64_t>(i), key_words, false, cv);
        } else {
          b3::init_cv(cv, key_words);
          int nb = static_cast<int>((rem + 63) / 64);
          if (nb < 1) nb = 1;
          for (int b = 0; b < nb; ++b) {
            uint32_t block[16];
            uint8_t buf[64];
            for (int j = 0; j < 64; ++j) buf[j] = (off + b * 64 + j < len) ? data[off + b * 64 + j] : 0;
            for (int j = 0; j < 16; ++j) block[j] = b3::load_le32(buf + j * 4);
            int blen = static_cast<int>(rem) - b * 64;
            if (blen > 64) blen = 64;
            if (blen < 0) blen = 0;
            uint32_t f = b3::KEYED_HASH;
            if (b == 0) f |= b3::CHUNK_START;
            if (b == nb - 1) f |= b3::CHUNK_END;
            b3::compress(cv, block, static_cast<uint64_t>(i), static_cast<uint32_t>(blen), f);
          }
        }
        for (int j = 0; j < 8; ++j) cvs[i * 8 + j] = cv[j];
        if (leaf_cvs) b3::cv_to_bytes(cv, leaf_cvs + i * 32);
      }

      long level = nchunks;
      while (level > 1) {
        long half = level >> 1;
        for (long i = 0; i < half; ++i) {
          uint32_t cv[8];
          b3::parent_cv(cvs + (2 * i) * 8, cvs + (2 * i + 1) * 8,
                        key_words, half == 1, cv);
          for (int j = 0; j < 8; ++j) cvs[i * 8 + j] = cv[j];
        }
        level = half;
      }
      b3::cv_to_bytes(cvs, out);
    });
  });
}

void commitment_submit(sycl::queue& q, const uint8_t* a_hash, const uint8_t* b_hash,
                       const uint8_t* key, uint8_t* commit_a, uint8_t* commit_b) {
  q.submit([&](sycl::handler& h) {
    h.single_task([=] {
      uint8_t buf[64];
      for (int i = 0; i < 32; ++i) {
        buf[i] = key[i];
        buf[32 + i] = b_hash[i];
      }
      b3::hash_small(buf, 64, nullptr, commit_b);
      for (int i = 0; i < 32; ++i) {
        buf[i] = commit_b[i];
        buf[32 + i] = a_hash[i];
      }
      b3::hash_small(buf, 64, nullptr, commit_a);
    });
  });
}

void lcg_submit(sycl::queue& q, void* dst, int64_t n, uint64_t seed_lo,
                uint64_t seed_hi) {
  auto* out = static_cast<int8_t*>(dst);
  int64_t n8 = n / 8;
  int64_t work = n8 + ((n % 8) ? 1 : 0);
  uint64_t base = splitmix64(seed_lo ^ splitmix64(seed_hi));
  q.parallel_for(sycl::range<1>(static_cast<size_t>(work)), [=](sycl::id<1> id) {
    int64_t i = static_cast<int64_t>(id[0]);
    uint64_t z = splitmix64(base + static_cast<uint64_t>(i));
    int limit = (i == n8 && (n % 8)) ? static_cast<int>(n % 8) : 8;
    for (int b = 0; b < limit; ++b) {
      uint32_t v = static_cast<uint32_t>((z >> (b * 8)) & 0xff);
      out[i * 8 + b] = static_cast<int8_t>(static_cast<int>(v % 127) - 63);
    }
  });
}

void bseed_submit(sycl::queue& q, const uint8_t* bseed, uint64_t offset,
                  void* dst, int64_t n) {
  SeedBytes seed{};
  std::memcpy(seed.v, bseed, 32);
  auto* out = static_cast<int8_t*>(dst);
  q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    uint64_t global = offset + static_cast<uint64_t>(id[0]);
    uint64_t block_idx = global / 64;
    int byte_in_block = static_cast<int>(global & 63);
    uint32_t cv[8];
    b3::init_cv(cv, nullptr);
    uint32_t msg[16];
    for (int i = 0; i < 8; ++i) msg[i] = b3::load_le32(seed.v + i * 4);
    for (int i = 8; i < 16; ++i) msg[i] = 0;
    uint32_t words[16];
    b3::compress_full(cv, msg, block_idx, 32,
                      b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, words);
    uint32_t word = words[byte_in_block / 4];
    uint32_t by = (word >> ((byte_in_block & 3) * 8)) & 0xff;
    out[id[0]] = static_cast<int8_t>(static_cast<int>(by % 127) - 63);
  });
}

void build_msg(uint8_t m[64], int pos, int value, const SeedBytes& seed) {
  for (int i = 0; i < 64; ++i) m[i] = 0;
  m[pos * 4] = value & 0xff;
  m[pos * 4 + 1] = (value >> 8) & 0xff;
  m[pos * 4 + 2] = (value >> 16) & 0xff;
  m[pos * 4 + 3] = (value >> 24) & 0xff;
  for (int i = 0; i < 32; ++i) m[32 + i] = seed.v[i];
}

void noise_gen_submit(sycl::queue& q, int r, int m, int n, int k,
                      void* eal, void* eal_fp16,
                      void* ear_r, void* ear_k,
                      void* ebl_r, void* ebl_k,
                      void* ebr, void* ebr_fp16,
                      const uint8_t* key_a, const uint8_t* key_b) {
  SeedBytes seed_a{}, seed_b{};
  std::memcpy(seed_a.v, "A_tensor", 8);
  std::memcpy(seed_b.v, "B_tensor", 8);

  auto submit_uniform = [&](void* out_void, void* scaled_void, int rows, int scale,
                            SeedBytes seed, const uint8_t* key) {
    if (!out_void) return;
    auto* out = static_cast<int8_t*>(out_void);
    auto* scaled = static_cast<sycl::half*>(scaled_void);
    const uint32_t* key_words = reinterpret_cast<const uint32_t*>(key);
    int total = rows * r;
    int hashes = (total + 31) / 32;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(hashes)), [=](sycl::id<1> id) {
      int i = static_cast<int>(id[0]);
      uint8_t msg[64];
      build_msg(msg, 0, 1 + i, seed);
      uint8_t h[32];
      b3::hash_small(msg, 64, key_words, h);
      for (int j = 0; j < 32; ++j) {
        int idx = i * 32 + j;
        if (idx < total) {
          int8_t v = static_cast<int8_t>(static_cast<int>(h[j] & 63) - 32);
          out[idx] = v;
          if (scaled) scaled[idx] = sycl::half(static_cast<float>(static_cast<int>(v) * scale));
        }
      }
    });
  };

  auto submit_perm = [&](void* k_major_void, void* r_major_void, SeedBytes seed,
                         const uint8_t* key) {
    if (!k_major_void && !r_major_void) return;
    if (k_major_void) q.memset(k_major_void, 0, static_cast<size_t>(r) * k);
    if (r_major_void) q.memset(r_major_void, 0, static_cast<size_t>(k) * r);
    auto* km = static_cast<int8_t*>(k_major_void);
    auto* rm = static_cast<int8_t*>(r_major_void);
    const uint32_t* key_words = reinterpret_cast<const uint32_t*>(key);
    int draws = (k * 4 + 31) / 32;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(draws)), [=](sycl::id<1> id) {
      int i = static_cast<int>(id[0]);
      uint8_t msg[64];
      build_msg(msg, 1, 1 + i, seed);
      uint8_t h[32];
      b3::hash_small(msg, 64, key_words, h);
      for (int kk = 0; kk < 8; ++kk) {
        int col = i * 8 + kk;
        if (col >= k) break;
        uint32_t u = b3::load_le32(h + kk * 4);
        int fi = static_cast<int>(u & static_cast<uint32_t>(r - 1));
        int si = fi ^ (1 + static_cast<int>((static_cast<uint64_t>(r - 1) * u) >> 32));
        if (km) {
          km[static_cast<size_t>(fi) * k + col] = 1;
          km[static_cast<size_t>(si) * k + col] = -1;
        }
        if (rm) {
          rm[static_cast<size_t>(col) * r + fi] = 1;
          rm[static_cast<size_t>(col) * r + si] = -1;
        }
      }
    });
  };

  if (key_a) {
    submit_uniform(eal, eal_fp16, m, -1, seed_a, key_a);
    submit_perm(ear_k, ear_r, seed_a, key_a);
  }
  if (key_b) {
    submit_uniform(ebr, ebr_fp16, n, -4, seed_b, key_b);
    submit_perm(ebl_k, ebl_r, seed_b, key_b);
  }
}

void noise_b_submit(sycl::queue& q, const PearlCapiNoiseBParams* p) {
  int n = p->n, k = p->k, r = p->r;
  auto* B = static_cast<const int8_t*>(p->B);
  auto* EBL_R = static_cast<const int8_t*>(p->EBL_R_major);
  auto* EBR = static_cast<const int8_t*>(p->EBR);
  auto* out = static_cast<int8_t*>(p->BpEB);
  q.parallel_for(sycl::range<1>(static_cast<size_t>(n) * k), [=](sycl::id<1> id) {
    size_t idx = id[0];
    int row = static_cast<int>(idx / k);
    int col = static_cast<int>(idx % k);
    int sum = 0;
    for (int rr = 0; rr < r; ++rr) {
      sum += static_cast<int>(EBL_R[static_cast<size_t>(col) * r + rr]) *
             static_cast<int>(EBR[static_cast<size_t>(row) * r + rr]);
    }
    out[idx] = static_cast<int8_t>(static_cast<int>(B[idx]) + static_cast<int8_t>(sum));
  });
}

void pack_b_vnni_submit(sycl::queue& q, IntelWorkspace* w, const int8_t* B,
                        int n, int k) {
  if (!w || !w->d_B_vnni || !B || (n % kProofTile) != 0 ||
      (k % kXmxK) != 0) {
    return;
  }
  const int n_tiles = n / kProofTile;
  const int k_blocks = k / kXmxK;
  auto* out = w->d_B_vnni;
  q.parallel_for(
      sycl::range<1>(static_cast<size_t>(n_tiles) * k_blocks * 128),
      [=](sycl::id<1> id) {
        size_t idx = id[0];
        int word = static_cast<int>(idx % 128);
        int nn = word & 15;
        int kk4 = word >> 4;
        int kb = static_cast<int>((idx / 128) % k_blocks);
        int nt = static_cast<int>(idx / (static_cast<size_t>(128) * k_blocks));
        int nrow = nt * kProofTile + nn;
        int kcol = kb * kXmxK + kk4 * 4;
        uint32_t v = 0;
        v |= static_cast<uint8_t>(B[static_cast<size_t>(nrow) * k + kcol + 0]);
        v |= static_cast<uint32_t>(
                 static_cast<uint8_t>(B[static_cast<size_t>(nrow) * k + kcol + 1]))
             << 8;
        v |= static_cast<uint32_t>(
                 static_cast<uint8_t>(B[static_cast<size_t>(nrow) * k + kcol + 2]))
             << 16;
        v |= static_cast<uint32_t>(
                 static_cast<uint8_t>(B[static_cast<size_t>(nrow) * k + kcol + 3]))
             << 24;
        out[idx] = v;
      });
  w->B_vnni_n = n;
  w->B_vnni_k = k;
}

uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

void write_u32(uint8_t* p, int off, uint32_t v) {
  p[off] = v & 0xff;
  p[off + 1] = (v >> 8) & 0xff;
  p[off + 2] = (v >> 16) & 0xff;
  p[off + 3] = (v >> 24) & 0xff;
}

inline void hash_transcript_words(const uint32_t tr[kTranscriptSlots],
                                  const uint32_t* key,
                                  uint32_t out[8]) {
  uint32_t cv[8];
  uint32_t block[16];
  b3::init_cv(cv, key);
  for (int i = 0; i < 16; ++i) block[i] = tr[i];
  b3::compress(cv, block, 0, 64,
               (key ? b3::KEYED_HASH : 0) |
                   b3::CHUNK_START | b3::CHUNK_END | b3::ROOT);
  for (int i = 0; i < 8; ++i) out[i] = cv[i];
}

void transcript_submit(sycl::queue& q, IntelWorkspace* w,
                       void* host_signal_header_pinned) {
  const auto p = w->params;
  const int m = p.m, n = p.n, k = p.k, r = p.r;
  auto* A = static_cast<const int8_t*>(p.ApEA);
  auto* B = static_cast<const int8_t*>(p.BpEB);
  auto* pow_key = static_cast<const uint32_t*>(p.pow_key);
  auto* pow_target = static_cast<const uint32_t*>(p.pow_target);
  auto* sync = static_cast<int*>(p.host_signal_sync);
  auto* hdr = w->d_header;

  q.memset(hdr, 0, kHeaderBytes);

  if ((m % kCtaM) == 0 && (n % kCtaN) == 0 &&
      (k % kXmxK) == 0 && r == 128) {
    const int cta_m_count = m / kCtaM;
    const int cta_n_count = n / kCtaN;
    const int num_ctas = cta_m_count * cta_n_count;
    const int groups_per_cta = kCtaN / kProofTile;
    const int num_groups = num_ctas * groups_per_cta;

    const int proof_rows_per_group = kCtaM / kProofTile;
    const size_t transcript_words =
        static_cast<size_t>(num_groups) * proof_rows_per_group * kTranscriptSlots;

    if (use_esimd_n16() && w->d_B_vnni && w->d_esimd_transcript &&
        w->esimd_transcript_words >= transcript_words) {
      if (w->B_vnni_n != n || w->B_vnni_k != k) {
        pack_b_vnni_submit(q, w, B, n, k);
      }
      const int k_blocks = k / kXmxK;
      auto* A_u32 = reinterpret_cast<const uint32_t*>(A);
      auto* B_vnni = w->d_B_vnni;
      auto* transcripts = w->d_esimd_transcript;

      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(static_cast<size_t>(num_groups)),
                       [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
          const int group = static_cast<int>(id[0]);
          const int cta = group / groups_per_cta;
          const int n_sub = group - cta * groups_per_cta;
          const int cta_m = cta / cta_n_count;
          const int cta_n = cta - cta_m * cta_n_count;
          const int m0_base = cta_m * kCtaM;
          const int n_tile = cta_n * groups_per_cta + n_sub;

          esimd::simd<int32_t, 128> acc00(0, 0), acc01(0, 0);
          esimd::simd<int32_t, 128> acc10(0, 0), acc11(0, 0);
          esimd::simd<int32_t, 128> acc20(0, 0), acc21(0, 0);
          esimd::simd<int32_t, 128> acc30(0, 0), acc31(0, 0);
          esimd::simd<int32_t, 128> acc40(0, 0), acc41(0, 0);
          esimd::simd<int32_t, 128> acc50(0, 0), acc51(0, 0);
          esimd::simd<int32_t, 128> acc60(0, 0), acc61(0, 0);
          esimd::simd<int32_t, 128> acc70(0, 0), acc71(0, 0);
          uint32_t tr0[kTranscriptSlots], tr1[kTranscriptSlots];
          uint32_t tr2[kTranscriptSlots], tr3[kTranscriptSlots];
          uint32_t tr4[kTranscriptSlots], tr5[kTranscriptSlots];
          uint32_t tr6[kTranscriptSlots], tr7[kTranscriptSlots];
#pragma unroll
          for (int i = 0; i < kTranscriptSlots; ++i) {
            tr0[i] = tr1[i] = tr2[i] = tr3[i] = 0;
            tr4[i] = tr5[i] = tr6[i] = tr7[i] = 0;
          }

          for (int kb = 0; kb < k_blocks; ++kb) {
            const int k0_words = (kb * kXmxK) / 4;
            auto b = esimd::load_2d<uint32_t, 16, 8, 1, false, false>(
                B_vnni + (static_cast<size_t>(n_tile) * k_blocks + kb) * 128,
                63, 7, 63, 0, 0);
#define AKOYA_ACC_PM(P, A0, A1)                                                     \
            do {                                                                    \
              auto a0_##P = esimd::load_2d<uint32_t, 8, 8, 1, false, false>(        \
                  A_u32, k - 1, m - 1, k - 1, k0_words,                             \
                  m0_base + (P) * kProofTile);                                      \
              auto a1_##P = esimd::load_2d<uint32_t, 8, 8, 1, false, false>(        \
                  A_u32, k - 1, m - 1, k - 1, k0_words,                             \
                  m0_base + (P) * kProofTile + kXmxM);                              \
              A0 = A0 + xmx::dpas<8, 8, int32_t, uint32_t, uint32_t,                \
                                  xmx::dpas_argument_type::s8,                      \
                                  xmx::dpas_argument_type::s8, 128, 64>(b, a0_##P); \
              A1 = A1 + xmx::dpas<8, 8, int32_t, uint32_t, uint32_t,                \
                                  xmx::dpas_argument_type::s8,                      \
                                  xmx::dpas_argument_type::s8, 128, 64>(b, a1_##P); \
            } while (0)
            AKOYA_ACC_PM(0, acc00, acc01);
            AKOYA_ACC_PM(1, acc10, acc11);
            AKOYA_ACC_PM(2, acc20, acc21);
            AKOYA_ACC_PM(3, acc30, acc31);
            AKOYA_ACC_PM(4, acc40, acc41);
            AKOYA_ACC_PM(5, acc50, acc51);
            AKOYA_ACC_PM(6, acc60, acc61);
            AKOYA_ACC_PM(7, acc70, acc71);
#undef AKOYA_ACC_PM

            if ((((kb + 1) * kXmxK) % r) == 0) {
              const int snapshot = (((kb + 1) * kXmxK) / r) - 1;
              const int slot = snapshot & (kTranscriptSlots - 1);
#define AKOYA_XOR_PAIR_TO(DST, A0, A1)                                          \
              do {                                                              \
                auto xor128_##DST = (A0).template bit_cast_view<uint32_t>() ^   \
                                    (A1).template bit_cast_view<uint32_t>();    \
                auto xor64_##DST = xor128_##DST.template select<64, 1>(0) ^     \
                                   xor128_##DST.template select<64, 1>(64);     \
                auto xor32_##DST = xor64_##DST.template select<32, 1>(0) ^      \
                                   xor64_##DST.template select<32, 1>(32);      \
                auto xor16_##DST = xor32_##DST.template select<16, 1>(0) ^      \
                                   xor32_##DST.template select<16, 1>(16);      \
                auto xor8_##DST = xor16_##DST.template select<8, 1>(0) ^        \
                                  xor16_##DST.template select<8, 1>(8);         \
                auto xor4_##DST = xor8_##DST.template select<4, 1>(0) ^         \
                                  xor8_##DST.template select<4, 1>(4);          \
                auto xor2_##DST = xor4_##DST.template select<2, 1>(0) ^         \
                                  xor4_##DST.template select<2, 1>(2);          \
                auto xor1_##DST = xor2_##DST.template select<1, 1>(0) ^         \
                                  xor2_##DST.template select<1, 1>(1);          \
                (DST) = xor1_##DST[0];                                          \
              } while (0)
#define AKOYA_MIX_TR(TR, A0, A1)                                                \
              do {                                                              \
                uint32_t x;                                                     \
                AKOYA_XOR_PAIR_TO(x, A0, A1);                                   \
                (TR)[slot] = rotl32((TR)[slot], 13) ^ x;                       \
              } while (0)
              AKOYA_MIX_TR(tr0, acc00, acc01);
              AKOYA_MIX_TR(tr1, acc10, acc11);
              AKOYA_MIX_TR(tr2, acc20, acc21);
              AKOYA_MIX_TR(tr3, acc30, acc31);
              AKOYA_MIX_TR(tr4, acc40, acc41);
              AKOYA_MIX_TR(tr5, acc50, acc51);
              AKOYA_MIX_TR(tr6, acc60, acc61);
              AKOYA_MIX_TR(tr7, acc70, acc71);
#undef AKOYA_MIX_TR
#undef AKOYA_XOR_PAIR_TO
            }
          }

#define AKOYA_STORE_TR(P, TR)                                                   \
          do {                                                                  \
            esimd::simd<uint32_t, kTranscriptSlots> tv;                         \
            for (int ti = 0; ti < kTranscriptSlots; ++ti) tv[ti] = (TR)[ti];    \
            esimd::block_store<uint32_t, kTranscriptSlots>(                     \
                transcripts + (static_cast<size_t>(group) * proof_rows_per_group + (P)) * \
                                  kTranscriptSlots,                             \
                tv);                                                            \
          } while (0)
          AKOYA_STORE_TR(0, tr0);
          AKOYA_STORE_TR(1, tr1);
          AKOYA_STORE_TR(2, tr2);
          AKOYA_STORE_TR(3, tr3);
          AKOYA_STORE_TR(4, tr4);
          AKOYA_STORE_TR(5, tr5);
          AKOYA_STORE_TR(6, tr6);
          AKOYA_STORE_TR(7, tr7);
#undef AKOYA_STORE_TR
        });
      });

      q.parallel_for(sycl::range<1>(
                         static_cast<size_t>(num_groups) * proof_rows_per_group),
                     [=](sycl::id<1> id) {
        const int proof = static_cast<int>(id[0]);
        const int group = proof / proof_rows_per_group;
        const int proof_m = proof - group * proof_rows_per_group;
        const int cta = group / groups_per_cta;
        const int n_sub = group - cta * groups_per_cta;
        const int cta_m = cta / cta_n_count;
        const int cta_n = cta - cta_m * cta_n_count;

        const uint32_t* tr = transcripts + static_cast<size_t>(proof) * kTranscriptSlots;
        uint32_t tr_words[kTranscriptSlots];
        for (int i = 0; i < kTranscriptSlots; ++i) {
          tr_words[i] = tr[i];
        }

        uint32_t hw[8];
        hash_transcript_words(tr_words, pow_key, hw);

        bool found = true;
        for (int i = 7; i >= 0; --i) {
          if (hw[i] > pow_target[i]) {
            found = false;
            break;
          }
          if (hw[i] < pow_target[i]) break;
        }

        if (found) {
          sycl::atomic_ref<int, sycl::memory_order::relaxed,
                           sycl::memory_scope::device,
                           sycl::access::address_space::global_space>
              ref(sync[0]);
          int expected = 0;
          if (ref.compare_exchange_strong(expected, 1)) {
            for (int i = 0; i < kHeaderBytes; ++i) hdr[i] = 0;
            write_u32(hdr, 0, 1);
            write_u32(hdr, 40, static_cast<uint32_t>(cta_m * 8 + proof_m));
            write_u32(hdr, 44, static_cast<uint32_t>(cta_n * 16 + n_sub));
            hdr[64] = 16;
            hdr[65] = 0;
            for (int i = 0; i < 16; ++i) {
              hdr[66 + i] = static_cast<uint8_t>(i);
              hdr[322 + i] = static_cast<uint8_t>(i);
            }
            write_u32(hdr, 580, static_cast<uint32_t>(m));
            write_u32(hdr, 584, static_cast<uint32_t>(n));
            write_u32(hdr, 588, static_cast<uint32_t>(k));
            write_u32(hdr, 592, 16);
            write_u32(hdr, 596, 16);
            write_u32(hdr, 600, static_cast<uint32_t>(r));
            for (int i = 0; i < 8; ++i) write_u32(hdr, 604 + i * 4, pow_target[i]);
          }
        }
      });

      if (host_signal_header_pinned) {
        q.memcpy(host_signal_header_pinned, hdr, kHeaderBytes);
      }
      return;
    }

    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> half_transcript(
          kSubgroupsPerWorkgroup * kTranscriptSlots, h);
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_groups) * kWorkgroupSize),
                            sycl::range<1>(kWorkgroupSize)),
          [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubgroupSize)]] {
            const int lid = static_cast<int>(item.get_local_linear_id());
            const int sgid = lid / kSubgroupSize;
            sycl::sub_group sg = item.get_sub_group();
            const int sg_lid = static_cast<int>(sg.get_local_id()[0]);

            const int group = static_cast<int>(item.get_group_linear_id());
            const int cta = group / groups_per_cta;
            const int n_sub = group - cta * groups_per_cta;
            const int cta_m = cta / cta_n_count;
            const int cta_n = cta - cta_m * cta_n_count;

            const int proof_m = sgid >> 1;  // 0..7, each proof tile is two 8-row XMX halves.
            const int half_m = sgid & 1;
            const int m0 = cta_m * kCtaM + proof_m * kProofTile + half_m * kXmxM;

            uint32_t tr[kTranscriptSlots];
            for (int i = 0; i < kTranscriptSlots; ++i) tr[i] = 0;

            const int n0 = cta_n * kCtaN + n_sub * kProofTile;

            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a,
                             kXmxM, kXmxK, mx::layout::row_major>
                jmA;
            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b,
                             kXmxK, kXmxN, mx::layout::col_major>
                jmB;
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator,
                             kXmxM, kXmxN>
                jmC;
            mx::joint_matrix_fill(sg, jmC, 0);

            for (int k0 = 0; k0 < k; k0 += kXmxK) {
              auto pa = sycl::address_space_cast<
                  sycl::access::address_space::global_space,
                  sycl::access::decorated::no>(A + static_cast<size_t>(m0) * k + k0);
              auto pb = sycl::address_space_cast<
                  sycl::access::address_space::global_space,
                  sycl::access::decorated::no>(B + static_cast<size_t>(n0) * k + k0);

              mx::joint_matrix_load(sg, jmA, pa, k);
              mx::joint_matrix_load(sg, jmB, pb, k);
              mx::joint_matrix_mad(sg, jmC, jmA, jmB, jmC);

              if (((k0 + kXmxK) % r) == 0) {
                uint32_t lane_xor = 0;
                mx::joint_matrix_apply(sg, jmC, [&](auto elem) {
                  lane_xor ^= static_cast<uint32_t>(static_cast<int32_t>(elem));
                });
                uint32_t sg_xor = sycl::reduce_over_group(
                    sg, lane_xor, sycl::bit_xor<uint32_t>());
                if (sg_lid == 0) {
                  int snapshot = ((k0 + kXmxK) / r) - 1;
                  int slot = snapshot & (kTranscriptSlots - 1);
                  tr[slot] = rotl32(tr[slot], 13) ^ sg_xor;
                }
              }
            }

            if (sg_lid == 0) {
              for (int i = 0; i < kTranscriptSlots; ++i) {
                half_transcript[sgid * kTranscriptSlots + i] = tr[i];
              }
            }
            item.barrier(sycl::access::fence_space::local_space);

            if (half_m == 0 && sg_lid == 0) {
              uint32_t tr_words[kTranscriptSlots];
              for (int i = 0; i < kTranscriptSlots; ++i) {
                uint32_t v = half_transcript[sgid * kTranscriptSlots + i] ^
                             half_transcript[(sgid + 1) * kTranscriptSlots + i];
                tr_words[i] = v;
              }

              uint32_t hw[8];
              hash_transcript_words(tr_words, pow_key, hw);

              bool found = true;
              for (int i = 7; i >= 0; --i) {
                if (hw[i] > pow_target[i]) {
                  found = false;
                  break;
                }
                if (hw[i] < pow_target[i]) break;
              }

              if (found) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    ref(sync[0]);
                int expected = 0;
                if (ref.compare_exchange_strong(expected, 1)) {
                  for (int i = 0; i < kHeaderBytes; ++i) hdr[i] = 0;
                  write_u32(hdr, 0, 1);
                  write_u32(hdr, 40, static_cast<uint32_t>(cta_m * 8 + proof_m));
                  write_u32(hdr, 44, static_cast<uint32_t>(cta_n * 16 + n_sub));
                  hdr[64] = 16;
                  hdr[65] = 0;
                  for (int i = 0; i < 16; ++i) {
                    hdr[66 + i] = static_cast<uint8_t>(i);
                    hdr[322 + i] = static_cast<uint8_t>(i);
                  }
                  write_u32(hdr, 580, static_cast<uint32_t>(m));
                  write_u32(hdr, 584, static_cast<uint32_t>(n));
                  write_u32(hdr, 588, static_cast<uint32_t>(k));
                  write_u32(hdr, 592, 16);
                  write_u32(hdr, 596, 16);
                  write_u32(hdr, 600, static_cast<uint32_t>(r));
                  for (int i = 0; i < 8; ++i) write_u32(hdr, 604 + i * 4, pow_target[i]);
                }
              }
            }
          });
    });

    if (host_signal_header_pinned) {
      q.memcpy(host_signal_header_pinned, hdr, kHeaderBytes);
    }
    return;
  }

  size_t tiles_m = static_cast<size_t>(m / 16);
  size_t tiles_n = static_cast<size_t>(n / 16);
  q.parallel_for(sycl::range<1>(tiles_m * tiles_n), [=](sycl::id<1> id) {
    size_t tile = id[0];
    int tm = static_cast<int>(tile / tiles_n);
    int tn = static_cast<int>(tile % tiles_n);
    int m0 = tm * 16;
    int n0 = tn * 16;
    int32_t acc[256];
    uint32_t tr[16];
    for (int i = 0; i < 256; ++i) acc[i] = 0;
    for (int i = 0; i < 16; ++i) tr[i] = 0;

    int snapshots = k / r;
    for (int s = 0; s < snapshots; ++s) {
      int k0 = s * r;
      for (int a = 0; a < 16; ++a) {
        for (int b = 0; b < 16; ++b) {
          int sum = 0;
          for (int kk = 0; kk < r; ++kk) {
            sum += static_cast<int>(A[static_cast<size_t>(m0 + a) * k + k0 + kk]) *
                   static_cast<int>(B[static_cast<size_t>(n0 + b) * k + k0 + kk]);
          }
          acc[a * 16 + b] += sum;
        }
      }
      uint32_t x = 0;
      for (int i = 0; i < 256; ++i) x ^= static_cast<uint32_t>(acc[i]);
      int slot = s & 15;
      tr[slot] = rotl32(tr[slot], 13) ^ x;
    }

    uint32_t hw[8];
    hash_transcript_words(tr, pow_key, hw);
    bool found = true;
    for (int i = 7; i >= 0; --i) {
      if (hw[i] > pow_target[i]) {
        found = false;
        break;
      }
      if (hw[i] < pow_target[i]) break;
    }

    if (found) {
      sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                       sycl::access::address_space::global_space>
          ref(sync[0]);
      int expected = 0;
      if (ref.compare_exchange_strong(expected, 1)) {
        for (int i = 0; i < kHeaderBytes; ++i) hdr[i] = 0;
        write_u32(hdr, 0, 1);
        write_u32(hdr, 40, static_cast<uint32_t>(tm));
        write_u32(hdr, 44, static_cast<uint32_t>(tn));
        hdr[64] = 16;
        hdr[65] = 0;
        for (int i = 0; i < 16; ++i) {
          hdr[66 + i] = static_cast<uint8_t>(i);
          hdr[322 + i] = static_cast<uint8_t>(i);
        }
        write_u32(hdr, 580, static_cast<uint32_t>(m));
        write_u32(hdr, 584, static_cast<uint32_t>(n));
        write_u32(hdr, 588, static_cast<uint32_t>(k));
        write_u32(hdr, 592, 16);
        write_u32(hdr, 596, 16);
        write_u32(hdr, 600, static_cast<uint32_t>(r));
        for (int i = 0; i < 8; ++i) write_u32(hdr, 604 + i * 4, pow_target[i]);
      }
    }
  });

  if (host_signal_header_pinned) {
    q.memcpy(host_signal_header_pinned, hdr, kHeaderBytes);
  }
}

void iter_submit(IntelWorkspace* w, uint64_t seed_lo, void* host_header,
                 void* stream) {
  auto& q = qref(stream);
  const auto& p = w->params;
  const bool profile = take_profile_slot();
  using Clock = std::chrono::steady_clock;
  auto total_start = Clock::now();
  auto stage_start = total_start;
  auto log_stage = [&](const char* name) {
    if (!profile) return;
    q.wait();
    auto now = Clock::now();
    double ms = std::chrono::duration<double, std::milli>(now - stage_start).count();
    std::fprintf(stderr, "akoya-intel-profile seed=%llu stage=%s ms=%.3f\n",
                 static_cast<unsigned long long>(seed_lo), name, ms);
    stage_start = now;
  };

  if (profile) q.wait();
  int64_t a_bytes = static_cast<int64_t>(p.m) * p.k;
  lcg_submit(q, p.A, a_bytes, seed_lo, p.sigma_seed);
  log_stage("lcg_A");
  tensor_hash_submit(q, static_cast<const uint8_t*>(p.A), static_cast<uint32_t>(a_bytes),
                     static_cast<uint8_t*>(p.AHash), static_cast<const uint8_t*>(p.Key),
                     static_cast<uint8_t*>(p.Roots), nullptr);
  log_stage("tensor_hash_A");
  commitment_submit(q, static_cast<const uint8_t*>(p.AHash),
                    static_cast<const uint8_t*>(p.BHash),
                    static_cast<const uint8_t*>(p.Key),
                    static_cast<uint8_t*>(p.CommitA),
                    static_cast<uint8_t*>(p.CommitB));
  log_stage("commitment");
  noise_gen_submit(q, p.r, p.m, p.n, p.k,
                   p.EAL, p.EAL_fp16,
                   p.EAR_R_major, p.EAR_K_major,
                   nullptr, nullptr, nullptr, nullptr,
                   static_cast<const uint8_t*>(p.CommitA), nullptr);
  log_stage("noise_gen_A");

  auto* A = static_cast<const int8_t*>(p.A);
  auto* EAL = static_cast<const int8_t*>(p.EAL);
  auto* EAR = static_cast<const int8_t*>(p.EAR_K_major);
  auto* ApEA = static_cast<int8_t*>(p.ApEA);
  int m = p.m, k = p.k, r = p.r;
  q.parallel_for(sycl::range<1>(static_cast<size_t>(m) * k), [=](sycl::id<1> id) {
    size_t idx = id[0];
    int row = static_cast<int>(idx / k);
    int col = static_cast<int>(idx % k);
    int sum = 0;
    for (int rr = 0; rr < r; ++rr) {
      sum += static_cast<int>(EAL[static_cast<size_t>(row) * r + rr]) *
             static_cast<int>(EAR[static_cast<size_t>(rr) * k + col]);
    }
    ApEA[idx] = static_cast<int8_t>(static_cast<int>(A[idx]) + static_cast<int8_t>(sum));
  });
  log_stage("ApEA");
  transcript_submit(q, w, host_header);
  log_stage("transcript");
  if (profile) {
    auto total_end = Clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();
    std::fprintf(stderr, "akoya-intel-profile seed=%llu stage=total ms=%.3f\n",
                 static_cast<unsigned long long>(seed_lo), total_ms);
  }
}

}  // namespace

extern "C" {

int pearl_capi_abi_version(void) { return 2; }
const char* pearl_capi_build_profile(void) { return "intel-b580"; }
int pearl_capi_supports_sm(int, int) { return 1; }
int pearl_capi_get_host_signal_sync_size(void) { return kSyncBytes; }
int pearl_capi_get_host_signal_header_size(void) { return kHeaderBytes; }

int64_t pearl_capi_get_required_scratchpad_bytes(int64_t matrix_bytes, int) {
  int64_t chunks = (matrix_bytes + 1023) / 1024;
  if (chunks < 1) chunks = 1;
  return chunks * 32 + 4096;
}

int pearl_capi_lcg_int7_fill(void* dst, int64_t n, uint64_t seed_lo,
                             uint64_t seed_hi, void* stream) {
  lcg_submit(qref(stream), dst, n, seed_lo, seed_hi);
  return 0;
}

int pearl_capi_lcg_int7_fill_indirect(void*, int64_t, const void*, uint64_t,
                                      uint64_t, void*) {
  return -1;
}

int pearl_capi_tensor_hash(const uint8_t* data, uint32_t data_size, uint8_t* out,
                           const uint8_t* key, uint32_t, uint32_t, uint32_t,
                           uint32_t, uint8_t* roots, int, void* stream) {
  tensor_hash_submit(qref(stream), data, data_size, out, key, roots, nullptr);
  return 0;
}

int pearl_capi_tensor_hash_leaf_cvs(const uint8_t* data, uint32_t data_size,
                                    uint8_t* out, const uint8_t* key,
                                    uint32_t, uint32_t, uint32_t, uint32_t,
                                    uint8_t* roots, uint8_t* leaf_cvs, int,
                                    void* stream) {
  tensor_hash_submit(qref(stream), data, data_size, out, key, roots, leaf_cvs);
  return 0;
}

int pearl_capi_commitment_hash_from_merkle_roots(const uint8_t* A,
                                                 const uint8_t* B,
                                                 const uint8_t* key,
                                                 uint8_t* CA, uint8_t* CB,
                                                 int, void* stream) {
  commitment_submit(qref(stream), A, B, key, CA, CB);
  return 0;
}

int pearl_capi_noise_gen(int R, int m, int n, int k,
                         void* EAL, void* EAL_fp16,
                         void* EAR_R, void* EAR_K,
                         void* EBL_R, void* EBL_K,
                         void* EBR, void* EBR_fp16,
                         const uint8_t* key_A, const uint8_t* key_B,
                         void* stream) {
  noise_gen_submit(qref(stream), R, m, n, k, EAL, EAL_fp16, EAR_R, EAR_K,
                   EBL_R, EBL_K, EBR, EBR_fp16, key_A, key_B);
  return 0;
}

int pearl_capi_noise_B(const PearlCapiNoiseBParams* p, void* stream) {
  if (!p) return -1;
  auto& q = qref(stream);
  noise_b_submit(q, p);
  if (use_esimd_n16()) {
    pack_b_vnni_submit(q, static_cast<IntelWorkspace*>(p->workspace),
                       static_cast<const int8_t*>(p->BpEB), p->n, p->k);
  }
  return 0;
}

int pearl_capi_bseed_expand_raw_device(const uint8_t* bseed, void* dst,
                                       int64_t n, void* stream) {
  if (!bseed || !dst) return -1;
  bseed_submit(qref(stream), bseed, 0, dst, n);
  return 0;
}

int pearl_capi_bseed_expand_range_raw_device(const uint8_t* bseed,
                                             uint64_t byte_offset, void* dst,
                                             int64_t n, void* stream) {
  if (!bseed || !dst) return -1;
  bseed_submit(qref(stream), bseed, byte_offset, dst, n);
  return 0;
}

int pearl_capi_bseed_expand_and_tensor_hash(const uint8_t* bseed, uint8_t* data,
                                            uint32_t data_size, uint8_t* out,
                                            const uint8_t* key, uint32_t nb,
                                            uint32_t th, uint32_t st,
                                            uint32_t lv, uint8_t* roots,
                                            int device_id, void* stream) {
  (void)nb; (void)th; (void)st; (void)lv; (void)device_id;
  if (!bseed || !data || !out || !key || !roots) return -1;
  auto& q = qref(stream);
  bseed_submit(q, bseed, 0, data, data_size);
  tensor_hash_submit(q, data, data_size, out, key, roots, nullptr);
  return 0;
}

int pearl_capi_bseed_expand_and_tensor_hash_leaf_cvs(
    const uint8_t* bseed, uint8_t* data, uint32_t data_size, uint8_t* out,
    const uint8_t* key, uint32_t nb, uint32_t th, uint32_t st, uint32_t lv,
    uint8_t* roots, uint8_t* leaf_cvs, int device_id, void* stream) {
  (void)nb; (void)th; (void)st; (void)lv; (void)device_id;
  if (!bseed || !data || !out || !key || !roots || !leaf_cvs) return -1;
  auto& q = qref(stream);
  bseed_submit(q, bseed, 0, data, data_size);
  tensor_hash_submit(q, data, data_size, out, key, roots, leaf_cvs);
  return 0;
}

int pearl_capi_workspace_alloc(int32_t m, int32_t n, int32_t k, int32_t r, int, int,
                               void** out_workspace, void* stream) {
  if (!out_workspace) return -1;
  auto& q = qref(stream);
  auto* w = new IntelWorkspace();
  w->d_header = sycl::malloc_device<uint8_t>(kHeaderBytes, q);
  const size_t transcript_words = esimd_transcript_words_for(m, n, k, r);
  const bool needs_esimd_buffers = use_esimd_n16() && transcript_words > 0;
  if (needs_esimd_buffers) {
    w->d_B_vnni =
        sycl::malloc_device<uint32_t>(static_cast<size_t>(n) * k / 4, q);
    w->d_esimd_transcript = sycl::malloc_device<uint32_t>(transcript_words, q);
    w->esimd_transcript_words = transcript_words;
  }
  *out_workspace = w;
  return w->d_header &&
                 (!needs_esimd_buffers ||
                  (w->d_B_vnni && w->d_esimd_transcript &&
                   w->esimd_transcript_words == transcript_words))
             ? 0
             : -2;
}

int pearl_capi_workspace_free(void* workspace, void* stream) {
  auto* w = static_cast<IntelWorkspace*>(workspace);
  if (!w) return 0;
  auto& q = qref(stream);
  if (w->d_esimd_transcript) sycl::free(w->d_esimd_transcript, q);
  if (w->d_B_vnni) sycl::free(w->d_B_vnni, q);
  if (w->d_header) sycl::free(w->d_header, q);
  delete w;
  return 0;
}

int pearl_capi_workspace_install_params(void* workspace,
                                        const PearlCapiWorkspaceParams* p) {
  auto* w = static_cast<IntelWorkspace*>(workspace);
  if (!w || !p) return -1;
  w->params = *p;
  w->installed = true;
  return 0;
}

int pearl_capi_iter(void* workspace, uint64_t seed_lo,
                    void* host_signal_header_pinned, void* stream) {
  auto* w = static_cast<IntelWorkspace*>(workspace);
  if (!w || !w->installed) return -1;
  iter_submit(w, seed_lo, host_signal_header_pinned, stream);
  return 0;
}

int pearl_capi_iter_batch(void* workspace, uint64_t seed_lo_start,
                          void* const* host_signal_header_pinned_batch,
                          int32_t count, void* stream) {
  auto* w = static_cast<IntelWorkspace*>(workspace);
  if (!w || !w->installed || count < 0) return -1;
  for (int32_t i = 0; i < count; ++i) {
    iter_submit(w, seed_lo_start + static_cast<uint64_t>(i),
                host_signal_header_pinned_batch ? host_signal_header_pinned_batch[i] : nullptr,
                stream);
  }
  return 0;
}

int pearl_capi_iter_batch_graph_prepare(void*, void* const*, int32_t, void*) {
  return -1;
}

int pearl_capi_iter_batch_graph_launch(void*, uint64_t, void*) {
  return -1;
}

int pearl_capi_install_B(const PearlCapiInstallBParams* p, void* stream) {
  if (!p) return -1;
  auto& q = qref(stream);
  if (p->expand_bseed) {
    if (!p->bseed) return -2;
    bseed_submit(q, p->bseed, 0, p->B, static_cast<int64_t>(p->n) * p->k);
  }
  tensor_hash_submit(q, static_cast<const uint8_t*>(p->B),
                     static_cast<uint32_t>(static_cast<int64_t>(p->n) * p->k),
                     static_cast<uint8_t*>(p->BHash),
                     static_cast<const uint8_t*>(p->Key),
                     static_cast<uint8_t*>(p->Roots),
                     static_cast<uint8_t*>(p->LeafCvs));
  commitment_submit(q, static_cast<const uint8_t*>(p->AHash),
                    static_cast<const uint8_t*>(p->BHash),
                    static_cast<const uint8_t*>(p->Key),
                    static_cast<uint8_t*>(p->CommitA),
                    static_cast<uint8_t*>(p->CommitB));
  noise_gen_submit(q, p->r, p->m, p->n, p->k,
                   nullptr, nullptr,
                   nullptr, p->EAR_K_major,
                   p->EBL_R_major, p->EBL_K_major,
                   p->EBR, p->EBR_fp16,
                   static_cast<const uint8_t*>(p->CommitA),
                   static_cast<const uint8_t*>(p->CommitB));
  PearlCapiNoiseBParams nb{};
  nb.n = p->n;
  nb.k = p->k;
  nb.r = p->r;
  nb.B = p->B;
  nb.EBL_R_major = p->EBL_R_major;
  nb.EBR = p->EBR;
  nb.EARxBpEB = p->EARxBpEB;
  nb.BpEB = p->BpEB;
  nb.workspace = p->workspace;
  noise_b_submit(q, &nb);
  if (use_esimd_n16()) {
    pack_b_vnni_submit(q, static_cast<IntelWorkspace*>(p->workspace),
                       static_cast<const int8_t*>(p->BpEB), p->n, p->k);
  }
  return 0;
}

int pearl_capi_noisy_gemm(const PearlCapiNoisyGemmParams*, void*) {
  return -1;
}

}  // extern "C"
