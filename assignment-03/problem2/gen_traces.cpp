// Trace generator for Problem 2 (host-only C++ program).
//
// Usage: gen_traces <n_insert> <n_search> <hit_percent> <seed> <mode> <prefix>
//   mode = random : unique random keys in [1, 2^32-1]
//   mode = seq    : keys 1..n_insert (stresses the hash function)
//   mode = hot    : 8 hot buckets receive ~50% of the keys (long chains)
// Writes <prefix>_insert.bin (key,value interleaved, unique keys) and
//        <prefix>_search.bin (keys only, hit_percent of them were inserted).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

static const uint32_t NUM_BUCKETS = 3000;
static uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}

int main(int argc, char** argv) {
  if (argc != 7) {
    fprintf(stderr,
            "usage: %s n_insert n_search hit_percent seed mode prefix\n",
            argv[0]);
    return 1;
  }
  const uint32_t n_ins = std::strtoul(argv[1], nullptr, 10);
  const uint32_t n_srch = std::strtoul(argv[2], nullptr, 10);
  const uint32_t hit_pct = std::strtoul(argv[3], nullptr, 10);
  const uint64_t seed = std::strtoull(argv[4], nullptr, 10);
  const std::string mode = argv[5];
  const std::string prefix = argv[6];

  std::mt19937 rng((uint32_t)seed);
  auto rnd_key = [&]() {
    uint32_t k;
    do {
      k = rng();
    } while (k == 0);
    return k;
  };

  std::vector<uint32_t> keys;
  std::unordered_set<uint32_t> used;
  keys.reserve(n_ins);
  if (mode == "seq") {
    for (uint32_t i = 1; i <= n_ins; i++) {
      keys.push_back(i);
      used.insert(i);
    }
  } else {
    const uint32_t hot[8] = {3, 17, 101, 555, 999, 1500, 2222, 2999};
    while (keys.size() < n_ins) {
      uint32_t k = rnd_key();
      if (mode == "hot" && (rng() & 1)) {
        // rejection sampling until the key lands in a hot bucket
        const uint32_t target = hot[rng() % 8];
        int tries = 0;
        while (hash32(k) % NUM_BUCKETS != target && tries++ < 200000)
          k = rnd_key();
      }
      if (used.insert(k).second)
        keys.push_back(k);
    }
  }

  // insert trace: key,value interleaved. Values are non-zero.
  {
    std::string f = prefix + "_insert.bin";
    FILE* fp = std::fopen(f.c_str(), "wb");
    for (uint32_t k : keys) {
      uint32_t v;
      do {
        v = rng();
      } while (v == 0);
      const uint32_t pair[2] = {k, v};
      std::fwrite(pair, sizeof(uint32_t), 2, fp);
    }
    std::fclose(fp);
  }

  // search trace: hit_pct % existing keys, the rest are absent keys.
  {
    std::vector<uint32_t> q;
    q.reserve(n_srch);
    for (uint32_t i = 0; i < n_srch; i++) {
      if (!keys.empty() && (rng() % 100) < hit_pct) {
        q.push_back(keys[rng() % keys.size()]);
      } else {
        uint32_t k;
        do {
          k = rnd_key();
        } while (used.count(k));
        q.push_back(k);
      }
    }
    std::string f = prefix + "_search.bin";
    FILE* fp = std::fopen(f.c_str(), "wb");
    std::fwrite(q.data(), sizeof(uint32_t), q.size(), fp);
    std::fclose(fp);
  }
  printf("wrote %s_insert.bin (%u pairs) and %s_search.bin (%u keys, %u%% hits)\n",
         prefix.c_str(), n_ins, prefix.c_str(), n_srch, hit_pct);
  return 0;
}
