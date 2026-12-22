#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "Vfrsqrt.h"
#include "verilated.h"
#include "fp32_spec.hpp"

struct ThreadResult {
  uint64_t checked = 0;
  uint64_t failed = 0;
  double max_err_ratio = 0.0;
  uint32_t worst_input_u = 0;
  uint32_t worst_got_u = 0;
  std::map<int64_t, uint64_t> ulp_hist;
  std::vector<fpu_spec::FailureSample> samples;
};

static constexpr size_t MAX_SAMPLES_PER_THREAD = 10;

// 定義域: 0 <= A < 2^127 (A案; A == 0 は 0.0 ガード確認, 0 < A < 2^127 は 2^-20 相対誤差検証)
//   - 正の 0..2^127 未満: 0x00000000 .. 0x7EFFFFFF (254 * 2^23 通り)
//   - 負の exp == 0 (FTZ で実数値 0.0): 0x80000000 .. 0x807FFFFF (1 * 2^23 通り)
//   計 255 * 2^23 = 2,139,095,040 通り
static inline uint32_t index_to_frsqrt_u32(uint64_t k) {
  constexpr uint64_t POS_CNT = 254ULL << 23;
  if (k < POS_CNT) {
    return static_cast<uint32_t>(k);
  }
  return 0x80000000u | static_cast<uint32_t>(k - POS_CNT);
}

// 正確なタイミング契約 (design_memo.md / tb_frsqrt.sv 準拠):
//   - サイクル t の posedge clk で rs1_val (X_t) が入口 FF / 同期 BRAM に取り込まれる
//   - latency == L: サイクル t + (L - 1) の posedge 後で result == f(X_t)
static void run_worker(uint64_t begin_k, uint64_t end_k, int latency, ThreadResult& out) {
  auto ctx = std::make_unique<VerilatedContext>();
  auto dut = std::make_unique<Vfrsqrt>(ctx.get());
  dut->clk = 0;
  dut->rs1_val = 0;
  dut->eval();

  const int depth = latency - 1;
  std::vector<uint32_t> ring(static_cast<size_t>(std::max(1, depth)), 0u);
  int idx = 0;

  auto tick = [&](uint32_t in_val) -> uint32_t {
    dut->rs1_val = in_val;
    dut->clk = 1;
    dut->eval();
    dut->clk = 0;
    dut->eval();
    return dut->result;
  };

  uint64_t cur = begin_k;
  int primed = 0;
  for (int i = 0; i < depth && cur < end_k; ++i) {
    uint32_t in_u = index_to_frsqrt_u32(cur);
    ring[static_cast<size_t>(idx)] = in_u;
    idx = (idx + 1) % depth;
    tick(in_u);
    ++cur;
    ++primed;
  }

  uint64_t local_checked = 0;
  uint64_t local_failed = 0;
  uint64_t zero_ulp_cnt = 0;
  double max_ratio = 0.0;
  uint32_t worst_in = 0;
  uint32_t worst_got = 0;

  auto evaluate = [&](uint32_t a_u, uint32_t res_u) {
    auto chk = fpu_spec::check_frsqrt(a_u, res_u);
    ++local_checked;
    if (chk.err_ratio > max_ratio) {
      max_ratio = chk.err_ratio;
      worst_in = a_u;
      worst_got = res_u;
    }
    if (chk.passed && chk.ulp_err == 0) {
      ++zero_ulp_cnt;
    } else {
      out.ulp_hist[chk.ulp_err]++;
      if (!chk.passed) {
        ++local_failed;
        if (out.samples.size() < MAX_SAMPLES_PER_THREAD) {
          out.samples.push_back({a_u, res_u, chk.ref_rne, chk.ulp_err});
        }
      }
    }
  };

  while (cur < end_k) {
    uint32_t in_u = index_to_frsqrt_u32(cur);
    uint32_t eval_u = (depth == 0) ? in_u : ring[static_cast<size_t>(idx)];
    if (depth > 0) {
      ring[static_cast<size_t>(idx)] = in_u;
      idx = (idx + 1) % depth;
    }
    uint32_t res_u = tick(in_u);
    evaluate(eval_u, res_u);
    ++cur;
  }

  for (int i = 0; i < primed; ++i) {
    uint32_t eval_u = ring[static_cast<size_t>(idx)];
    idx = (idx + 1) % depth;
    uint32_t res_u = tick(0u);
    evaluate(eval_u, res_u);
  }

  out.checked = local_checked;
  out.failed = local_failed;
  out.max_err_ratio = max_ratio;
  out.worst_input_u = worst_in;
  out.worst_got_u = worst_got;
  if (zero_ulp_cnt > 0) {
    out.ulp_hist[0] += zero_ulp_cnt;
  }
}

int main(int argc, char** argv) {
  int latency = 2;
  unsigned int num_threads = std::thread::hardware_concurrency();
  if (num_threads == 0) num_threads = 4;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--latency" && i + 1 < argc) {
      latency = std::atoi(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      num_threads = static_cast<unsigned int>(std::atoi(argv[++i]));
    }
  }
  if (latency < 1) {
    std::fprintf(stderr, "[ERROR] latency must be >= 1\n");
    return 2;
  }
  if (num_threads < 1) num_threads = 1;

  constexpr uint64_t TOTAL = 255ULL << 23;  // 2,139,095,040 通り (0 <= A < 2^127 全数)
  auto t0 = std::chrono::steady_clock::now();

  std::vector<ThreadResult> results(num_threads);
  std::vector<std::thread> threads;
  threads.reserve(num_threads);

  uint64_t chunk = (TOTAL + num_threads - 1) / num_threads;
  for (unsigned int t = 0; t < num_threads; ++t) {
    uint64_t b = t * chunk;
    uint64_t e = std::min(TOTAL, b + chunk);
    if (b >= e) continue;
    threads.emplace_back(run_worker, b, e, latency, std::ref(results[t]));
  }
  for (auto& th : threads) th.join();

  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();

  uint64_t total_checked = 0;
  uint64_t total_failed = 0;
  double max_ratio = 0.0;
  uint32_t worst_in = 0;
  uint32_t worst_got = 0;
  std::map<int64_t, uint64_t> hist;
  std::vector<fpu_spec::FailureSample> failures;

  for (const auto& r : results) {
    total_checked += r.checked;
    total_failed += r.failed;
    if (r.max_err_ratio > max_ratio) {
      max_ratio = r.max_err_ratio;
      worst_in = r.worst_input_u;
      worst_got = r.worst_got_u;
    }
    for (const auto& kv : r.ulp_hist) hist[kv.first] += kv.second;
    for (const auto& s : r.samples) {
      if (failures.size() < 20) failures.push_back(s);
    }
  }

  std::printf("=== FRSQRT 全数検証レポート (Verilator / float_spec.pdf 準拠独自基準 / A案) ===\n");
  std::printf("  設定            : latency=%d, threads=%u, elapsed=%.2f s (%.2f Mvec/s)\n",
              latency, num_threads, sec, (total_checked / 1e6) / std::max(sec, 1e-9));
  std::printf("  検査数          : %llu / %llu (0 <= A < 2^127 全数)\n",
              static_cast<unsigned long long>(total_checked),
              static_cast<unsigned long long>(TOTAL));
  std::printf("  PASS / FAIL     : %llu / %llu\n",
              static_cast<unsigned long long>(total_checked - total_failed),
              static_cast<unsigned long long>(total_failed));
  std::printf("  最大誤差比      : %.6e (abs_err / spec_bound; < 1.0 が合格, worst_in=0x%08x -> got=0x%08x)\n",
              max_ratio, worst_in, worst_got);
  std::printf("  ULP 差分布 (vs RNE 参照値):\n");
  for (const auto& kv : hist) {
    double pct = 100.0 * static_cast<double>(kv.second) / static_cast<double>(total_checked);
    std::printf("    %+4lld ulp : %12llu (%6.2f%%)\n",
                static_cast<long long>(kv.first),
                static_cast<unsigned long long>(kv.second),
                pct);
  }
  if (!failures.empty()) {
    std::printf("  失敗詳細 (先頭 %zu 件):\n", failures.size());
    for (const auto& f : failures) {
      std::printf("    frsqrt(0x%08x) -> got=0x%08x (ref_rne=0x%08x, ulp=%+lld)\n",
                  f.input_u, f.got_u, f.ref_u, static_cast<long long>(f.ulp_err));
    }
  }
  bool pass = (total_failed == 0 && total_checked == TOTAL);
  std::printf("  総合判定        : %s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
