#!/usr/bin/env python3
"""fdiv BRAM 逆数線形近似 (1024 x 36bit = Artix-7 RAMB36E1 x 1) + 24x24 乗算 モデル＆LUT 最適化・全数検証.

アドレス構成 (10bit = rs2_val[22:13]):
  addr = f_B[22:13]  (1024 区間, 区間幅 h = 2^-10)
  dx   = f_B[12:0]   (13 bit unsigned, 重み 2^-23)
  m_B  = 1 + f_B * 2^-23 in [1, 2)

近似対象関数:
  g(m_B) = 2 / m_B in (1, 2],  y(m_B) = g(m_B) - 1 = 2/m_B - 1 in (0, 1]
  傾き g'(m_B) = -2 / m_B^2 in [-2.0, -0.5] (負勾配 → 減算、|a| < 2.0 のため Q1.(W_a-1) 表現)

ハードウェア演算式:
  Stage 1 (DSP48E1 x 1, 符号なし):
    b: W_b bit unsigned (Q0.W_b, 重み 2^-W_b)
    a: W_a bit unsigned (Q1.(W_a-1), 重み 2^-(W_a-1)), W_b + W_a == 36
    dx = f_B[12:0]: 13 bit unsigned (重み 2^-23)
    s_b       = (W_a + 22) - W_b
    shift_out = W_a - 1
    P_inv     = (b << s_b) + round_bias - (a * dx)   (全 2^23 点で P_inv >= 0 かつ frac_inv <= 0x7fffff を保証)
    frac_inv  = P_inv >> shift_out                   (23 bit unsigned)

  Stage 2 (DSP48E1 x 2, 24x24 符号なし乗算):
    m_A      = {1'b1, f_A}       (24 bit)
    inv_B    = {1'b1, frac_inv}  (24 bit)
    prod_mul = m_A * inv_B       (48 bit, 値域 2 * m_A / m_B in [1, 4))

  Stage 3 (2択 Mux 切り捨て出力 + FTZ境界クランプ):
    prod_mul[47] == 1 -> exp = e_A - e_B + 127, frac = prod_mul[46:24] (e_A == 0 または exp <= 0 で 0)
    prod_mul[47] == 0 -> exp = e_A - e_B + 126, frac = prod_mul[45:23]
      (e_A == 0 または exp < 0 で 0; exp == 0 は |A/B| > 0.5*2^-126 のため最小正規化数 {s, 8'd1, 23'd0} へ丸め)

全 2^23 = 8,388,608 通りの f_B に対して厳密な最悪誤差上界を評価し、
float_spec.pdf 基準 |R - A/B| < max(|A/B|*2^-20, 2^-126) を数学的＋実乗算で検証する。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np

# test/ を sys.path に追加 (spec_checker クロスチェック用)
TEST_DIR = Path(__file__).resolve().parents[2]
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from ref.spec_checker import check_fdiv  # noqa: E402


ADDR_BITS = 10
NUM_ENTRIES = 1 << ADDR_BITS  # 1024
DX_BITS = 23 - ADDR_BITS      # 13
DX_COUNT = 1 << DX_BITS       # 8192
FRAC_MAX = (1 << 23) - 1


@dataclass
class LutConfig:
    name: str
    w_b: int
    w_a: int
    round_bias: int         # P_inv への固定バイアス (例: 1 << (shift_out - 1))
    trunc_comp: bool        # True: Stage 3 切り捨て [-2^-23, 0] を補償して fdiv 最悪誤差を最小化

    @property
    def s_b(self) -> int:
        return (self.w_a + 22) - self.w_b

    @property
    def shift_out(self) -> int:
        return self.w_a - 1

    @property
    def total_bits(self) -> int:
        return self.w_b + self.w_a

    @property
    def p_bits(self) -> int:
        return self.w_b + self.s_b  # = w_a + 22


@dataclass
class EvalResult:
    cfg: LutConfig
    b_table: np.ndarray        # uint32[1024]
    a_table: np.ndarray        # uint32[1024]
    # 逆数近似単体 (g_hat vs 2/m_B)
    max_inv_rel_err: float
    min_inv_rel_err: float     # 符号付き最小相対誤差
    max_inv_pos_err: float     # 符号付き最大相対誤差
    # fdiv 全体 (任意の m_A in [1, 2) + Stage 3 切り捨て込みの数学的最悪上界)
    max_fdiv_rel_bound: float
    max_fdiv_spec_ratio: float  # max_fdiv_rel_bound / 2^-20 (< 1.0 で全 (A, B) に対し厳密合格保証)
    # 境界エラーカウンタ
    underflows: int            # P_inv < 0 (ボロー発生件数)
    overflows: int             # frac_inv > 0x7fffff 件数
    spec_failures: int         # 最悪上界が >= 2^-20 となる f_B 件数
    worst_addr: int
    worst_dx: int
    worst_inv_frac: int
    # 実乗算モンテカルロ (vs RNE)
    mc_max_spec_ratio: float = 0.0
    mc_max_abs_ulp: int = 0
    mc_ulp_hist: dict[int, int] | None = None


def _fdiv_worst_rel_err_vec(delta_inv: np.ndarray) -> np.ndarray:
    """各 f_B の逆数相対誤差 delta_inv に対し、全 m_A in [1, 2) + 切り捨てでの最悪相対誤差上界を返す.

    ハードウェアの積 P_mul = m_A * g_hat = 2 * (m_A/m_B) * (1 + delta_inv).
    Stage 3 の切り捨て誤差は (-ulp, 0] で、相対値では (-2^-23 * (1 + delta_inv), 0].
    よって相対誤差 (R - A/B)/(A/B) は区間 (delta_inv - 2^-23*(1 + delta_inv), delta_inv] に必ず収まる。
    """
    hi = np.abs(delta_inv)
    lo = np.abs(delta_inv - (2.0**-23) * (1.0 + delta_inv))
    return np.maximum(hi, lo)


def optimize_and_evaluate(cfg: LutConfig) -> EvalResult:
    """1024 区間すべてを最適化し、全 2^23 通りの f_B に対して最悪誤差上界を厳密集計する."""
    assert cfg.total_bits == 36, f"Total width must be 36, got {cfg.total_bits}"
    assert cfg.s_b >= 0

    dx = np.arange(DX_COUNT, dtype=np.int64)
    b_max = (1 << cfg.w_b) - 1
    a_max = (1 << cfg.w_a) - 1
    s_b = cfg.s_b
    shift_out = cfg.shift_out
    bias = cfg.round_bias

    b_table = np.zeros(NUM_ENTRIES, dtype=np.uint32)
    a_table = np.zeros(NUM_ENTRIES, dtype=np.uint32)

    scale_b = float(1 << cfg.w_b)
    scale_a = float(1 << (cfg.w_a - 1))  # Q1.(W_a-1)

    max_inv_rel_err = 0.0
    min_inv_rel_err = float("inf")
    max_inv_pos_err = float("-inf")
    max_fdiv_rel_bound = 0.0
    underflows = 0
    overflows = 0
    spec_failures = 0
    worst_addr = 0
    worst_dx = 0
    worst_inv_frac = 0

    # 切り捨て補償モードでは delta_inv の目標中心を +0.5 * 2^-23 = +2^-24 にシフトする
    target_rel_shift = (2.0**-24) if cfg.trunc_comp else 0.0

    for addr in range(NUM_ENTRIES):
        f_all = (addr << DX_BITS) | dx
        m_b = 1.0 + f_all.astype(np.float64) * (2.0**-23)
        g_true = 2.0 / m_b                       # in (1, 2]
        g_target = g_true * (1.0 + target_rel_shift)
        y_target = g_target - 1.0                # 目標小数部

        # 連続ミニマックス初期値: 両端の割線傾き (正の大きさ) + 中央シフト切片
        dx_span = (DX_COUNT - 1) * (2.0**-23)
        a_cont = (y_target[0] - y_target[-1]) / dx_span  # 正値 in [0.5, 2.0)
        resid = y_target + a_cont * (dx * (2.0**-23))
        b_cont = 0.5 * (float(resid.min()) + float(resid.max()))

        # 切り捨て (>> shift_out) の平均 -0.5 LSB と固定バイアス bias を相殺する初期中心
        # P = (b << s_b) + bias - a*dx, frac = floor(P / 2^shift_out)
        # 期待値: b/2^w_b + (bias - 0.5*2^shift_out)/2^(w_a+22) - a*dx/2^(w_a+22)
        b_shift_corr = (0.5 * (1 << shift_out) - bias) * (2.0 ** -(cfg.w_a + 22))
        a0 = int(np.clip(round(a_cont * scale_a), 0, a_max))
        b0 = int(np.clip(round((b_cont + b_shift_corr) * scale_b), 0, b_max))

        # 近傍探索: (max_fdiv_rel_bound, mean_sq_err) の辞書順最小
        # 制約: 全 dx で P_inv >= 0 (ボロー 0 件) かつ frac_inv <= FRAC_MAX (オーバーフロー 0 件)
        best_key = (float("inf"), float("inf"))
        best_b, best_a = b0, a0
        found_valid = False

        a_lo = max(0, a0 - 3)
        a_hi = min(a_max, a0 + 3)
        b_lo = max(0, b0 - 6)
        b_hi = min(b_max, b0 + 6)

        for a_cand in range(a_lo, a_hi + 1):
            adx = a_cand * dx  # int64[8192], 単調増加
            adx_max = int(adx[-1])
            for b_cand in range(b_lo, b_hi + 1):
                base = (b_cand << s_b) + bias
                # 下端ボローチェック (dx = 8191 が最小)
                if base - adx_max < 0:
                    continue
                # 上端オーバーフローチェック (dx = 0 が最大)
                if (base >> shift_out) > FRAC_MAX:
                    continue

                p_cand = base - adx
                frac_got = p_cand >> shift_out
                g_got = 1.0 + frac_got.astype(np.float64) * (2.0**-23)
                delta = (g_got - g_true) / g_true

                if cfg.trunc_comp:
                    worst_vec = _fdiv_worst_rel_err_vec(delta)
                    peak = float(np.max(worst_vec))
                    # 2次指標: 理想中心 (+2^-24) からの二乗誤差
                    diff_c = delta - target_rel_shift
                    mse = float(np.dot(diff_c, diff_c))
                else:
                    peak = float(np.max(np.abs(delta)))
                    mse = float(np.dot(delta, delta))

                key = (peak, mse)
                if key < best_key:
                    best_key = key
                    best_b, best_a = b_cand, a_cand
                    found_valid = True

        assert found_valid, f"No valid (b, a) found at addr={addr} (b0={b0}, a0={a0})"
        b_table[addr] = best_b
        a_table[addr] = best_a

        # 最終評価 (この区間の全 8192 点)
        p_all = (int(best_b) << s_b) + bias - int(best_a) * dx
        underflows += int(np.sum(p_all < 0))
        frac_got = p_all >> shift_out
        overflows += int(np.sum(frac_got > FRAC_MAX))

        g_got = 1.0 + (frac_got & FRAC_MAX).astype(np.float64) * (2.0**-23)
        delta = (g_got - g_true) / g_true

        d_min = float(np.min(delta))
        d_max = float(np.max(delta))
        if d_min < min_inv_rel_err:
            min_inv_rel_err = d_min
        if d_max > max_inv_pos_err:
            max_inv_pos_err = d_max
        d_abs = float(np.max(np.abs(delta)))
        if d_abs > max_inv_rel_err:
            max_inv_rel_err = d_abs

        fdiv_worst = _fdiv_worst_rel_err_vec(delta)
        idx_w = int(np.argmax(fdiv_worst))
        local_w = float(fdiv_worst[idx_w])
        if local_w > max_fdiv_rel_bound:
            max_fdiv_rel_bound = local_w
            worst_addr = addr
            worst_dx = idx_w
            worst_inv_frac = int(frac_got[idx_w])

        spec_failures += int(np.sum(fdiv_worst >= (2.0**-20)))

    return EvalResult(
        cfg=cfg,
        b_table=b_table,
        a_table=a_table,
        max_inv_rel_err=max_inv_rel_err,
        min_inv_rel_err=min_inv_rel_err,
        max_inv_pos_err=max_inv_pos_err,
        max_fdiv_rel_bound=max_fdiv_rel_bound,
        max_fdiv_spec_ratio=max_fdiv_rel_bound * (2.0**20),
        underflows=underflows,
        overflows=overflows,
        spec_failures=spec_failures,
        worst_addr=worst_addr,
        worst_dx=worst_dx,
        worst_inv_frac=worst_inv_frac,
    )


def fdiv_hw_model(a_u: int, b_u: int, res: EvalResult) -> int:
    """3-cycle RTL とビット完全一致するハードウェアモデル."""
    cfg = res.cfg
    s_a = (a_u >> 31) & 1
    e_a = (a_u >> 23) & 0xFF
    f_a = a_u & 0x7FFFFF

    s_b = (b_u >> 31) & 1
    e_b = (b_u >> 23) & 0xFF
    f_b = b_u & 0x7FFFFF

    # Cycle 0: BRAM read
    addr = (f_b >> DX_BITS) & 0x3FF
    dx = f_b & 0x1FFF
    b_val = int(res.b_table[addr])
    a_val = int(res.a_table[addr])

    # Stage 1: DSP linear approx + exponent/sign/zero
    p_inv = (b_val << cfg.s_b) + cfg.round_bias - (a_val * dx)
    assert p_inv >= 0, f"Underflow p_inv={p_inv} at b_u={b_u:#010x}"
    frac_inv = p_inv >> cfg.shift_out
    assert frac_inv <= FRAC_MAX, f"Overflow frac_inv={frac_inv:#x} at b_u={b_u:#010x}"

    s_out = s_a ^ s_b
    is_zero = (e_a == 0)
    exp0 = e_a - e_b + 126
    exp1 = e_a - e_b + 127

    # Stage 2: 24x24 mul
    m_a = (1 << 23) | f_a
    inv_b = (1 << 23) | frac_inv
    prod_mul = m_a * inv_b  # 48 bit

    # Stage 3: 2-way mux normalize & truncate + FTZ boundary clamp
    if (prod_mul >> 47) & 1:
        if is_zero or exp1 <= 0:
            return 0x00000000
        return (s_out << 31) | ((exp1 & 0xFF) << 23) | ((prod_mul >> 24) & 0x7FFFFF)
    else:
        if is_zero or exp0 < 0:
            return 0x00000000
        if exp0 == 0:
            # e_A - e_B == -126 かつ prod[47]==0: 真の商は常に > 0.5 * 2^-126 (かつ近似負誤差で >= 2^-126 もあり得る)
            # 0.0 を返すと |A/B| >= 2^-126 で厳密不等号 < 2^-126 に違反するため、最小正規化数 ±2^-126 を返す
            return (s_out << 31) | (1 << 23)
        return (s_out << 31) | ((exp0 & 0xFF) << 23) | ((prod_mul >> 23) & 0x7FFFFF)


def run_monte_carlo(res: EvalResult, n_samples: int = 200_000, seed: int = 2026) -> None:
    """ランダム (m_A, m_B) 20万組の実 24x24 乗算＋切り捨てを実行し、vs RNE の ULP 分布を集計する."""
    rng = np.random.default_rng(seed)
    f_a = rng.integers(0, 1 << 23, size=n_samples, dtype=np.int64)
    f_b = rng.integers(0, 1 << 23, size=n_samples, dtype=np.int64)

    cfg = res.cfg
    addr = f_b >> DX_BITS
    dx = f_b & 0x1FFF
    b_v = res.b_table[addr].astype(np.int64)
    a_v = res.a_table[addr].astype(np.int64)
    p_inv = (b_v << cfg.s_b) + cfg.round_bias - a_v * dx
    frac_inv = p_inv >> cfg.shift_out

    m_a = (1 << 23) | f_a
    inv_b = (1 << 23) | frac_inv
    prod = m_a * inv_b  # uint64/int64 (max < 2^48)

    hi_bit = (prod >> 47) & 1
    e_out = np.where(hi_bit == 1, 127, 126)
    f_out = np.where(hi_bit == 1, (prod >> 24) & 0x7FFFFF, (prod >> 23) & 0x7FFFFF)
    got_u32 = (e_out << 23) | f_out

    # 真値 (float64 の 53bit 精度で m_A / m_B を計算)
    val_a = 1.0 + f_a.astype(np.float64) * (2.0**-23)
    val_b = 1.0 + f_b.astype(np.float64) * (2.0**-23)
    exact = val_a / val_b
    got_f64 = got_u32.astype(np.uint32).view(np.float32).astype(np.float64)
    spec_ratio = np.abs(got_f64 - exact) / (exact * (2.0**-20))

    rne_u32 = exact.astype(np.float32).view(np.uint32).astype(np.int64)
    ulp_d = got_u32 - rne_u32

    vals, cnts = np.unique(ulp_d, return_counts=True)
    res.mc_max_spec_ratio = float(np.max(spec_ratio))
    res.mc_max_abs_ulp = int(np.max(np.abs(ulp_d)))
    res.mc_ulp_hist = {int(v): int(c) for v, c in zip(vals.tolist(), cnts.tolist())}


def crosscheck_exact(res: EvalResult) -> None:
    """最悪 f_B・§5.1 コーナー・FTZ 境界・1.0 除算・ゼロ入力を spec_checker.check_fdiv (Fraction 厳密判定) で検証."""
    worst_fb = (res.worst_addr << DX_BITS) | res.worst_dx
    key_fbs = [
        worst_fb,
        0,                  # m_B = 1.0 (2/m_B = 2.0 境界)
        1,
        8191,               # 区間 0 上端
        8192,               # 区間 1 下端
        0x400000,           # m_B = 1.5
        0x7FFFFE,
        0x7FFFFF,           # m_B = 2 - 2^-23 (下端ボロー境界)
    ]
    key_fas = [
        0,                  # m_A = 1.0
        1,
        worst_fb,           # m_A == m_B (商 = 1.0 境界)
        max(0, worst_fb - 1),
        min(FRAC_MAX, worst_fb + 1),
        0x400000,
        0x7FFFFE,
        0x7FFFFF,           # m_A = 2 - 2^-23
    ]

    # 1. 最悪仮数・端点ペア × 代表指数（§5.1 領域 e=253 を含む）
    exp_pairs = [
        (127, 127),  # 通常 (商 ~ 1)
        (253, 253),  # Fpu.pdf §5.1 既知バグ領域 (B in [2^126, 2^127), A/B ~ 1)
        (254, 253),  # B in [2^126, 2^127), A/B ~ 2
        (1,   1),    # 最小正規化数同士 (A/B ~ 1)
        (1,   2),    # FTZ 境界近傍 (商 ~ 0.5 -> 2^-127 or 2^-126)
        (2,   1),    # A/B ~ 2
        (127, 253),  # FTZ 境界: e_A - e_B = -126 (exp1=1, exp0=0)
        (126, 253),  # FTZ 境界: e_A - e_B = -127 (exp1=0, exp0=-1)
        (125, 253),  # FTZ 境界: e_A - e_B = -128 (exp1=-1, exp0=-2)
        (128, 253),  # e_A - e_B = -125 (exp1=2, exp0=1)
        (1,   127),  # FTZ 境界: e_A - e_B = -126
        (1,   128),  # FTZ 境界: e_A - e_B = -127
        (253, 127),  # 最大近傍結果 (e_out = 253)
        (0,   127),  # A = 0.0
        (0,   253),  # A = 0.0, B = 2^126
    ]

    for fb in key_fbs:
        for fa in key_fas:
            for ea, eb in exp_pairs:
                for sa, sb in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    a_u = (sa << 31) | (ea << 23) | fa
                    b_u = (sb << 31) | (eb << 23) | fb
                    got = fdiv_hw_model(a_u, b_u, res)
                    chk = check_fdiv(a_u, b_u, got)
                    assert chk.passed, (
                        f"Exact check_fdiv FAILED ({res.cfg.name}): "
                        f"A=0x{a_u:08x} B=0x{b_u:08x} got=0x{got:08x} ({chk.reason})"
                    )

    # 2. 全 1024 区間の両端・中央をスポットチェック (A/B = 1.0 境界 & 1.0/B)
    for addr in range(0, NUM_ENTRIES, 4):
        for dx_v in (0, DX_COUNT // 2, DX_COUNT - 1):
            fb = (addr << DX_BITS) | dx_v
            for fa in (0, fb, FRAC_MAX):
                a_u = (127 << 23) | fa
                b_u = (127 << 23) | fb
                got = fdiv_hw_model(a_u, b_u, res)
                chk = check_fdiv(a_u, b_u, got)
                assert chk.passed, f"Spot check FAILED: A=0x{a_u:08x} B=0x{b_u:08x} ({chk.reason})"


def format_report(res: EvalResult) -> str:
    cfg = res.cfg
    lines = [
        f"--- {cfg.name} (W_b={cfg.w_b}, W_a={cfg.w_a}, s_b={cfg.s_b}, shift_out={cfg.shift_out}, bias={cfg.round_bias:#x}, tcomp={cfg.trunc_comp}) ---",
        f"  全数検査 (全 f_B)         : {NUM_ENTRIES * DX_COUNT:,} 通り",
        f"  ボロー(P<0) / 溢れ 件数   : {res.underflows} / {res.overflows}",
        f"  仕様違反 (上界>=2^-20)    : {res.spec_failures}",
        f"  逆数単体 相対誤差範囲     : [{res.min_inv_rel_err * (2**23):+.3f}, {res.max_inv_pos_err * (2**23):+.3f}] x 2^-23 (最大絶対 {res.max_inv_rel_err * (2**23):.3f} x 2^-23)",
        f"  fdiv 全ペア最悪相対誤差上界: {res.max_fdiv_rel_bound:.6e} (≈ {res.max_fdiv_rel_bound * (2**23):.3f} x 2^-23)",
        f"  fdiv 最悪誤差比 (数学上界) : {res.max_fdiv_spec_ratio:.6f} (< 1.0 で全 (A,B) 厳密合格保証)",
        f"  最悪 f_B 点               : addr={res.worst_addr}, dx={res.worst_dx} (f_B=0x{(res.worst_addr<<DX_BITS)|res.worst_dx:06x})",
    ]
    if res.mc_ulp_hist is not None:
        total = sum(res.mc_ulp_hist.values())
        lines.append(f"  実乗算 MC ({total:,}件)     : max_spec_ratio={res.mc_max_spec_ratio:.6f}, max_|ULP|={res.mc_max_abs_ulp} ulp")
        lines.append("  実乗算 ULP 差分布 (vs RNE):")
        for k in sorted(res.mc_ulp_hist.keys()):
            cnt = res.mc_ulp_hist[k]
            lines.append(f"    {k:+3d} ulp : {cnt:8,d} ({100.0 * cnt / total:6.2f}%)")
    return "\n".join(lines)


def emit_sv_initial(res: EvalResult, per_line: int = 4) -> str:
    """fdiv.sv 内にそのまま貼れる initial ブロック文字列を生成する."""
    cfg = res.cfg
    p_hi = cfg.p_bits - 1
    lo_b = cfg.shift_out
    lines = [
        f"// Auto-generated by test/ref/models/fdiv_lut.py ({cfg.name})",
        f"// Format: rom[addr] = {{ b[{cfg.w_b-1}:0] (Q0.{cfg.w_b}), a[{cfg.w_a-1}:0] (Q1.{cfg.w_a-1}) }} = 36bit",
        "// Addr  : rs2_val[22:13] = f_B[22:13], dx = rs2_val[12:0] = f_B[12:0]",
        f"// Formula: P_inv = {{b, {cfg.s_b}'h{cfg.round_bias:x}}} - (a * dx); frac_inv = P_inv[{p_hi}:{lo_b}];",
        "initial begin",
    ]
    mask_a = (1 << cfg.w_a) - 1
    for base in range(0, NUM_ENTRIES, per_line):
        items = []
        for i in range(base, min(base + per_line, NUM_ENTRIES)):
            word = (int(res.b_table[i]) << cfg.w_a) | (int(res.a_table[i]) & mask_a)
            items.append(f"rom[{i:4d}] = 36'h{word:09x};")
        lines.append("  " + " ".join(items))
    lines.append("end")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="fdiv BRAM 逆数線形近似 LUT 最適化＆全数検証")
    parser.add_argument(
        "--emit-sv",
        type=Path,
        default=None,
        help="最良構成の SV initial ブロックを指定パスに出力する (例: test/work/fdiv_rom_init.svh)",
    )
    parser.add_argument(
        "--config",
        choices=["compare", "b23_a13", "b23_a13_tcomp", "b24_a12", "b24_a12_tcomp", "b22_a14_tcomp"],
        default="compare",
        help="評価する構成 (既定: compare で全候補比較)",
    )
    args = parser.parse_args()

    candidates = {
        "b23_a13":       LutConfig("b23_a13 (bias=12'h800, 対称)",      w_b=23, w_a=13, round_bias=1 << 11, trunc_comp=False),
        "b23_a13_tcomp": LutConfig("b23_a13 (bias=12'h800, 切捨補償)",  w_b=23, w_a=13, round_bias=1 << 11, trunc_comp=True),
        "b24_a12":       LutConfig("b24_a12 (bias=10'h200, 対称)",      w_b=24, w_a=12, round_bias=1 << 9,  trunc_comp=False),
        "b24_a12_tcomp": LutConfig("b24_a12 (bias=10'h200, 切捨補償)",  w_b=24, w_a=12, round_bias=1 << 9,  trunc_comp=True),
        "b22_a14_tcomp": LutConfig("b22_a14 (bias=14'h1000, 切捨補償)", w_b=22, w_a=14, round_bias=1 << 12, trunc_comp=True),
    }

    keys = list(candidates.keys()) if args.config == "compare" else [args.config]
    results: list[EvalResult] = []
    for k in keys:
        t0 = time.perf_counter()
        res = optimize_and_evaluate(candidates[k])
        run_monte_carlo(res)
        crosscheck_exact(res)
        dt = time.perf_counter() - t0
        print(format_report(res))
        print(f"  (計算＋厳密クロスチェック時間: {dt:.2f} s)\n")
        results.append(res)

    best = min(
        results,
        key=lambda r: (r.spec_failures, r.underflows, r.overflows, r.max_fdiv_spec_ratio, r.mc_max_abs_ulp),
    )
    print(
        f"=== 最良構成: {best.cfg.name} "
        f"(数学的最悪誤差比={best.max_fdiv_spec_ratio:.6f}, MC max_ulp=±{best.mc_max_abs_ulp}) ==="
    )

    if args.emit_sv is not None:
        args.emit_sv.parent.mkdir(parents=True, exist_ok=True)
        args.emit_sv.write_text(emit_sv_initial(best), encoding="utf-8")
        print(f"[emit] SV initial block -> {args.emit_sv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
