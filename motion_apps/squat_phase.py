"""
squat_phase.py
---------------------------------------------------------------
スクワットの反復（rep）検出・位相分け・位相別統計をまとめたモジュール。
pages/squat.py から読み込んで使う。

位相の決め方（骨盤の高さ pelvis_ty を平滑化して使う）
  1) 立位〜最下点の範囲の 50% より深く沈んだ区間 = 1回の反復
  2) 立位から 5% 沈んだ時点 = 下降開始、5% 以内に戻った時点 = 上昇完了
  3) その反復の最下点から 5% 以内 = Bottom
しきい値は PHASE_PARAMS で調整できる。

可動量・代償の定義
  - 立位ベースライン : Standing フレームの平均
  - 関節の可動量     : 試技中のピーク − 立位ベースライン
  - 体幹・骨盤の代償 : 立位ベースラインからの最大偏位（絶対値）
"""

import numpy as np
import pandas as pd

FS = 60  # サンプリング周波数（Hz）

PHASE_ORDER = ("Standing", "Descending", "Bottom", "Ascending")
STATIC_PHASES = ("Standing", "Bottom")

JOINT_VARS = [
    "hip_flexion_r", "hip_flexion_l",
    "knee_angle_r", "knee_angle_l",
    "ankle_angle_r", "ankle_angle_l",
]
COMPENSATION_VARS = [
    "pelvis_tilt", "pelvis_list", "pelvis_rotation",
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
]

PHASE_PARAMS = {
    "smooth_window": 5,      # 移動平均の窓（フレーム）
    "stand_percentile": 95,  # 立位の高さ = 骨盤の高さの上位パーセンタイル
    "rep_depth": 0.50,       # 範囲のこの割合より深い区間を1回の反復とみなす
    "move_margin": 0.05,     # 立位からこの割合沈んだら下降開始／戻ったら上昇完了
    "bottom_margin": 0.05,   # 最下点からこの割合以内を Bottom とする
    "min_rep_s": 0.20,       # これより短い深い区間はノイズとして無視（秒）
    "merge_gap_s": 0.20,     # これより短い切れ目で分かれた深い区間は1回にまとめる（秒）
    "min_range_m": 0.03,     # 骨盤の上下動がこれ未満なら反復なし（m）
}


# ===============================================================
# 反復・位相の検出
# ===============================================================
def _runs(mask):
    """True が続く区間を (start, end) のリストで返す（end を含む）。"""
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def detect_squat_phases(pelvis_ty, fs=FS, params=None):
    """骨盤の高さから反復と位相を検出する。

    Returns
    -------
    phases : list[str]       フレームごとの位相
    rep_ids : list[int]      フレームごとの反復番号（反復外は 0）
    reps : list[dict]        反復ごとのイベント（フレーム番号）
                             rep, descent_start, bottom_start, bottom, bottom_end, ascent_end
    signal_smooth : Series   平滑化した骨盤の高さ（元と同じ index）
    info : dict              low, stand_level, range, params
    """
    p = dict(PHASE_PARAMS, **(params or {}))
    sig = pd.Series(pelvis_ty).astype(float).reset_index(drop=True)
    s = sig.rolling(window=p["smooth_window"], center=True).mean().bfill().ffill()
    n = len(s)
    v = s.to_numpy()

    stand = float(np.nanpercentile(v, p["stand_percentile"]))
    low = float(np.nanmin(v))
    rng = stand - low

    phases = ["Standing"] * n
    rep_ids = [0] * n
    reps = []
    info = {"low": low, "stand_level": stand, "range": rng, "params": p}

    if n == 0 or not np.isfinite(rng) or rng < p["min_range_m"]:
        return phases, rep_ids, reps, s, info

    # 1) 深い区間 = 反復候補
    deep = _runs(v < stand - p["rep_depth"] * rng)
    merged = []
    for a, b in deep:
        if merged and (a - merged[-1][1] - 1) < p["merge_gap_s"] * fs:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    deep = [(a, b) for a, b in merged if (b - a + 1) >= p["min_rep_s"] * fs]

    move_level = stand - p["move_margin"] * rng
    prev_end = -1
    for k, (a, b) in enumerate(deep):
        next_start = deep[k + 1][0] if k + 1 < len(deep) else n
        bottom = a + int(np.argmin(v[a:b + 1]))

        # 2) 下降開始・上昇完了
        ds = a
        while ds - 1 > prev_end and v[ds - 1] < move_level:
            ds -= 1
        ae = b
        while ae + 1 < next_start and v[ae + 1] < move_level:
            ae += 1

        # 3) 最下点付近 = Bottom（最下点を含む連続区間）
        bottom_level = v[bottom] + p["bottom_margin"] * rng
        bs = bottom
        while bs - 1 >= ds and v[bs - 1] <= bottom_level:
            bs -= 1
        be = bottom
        while be + 1 <= ae and v[be + 1] <= bottom_level:
            be += 1

        rep_no = len(reps) + 1
        for i in range(ds, ae + 1):
            rep_ids[i] = rep_no
            phases[i] = "Descending" if i < bs else ("Bottom" if i <= be else "Ascending")

        reps.append({
            "rep": rep_no, "descent_start": ds, "bottom_start": bs,
            "bottom": bottom, "bottom_end": be, "ascent_end": ae,
        })
        prev_end = ae

    return phases, rep_ids, reps, s, info


# ===============================================================
# 位相別の統計
# ===============================================================
STAT_COLS = ["Mean", "Std", "Min", "Max", "Start", "End", "ROM", "PeakVel"]


def _segment_stats(x, fs):
    x = pd.Series(x).astype(float).dropna()
    if len(x) == 0:
        return {c: np.nan for c in STAT_COLS}
    vel = x.diff().abs().max() * fs if len(x) > 1 else np.nan
    return {
        "Mean": x.mean(), "Std": x.std() if len(x) > 1 else 0.0,
        "Min": x.min(), "Max": x.max(),
        "Start": x.iloc[0], "End": x.iloc[-1],
        "ROM": x.max() - x.min(), "PeakVel": vel,
    }


def compute_rep_phase_stats(df_phase, numeric_columns, fs=FS):
    """反復 × 位相 × 変数 ごとの統計（長い形式）。
    Standing は全立位フレームをまとめて1つ（Rep = 0）、
    Descending / Bottom / Ascending は反復ごとに1つずつ。"""
    rows = []
    groups = [(0, "Standing", df_phase[df_phase["Phase"] == "Standing"])]
    rep_col = df_phase["Rep"] if "Rep" in df_phase.columns else pd.Series(0, index=df_phase.index)
    for rep in sorted(r for r in rep_col.unique() if r > 0):
        d_rep = df_phase[rep_col == rep]
        for phase in ("Descending", "Bottom", "Ascending"):
            groups.append((int(rep), phase, d_rep[d_rep["Phase"] == phase]))

    for rep, phase, seg in groups:
        if len(seg) == 0:
            continue
        for var in numeric_columns:
            if var not in seg.columns:
                continue
            row = {"Rep": rep, "Phase": phase, "Variable": var,
                   "N": len(seg), "Duration_s": len(seg) / fs}
            row.update(_segment_stats(seg[var], fs))
            rows.append(row)
    cols = ["Rep", "Phase", "Variable", "N", "Duration_s"] + STAT_COLS
    return pd.DataFrame(rows, columns=cols)


def compute_phase_summary(rep_phase_df, numeric_columns, phase_order=PHASE_ORDER):
    """変数ごとに {位相}_Min / _Max / _Mean / _Std / _ROM を並べた表。
    反復ごとの値を反復間で平均する（Std は反復内の標準偏差の平均）。"""
    rows = []
    for var in numeric_columns:
        row = {"Variable": var}
        d_var = rep_phase_df[rep_phase_df["Variable"] == var]
        for phase in phase_order:
            d = d_var[d_var["Phase"] == phase]
            for stat in ("Min", "Max", "Mean", "Std", "ROM"):
                row[f"{phase}_{stat}"] = round(d[stat].mean(), 4) if len(d) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ===============================================================
# 立位ベースライン・可動量・代償・左右差
# ===============================================================
def standing_baseline(df_phase, var, fs=FS):
    """立位ベースライン = Standing フレームの平均（無ければ最初の0.5秒の平均）。"""
    if var not in df_phase.columns:
        return np.nan
    stand = df_phase.loc[df_phase["Phase"] == "Standing", var].dropna()
    if len(stand) == 0:
        stand = df_phase[var].iloc[: max(1, int(0.5 * fs))].dropna()
    return float(stand.mean()) if len(stand) else np.nan


def joint_excursion(df_phase, var, fs=FS):
    """関節の可動量 = 試技中のピーク − 立位ベースライン（°）。"""
    if var not in df_phase.columns:
        return np.nan
    base = standing_baseline(df_phase, var, fs)
    return float(df_phase[var].max() - base)


def max_deviation(df_phase, var, fs=FS):
    """立位ベースラインからの最大偏位（絶対値, °）。"""
    if var not in df_phase.columns:
        return np.nan
    base = standing_baseline(df_phase, var, fs)
    return float((df_phase[var] - base).abs().max())


def asym_pct(right, left, min_rom=5.0):
    """左右差（%）= |右 − 左| / 大きい方 × 100。
    左右とも min_rom 未満なら、%が誤差で過大になるため NaN（評価対象外）。"""
    try:
        r, l = float(right), float(left)
    except (TypeError, ValueError):
        return np.nan
    if not (np.isfinite(r) and np.isfinite(l)):
        return np.nan
    m = max(abs(r), abs(l))
    if m < min_rom or m == 0:
        return np.nan
    return abs(r - l) / m * 100.0


# ===============================================================
# 反復ごとの比較表
# ===============================================================
def per_rep_table(df_phase, reps, fs=FS):
    """反復ごとの時間・深さ・ピーク角度・腰椎偏位。"""
    cols = ["Rep", "Descent_s", "Bottom_s", "Ascent_s", "Depth_cm",
            "Hip_R_peak", "Hip_L_peak", "Knee_R_peak", "Knee_L_peak", "Lumbar_dev"]
    if not reps:
        return pd.DataFrame(columns=cols)

    pelvis_base = standing_baseline(df_phase, "pelvis_ty", fs)
    lumbar_base = standing_baseline(df_phase, "lumbar_extension", fs)

    def peak(seg, var):
        return float(seg[var].max()) if var in seg.columns else np.nan

    rows = []
    for r in reps:
        seg = df_phase.iloc[r["descent_start"]: r["ascent_end"] + 1]
        depth = ((pelvis_base - seg["pelvis_ty"].min()) * 100
                 if "pelvis_ty" in seg.columns else np.nan)
        lumbar = ((seg["lumbar_extension"] - lumbar_base).abs().max()
                  if "lumbar_extension" in seg.columns else np.nan)
        rows.append({
            "Rep": r["rep"],
            "Descent_s": (r["bottom_start"] - r["descent_start"]) / fs,
            "Bottom_s": (r["bottom_end"] - r["bottom_start"] + 1) / fs,
            "Ascent_s": (r["ascent_end"] - r["bottom_end"]) / fs,
            "Depth_cm": depth,
            "Hip_R_peak": peak(seg, "hip_flexion_r"),
            "Hip_L_peak": peak(seg, "hip_flexion_l"),
            "Knee_R_peak": peak(seg, "knee_angle_r"),
            "Knee_L_peak": peak(seg, "knee_angle_l"),
            "Lumbar_dev": lumbar,
        })
    return pd.DataFrame(rows, columns=cols)
