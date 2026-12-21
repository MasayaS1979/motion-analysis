import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import io
from io import BytesIO
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
from reportlab.lib import colors
from i18n import t, language_switcher, get_lang
from reportlab.platypus import Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Image, KeepTogether
from reportlab.lib.enums import TA_CENTER
from xml.sax.saxutils import escape
from squat_auto_comment import (
    analyze_squat_details,
    generate_squat_auto_comment as gen_clinical_comment,
    generate_client_auto_comment as gen_client_comment,
)
from snowflake_store import render_save_section

from pdf_fonts import register_jp_font
from squat_phase import (
    FS, PHASE_ORDER, STATIC_PHASES, JOINT_VARS, COMPENSATION_VARS,
    detect_squat_phases, compute_rep_phase_stats, compute_phase_summary,
    standing_baseline, joint_excursion, max_deviation, asym_pct, per_rep_table,
)

# 日本語フォント（TrueTypeを埋め込み。見つからない場合のみ非埋め込みのCIDフォント）
FONT_JP = register_jp_font()

# 左右差(%)を評価する最小ROM（°）。小さな動きの%は誤差で過大になるため除外する
ASYM_MIN_ROM = 5.0
def fig_to_rl_image(fig, width_cm=16):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    fig_w, fig_h = fig.get_size_inches()
    plt.close(fig)
    img_width = width_cm * cm
    img_height = img_width * (fig_h / fig_w)
    return Image(buf, width=img_width, height=img_height)
 
st.set_page_config(page_title="Squat Analysis", layout="wide")
 
language_switcher()
 
# =========================
# Dark Theme CSS
# =========================
st.markdown(
    """
    <style>
 
    .stApp{
        background:#0E1117;
        color:white;
    }
 
    section[data-testid="stSidebar"]{
        background:#111827;
    }
 
    section[data-testid="stSidebar"] *{
        color:white;
    }
 
    h1,h2,h3,h4,h5,h6,p,span,div{
        color:white;
    }
 
    .block-container{
        padding-top:1rem;
    }
 
    header[data-testid="stHeader"]{
        background:transparent;
    }
 
    [data-testid="stDecoration"]{
        display:none;
    }
 
    /* -------------------------
       Buttons (Download CSV / Excel / PDF etc.)
       The global div/span/p color:white rule above makes the
       label text white, but Streamlit's default button keeps a
       light background — that combination makes the button
       text invisible. Give buttons an explicit dark background
       and border so the white label is readable.
    ------------------------- */
 
    div[data-testid="stDownloadButton"] button,
    div[data-testid="stButton"] button,
    .stDownloadButton button,
    .stButton button{
        background-color:#1F2937;
        color:white !important;
        border:1px solid #3B82F6;
        border-radius:8px;
        font-weight:600;
    }
 
    div[data-testid="stDownloadButton"] button *,
    div[data-testid="stButton"] button *{
        color:white !important;
    }
 
    div[data-testid="stDownloadButton"] button:hover,
    div[data-testid="stButton"] button:hover{
        background-color:#3B82F6;
        border-color:#60A5FA;
        color:white !important;
    }
 
    </style>
    """,
    unsafe_allow_html=True
)
 
st.title("Squat Analysis")
 
uploaded_file = st.session_state.get("uploaded_file")
 
if uploaded_file is None:
    st.warning(t("common.upload_warning"))
    st.stop()
 
# =========================
# Squat Phase Detection
# =========================
 
df = pd.read_excel(uploaded_file, header=10)
df = df.reset_index(drop=True)

# -------------------------
# 反復（rep）ごとの位相検出
#   1) 骨盤の高さが立位〜最下点の50%より深い区間 = 1回の反復
#   2) 立位から5%沈んだ時点 = 下降開始、5%以内に戻った時点 = 上昇完了
#   3) その反復の最下点から5%以内 = Bottom
# しきい値は squat_phase.PHASE_PARAMS で調整できます。
# -------------------------
phases, rep_ids, reps, signal_smooth, phase_info = detect_squat_phases(
    df["pelvis_ty"], fs=FS
)

df["Phase"] = phases
df["Rep"] = rep_ids
df_phase = df.copy()

n_reps = len(reps)
pelvis_min = phase_info["low"]
pelvis_max = phase_info["stand_level"]
pelvis_range = phase_info["range"]

phase_order = list(PHASE_ORDER)
display_phase_order = list(PHASE_ORDER)

# プロット用イベント：最も深くしゃがんだ反復の最下点と、その反復の立位復帰
if reps:
    deepest_rep = min(reps, key=lambda r: signal_smooth.iloc[r["bottom"]])
    bottom_idx = int(deepest_rep["bottom"])
    standing_idx = int(deepest_rep["ascent_end"])
else:
    bottom_idx = int(signal_smooth.idxmin())
    standing_idx = int(signal_smooth.iloc[bottom_idx:].idxmax())
    st.warning(
        "スクワットの反復を検出できませんでした（骨盤の上下動が小さすぎる可能性があります）。"
        " / No squat repetitions were detected."
    )

# =========================
# Phase Summary
#   Standing は全立位フレームから、Descending / Bottom / Ascending は
#   反復ごとに計算してから反復間で平均（複数回の動作を混ぜない）
# =========================
numeric_columns = [
    c for c in df_phase.select_dtypes(include=np.number).columns if c != "Rep"
]

rep_phase_df = compute_rep_phase_stats(df_phase, numeric_columns, fs=FS)
phase_summary_df = compute_phase_summary(rep_phase_df, numeric_columns, display_phase_order)
rep_summary_df = per_rep_table(df_phase, reps, fs=FS)
 
# =========================
# Healthy ROM
# =========================
HEALTHY_ROM = {
    "hip_flexion_r": {"min": 90.0, "max": 130.0},
    "hip_flexion_l": {"min": 90.0, "max": 130.0},
    "knee_angle_r": {"min": 90.0, "max": 140.0},
    "knee_angle_l": {"min": 90.0, "max": 140.0},
    "ankle_angle_r": {"min": 15.0, "max": 35.0},
    "ankle_angle_l": {"min": 15.0, "max": 35.0},
    # NOTE: pelvis_tilt / pelvis_rotation / lumbar_extension are trunk
    # "compensation" signals rather than a primary joint ROM — smaller
    # excursion is generally considered better squat form. The 0-10°
    # band below is a placeholder threshold for "acceptable compensation"
    # and should be reviewed/adjusted against your own clinical reference
    # rather than treated as an established normative range.
    "pelvis_tilt": {"min": 0.0, "max": 10.0},
    "pelvis_rotation": {"min": 0.0, "max": 10.0},
    "lumbar_extension": {"min": 0.0, "max": 10.0}
}
 
healthy_rom_df = pd.DataFrame([
    {
        "Variable": variable,
        "Min": values["min"],
        "Max": values["max"]
    }
    for variable, values in HEALTHY_ROM.items()
])
 
def calculate_subject_rom(df):
    """関節：立位平均からのピーク（可動量）
    体幹・骨盤：立位平均からの最大偏位（絶対値）"""

    rom_dict = {}

    for variable in HEALTHY_ROM.keys():

        if variable not in df.columns:
            continue

        if variable in JOINT_VARS:
            rom_dict[variable] = joint_excursion(df, variable, FS)
        else:
            rom_dict[variable] = max_deviation(df, variable, FS)

    return rom_dict

def compare_subject_to_healthy(
    df_subject,
    healthy_rom_df
):

    subject_roms = calculate_subject_rom(df_subject)

    results = []

    for variable, subject_rom in subject_roms.items():

        healthy_row = healthy_rom_df[
            healthy_rom_df["Variable"] == variable
        ]

        if len(healthy_row) == 0:
            continue

        healthy_min = healthy_row["Min"].iloc[0]
        healthy_max = healthy_row["Max"].iloc[0]

        # 範囲外の量（°）：下限未満はマイナス、上限超はプラス、範囲内は0
        if subject_rom < healthy_min:
            deviation = subject_rom - healthy_min
        elif subject_rom > healthy_max:
            deviation = subject_rom - healthy_max
        else:
            deviation = 0.0

        results.append({
            "Variable": variable,
            "Subject_ROM": round(subject_rom, 2),
            "Healthy_Min": healthy_min,
            "Healthy_Max": healthy_max,
            "Deviation_deg": round(deviation, 2),
            "Out_of_Range": deviation != 0.0
        })

    return pd.DataFrame(results)
 
comparison_df = compare_subject_to_healthy(
    df_phase,
    healthy_rom_df
)

squat_details = analyze_squat_details(
    df_phase, phase_summary_df, comparison_df, phase_order
)

# =========================
# 立位ベースライン・可動量・代償・左右差（全タブ共通）
# =========================
standing_baselines = {
    v: standing_baseline(df_phase, v, FS)
    for v in JOINT_VARS + COMPENSATION_VARS if v in df_phase.columns
}

joint_excursions = {
    v: joint_excursion(df_phase, v, FS)
    for v in JOINT_VARS if v in df_phase.columns
}

# 体幹・骨盤の代償 = 立位平均からの最大偏位（°）
lumbar_compensation = round(max_deviation(df_phase, "lumbar_extension", FS), 1)
pelvic_compensation = round(max_deviation(df_phase, "pelvis_tilt", FS), 1)
pelvic_rotation_rom = round(max_deviation(df_phase, "pelvis_rotation", FS), 1)

JOINT_PAIRS = {
    "Hip": ("hip_flexion_r", "hip_flexion_l"),
    "Knee": ("knee_angle_r", "knee_angle_l"),
    "Ankle": ("ankle_angle_r", "ankle_angle_l"),
}

# 試技全体の左右差（%）＝ 左右の可動量の差 / 大きい方
asymmetry_results = {
    joint: asym_pct(joint_excursions[r], joint_excursions[l], ASYM_MIN_ROM)
    for joint, (r, l) in JOINT_PAIRS.items()
}

# Snowflake 保存用（左右平均の可動量）
hip_rom = float(np.mean([joint_excursions["hip_flexion_r"], joint_excursions["hip_flexion_l"]]))
knee_rom = float(np.mean([joint_excursions["knee_angle_r"], joint_excursions["knee_angle_l"]]))
ankle_rom = float(np.mean([joint_excursions["ankle_angle_r"], joint_excursions["ankle_angle_l"]]))
 
# =========================
# Tabs
# =========================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "Squat Phases",
    "Movement Analysis",
    "Symmetry Analysis",
    "Clinical Report",
    "Raw Data",
    "Dashboard",
    "Movement Score",
    "PDF Report",
    "Client Report"
])
 
# =========================
# Squat Phases
# =========================
 
with tab1:
 
    st.subheader("Phase Detection Plot")
 
    st.caption(t("squat.phase_caption"))
 
    colors_phase = {
        "Standing": "dodgerblue",
        "Descending": "orange",
        "Bottom": "red",
        "Ascending": "limegreen"
    }
 
    fig, ax = plt.subplots(
        figsize=(15, 6)
    )
 
    # =========================
    # Dark Theme
    # =========================
 
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
 
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
 
    for spine in ax.spines.values():
        spine.set_color("white")
 
    ax.grid(True, color="white", alpha=0.3)
 
    # =========================
    # Pelvis Trajectory
    # =========================
 
    ax.plot(
        df_phase.index,
        df_phase["pelvis_ty"],
        color="white",
        linewidth=2,
        label="Pelvis TY"
    )
 
    for phase in phase_order:
 
        idx = df_phase["Phase"] == phase
 
        ax.scatter(
            df_phase.index[idx],
            df_phase["pelvis_ty"][idx],
            c=colors_phase[phase],
            s=10,
            label=phase
        )
 
    # -------------------------
    # Event Markers
    # -------------------------
 
    ax.axvline(bottom_idx, color="red", linestyle="--", linewidth=1.5)
    ax.axvline(standing_idx, color="dodgerblue", linestyle="--", linewidth=1.5)
 
    ax.text(
        bottom_idx,
        signal_smooth.iloc[bottom_idx],
        "Bottom",
        color="red",
        fontsize=9
    )
 
    ax.text(
        standing_idx,
        signal_smooth.iloc[standing_idx],
        "Standing",
        color="dodgerblue",
        fontsize=9
    )
 
    ax.set_title("Phase Detection Plot")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Pelvis Vertical Position (m)")
 
    legend = ax.legend()
 
    for text in legend.get_texts():
        text.set_color("white")
 
    legend.get_frame().set_facecolor("black")
    legend.get_frame().set_edgecolor("white")
 
    st.pyplot(fig)
 
    # -------------------------
    # Event Information
    # -------------------------
 
    st.markdown("---")
 
    col1, col2 = st.columns(2)
 
    with col1:
        st.metric(
            "Bottom",
            bottom_idx,
            help="骨盤の高さ（pelvis_ty）が最も低くなったフレーム番号（しゃがみの最下点）。"
        )
 
    with col2:
        st.metric(
            "Standing",
            standing_idx,
            help="Bottom以降で骨盤の高さが最も高くなったフレーム番号（立ち上がり完了地点）。"
        )
 
    st.caption(
        f"検出した反復回数: {n_reps} 回。Bottom / Standing は最も深くしゃがんだ反復の"
        "最下点と立位復帰のフレーム番号です（60Hzの場合、フレーム番号 ÷ 60 = 秒）。"
    )
 
    # ==========================================================
    # Phase Summary Table
    # ==========================================================
 
    st.subheader("Phase Summary Table")
 
    st.caption(t("common.phase_summary_caption"))
 
    st.markdown(t("common.phase_metric_explanation"))
 
    st.dataframe(
        phase_summary_df,
        use_container_width=True
    )
 
    # ==========================================================
    # Create Phase Tables
    # ==========================================================
 
    standing_df = phase_summary_df[
        [
            "Variable",
            "Standing_Min",
            "Standing_Max",
            "Standing_Mean",
            "Standing_Std",
            "Standing_ROM"
        ]
    ]
 
    descending_df = phase_summary_df[
        [
            "Variable",
            "Descending_Min",
            "Descending_Max",
            "Descending_Mean",
            "Descending_Std",
            "Descending_ROM"
        ]
    ]
 
    bottom_df = phase_summary_df[
        [
            "Variable",
            "Bottom_Min",
            "Bottom_Max",
            "Bottom_Mean",
            "Bottom_Std",
            "Bottom_ROM"
        ]
    ]
 
    ascending_df = phase_summary_df[
        [
            "Variable",
            "Ascending_Min",
            "Ascending_Max",
            "Ascending_Mean",
            "Ascending_Std",
            "Ascending_ROM"
        ]
    ]
 
    # ==========================================================
    # Excel
    # ==========================================================
 
    excel_buffer = BytesIO()
 
    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl"
    ) as writer:
 
        phase_summary_df.to_excel(
            writer,
            sheet_name="Phase Summary",
            index=False
        )
 
        standing_df.to_excel(
            writer,
            sheet_name="Standing",
            index=False
        )
 
        descending_df.to_excel(
            writer,
            sheet_name="Descending",
            index=False
        )
 
        bottom_df.to_excel(
            writer,
            sheet_name="Bottom",
            index=False
        )
 
        ascending_df.to_excel(
            writer,
            sheet_name="Ascending",
            index=False
        )
 
    # ==========================================================
    # PDF
    # ==========================================================
 
    pdf_buffer = BytesIO()
 
    doc = SimpleDocTemplate(pdf_buffer)
 
    table_data = (
        [phase_summary_df.columns.tolist()]
        + phase_summary_df.values.tolist()
    )
 
    table = Table(table_data)
 
    table.setStyle(TableStyle([
 
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
 
        ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
 
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
 
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
 
        ("FONTSIZE", (0, 0), (-1, -1), 8),
 
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8)
 
    ]))
 
    doc.build([table])
 
    # ==========================================================
    # Download Buttons
    # ==========================================================
 
    col1, col2 = st.columns(2)
 
    with col1:
 
        st.download_button(
 
            "📥 Download Excel",
 
            data=excel_buffer.getvalue(),
 
            file_name="Squat_Phase_Summary.xlsx",
 
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
 
        )
 
    with col2:
 
        st.download_button(
 
            "📄 Download PDF",
 
            data=pdf_buffer.getvalue(),
 
            file_name="Squat_Phase_Summary.pdf",
 
            mime="application/pdf"
 
        )
 
    # ==========================================================
    # Phase Tables
    # ==========================================================
 
    st.markdown("---")
 
    st.subheader("Phase Statistics")
 
    tab_standing, tab_descending, tab_bottom, tab_ascending = st.tabs(
        [
            "Standing",
            "Descending",
            "Bottom",
            "Ascending"
        ]
    )
 
    with tab_standing:
 
        st.dataframe(
            standing_df,
            use_container_width=True
        )
 
    with tab_descending:
 
        st.dataframe(
            descending_df,
            use_container_width=True
        )
 
    with tab_bottom:
 
        st.dataframe(
            bottom_df,
            use_container_width=True
        )
 
    with tab_ascending:
 
        st.dataframe(
            ascending_df,
            use_container_width=True
        )
 
# =========================
# Movement Analysis
# =========================
with tab2:
 
    st.subheader("Joint Time Series")
 
    st.caption(t("common.joint_time_series_caption"))
 
    # OpenCap sampling rate (60 Hz)
    time = np.arange(len(df_phase)) / 60
 
    fig, ax = plt.subplots(
        9,
        1,
        figsize=(12, 30)
    )
 
    # =========================
    # Dark Theme
    # =========================
 
    fig.patch.set_facecolor("black")
 
    for a in ax:
 
        a.set_facecolor("black")
 
        a.tick_params(colors="white")
 
        a.title.set_color("white")
        a.xaxis.label.set_color("white")
        a.yaxis.label.set_color("white")
 
        for spine in a.spines.values():
            spine.set_color("white")
 
        a.grid(True, color="white", alpha=0.3)
 
    # =====================
    # Knee
    # =====================
 
    ax[0].plot(time, df_phase["knee_angle_r"], label="Right", linewidth=2)
    ax[0].plot(time, df_phase["knee_angle_l"], label="Left", linewidth=2)
 
    ax[0].set_title("Knee Angle")
    ax[0].set_xlabel("Time (s)")
    ax[0].set_ylabel("Angle (deg)")
 
    legend = ax[0].legend()
 
    legend.get_frame().set_facecolor("black")
    legend.get_frame().set_edgecolor("white")
 
    for text in legend.get_texts():
        text.set_color("white")
 
    # =====================
    # Hip
    # =====================
 
    ax[1].plot(time, df_phase["hip_flexion_r"], label="Right", linewidth=2)
    ax[1].plot(time, df_phase["hip_flexion_l"], label="Left", linewidth=2)
 
    ax[1].set_title("Hip Flexion")
    ax[1].set_xlabel("Time (s)")
    ax[1].set_ylabel("Angle (deg)")
 
    legend = ax[1].legend()
 
    legend.get_frame().set_facecolor("black")
    legend.get_frame().set_edgecolor("white")
 
    for text in legend.get_texts():
        text.set_color("white")
 
    # =====================
    # Ankle
    # =====================
 
    ax[2].plot(time, df_phase["ankle_angle_r"], label="Right", linewidth=2)
    ax[2].plot(time, df_phase["ankle_angle_l"], label="Left", linewidth=2)
 
    ax[2].set_title("Ankle Angle")
    ax[2].set_xlabel("Time (s)")
    ax[2].set_ylabel("Angle (deg)")
 
    legend = ax[2].legend()
 
    legend.get_frame().set_facecolor("black")
    legend.get_frame().set_edgecolor("white")
 
    for text in legend.get_texts():
        text.set_color("white")
 
    # =====================
    # Pelvic Tilt
    # =====================
 
    ax[3].plot(time, df_phase["pelvis_tilt"], linewidth=2, color="cyan")
 
    ax[3].set_title("Pelvic Tilt")
    ax[3].set_xlabel("Time (s)")
    ax[3].set_ylabel("Angle (deg)")
 
    # =====================
    # Pelvic Right-Left Position
    # =====================
 
    ax[4].plot(time, df_phase["pelvis_tx"], linewidth=2, color="orange")
 
    ax[4].set_title("Pelvic Right-Left Position")
    ax[4].set_xlabel("Time (s)")
    ax[4].set_ylabel("Position (m)")
 
    # =====================
    # Pelvic Height
    # =====================
 
    ax[5].plot(time, df_phase["pelvis_ty"], linewidth=2, color="lime")
 
    ax[5].set_title("Pelvic Height")
    ax[5].set_xlabel("Time (s)")
    ax[5].set_ylabel("Position (m)")
 
    # =====================
    # Pelvic Forward-Backward Position
    # =====================
 
    ax[6].plot(time, df_phase["pelvis_tz"], linewidth=2, color="magenta")
 
    ax[6].set_title("Pelvic Forward-Backward Position")
    ax[6].set_xlabel("Time (s)")
    ax[6].set_ylabel("Position (m)")
 
    # =====================
    # Pelvic Rotation
    # =====================
 
    ax[7].plot(time, df_phase["pelvis_rotation"], linewidth=2, color="yellow")
 
    ax[7].set_title("Pelvic Rotation")
    ax[7].set_xlabel("Time (s)")
    ax[7].set_ylabel("Angle (deg)")
 
    # =====================
    # Lumbar Extension
    # =====================
 
    ax[8].plot(time, df_phase["lumbar_extension"], linewidth=2, color="deepskyblue")
 
    ax[8].set_title("Lumbar Extension")
    ax[8].set_xlabel("Time (s)")
    ax[8].set_ylabel("Angle (deg)")
 
    plt.tight_layout()
 
    st.pyplot(fig)
 
# =========================
# Symmetry Analysis
# =========================
 
with tab3:
 
    st.subheader("Phase Symmetry")
 
    st.caption(t("common.symmetry_caption"))
 
    joints = {
 
        "Hip": ("hip_flexion_r", "hip_flexion_l"),
        "Knee": ("knee_angle_r", "knee_angle_l"),
        "Ankle": ("ankle_angle_r", "ankle_angle_l")
 
    }
 
    for joint_name, (right_var, left_var) in joints.items():
 
        st.markdown(f"## {joint_name}")
 
        right_df = phase_summary_df[
            phase_summary_df["Variable"] == right_var
        ]
 
        left_df = phase_summary_df[
            phase_summary_df["Variable"] == left_var
        ]
 
        symmetry_results = []
        rom_difference = []
 
        for phase in phase_order:

            right_rom = right_df[f"{phase}_ROM"].iloc[0]
            left_rom = left_df[f"{phase}_ROM"].iloc[0]

            # ROMが5°未満の局面は%が過大になるため評価しない（NaN）
            asymmetry = asym_pct(right_rom, left_rom, ASYM_MIN_ROM)

            rom_difference.append(asymmetry)

            symmetry_results.append({

                "Phase": phase,

                "Right_ROM": round(right_rom, 2),
                "Left_ROM": round(left_rom, 2),
                "Asymmetry_%": (
                    round(asymmetry, 2) if pd.notna(asymmetry) else "— (ROM<5°)"
                )

            })
 
        symmetry_df = pd.DataFrame(symmetry_results)
 
        # =========================
        # Plotly Table
        # =========================
 
        fig = go.Figure(
 
            data=[
 
                go.Table(
 
                    columnwidth=[120, 120, 120, 120],
 
                    header=dict(
 
                        values=list(symmetry_df.columns),
 
                        fill_color="black",
 
                        font=dict(color="white", size=18),
 
                        align="center",
 
                        line=dict(color="white", width=1)
 
                    ),
 
                    cells=dict(
 
                        values=[
                            symmetry_df[col]
                            for col in symmetry_df.columns
                        ],
 
                        fill_color="black",
 
                        font=dict(color="white", size=16),
 
                        align="center",
 
                        height=35,
 
                        line=dict(color="white", width=1)
 
                    )
 
                )
 
            ]
 
        )
 
        fig.update_layout(
 
            paper_bgcolor="black",
 
            plot_bgcolor="black",
 
            height=300,
 
            margin=dict(l=10, r=10, t=10, b=10)
 
        )
 
        st.plotly_chart(fig, use_container_width=True)
 
        # =========================
        # Summary Metrics
        # =========================
 
        col1, col2 = st.columns(2)
 
        with col1:
 
            valid_asym = [a for a in rom_difference if pd.notna(a)]
            st.metric("Maximum Asymmetry", f"{max(valid_asym):.1f}%" if valid_asym else "—")
 
        with col2:
 
            st.metric("Average Asymmetry", f"{np.mean(valid_asym):.1f}%" if valid_asym else "—")
 
        # =========================
        # Bar Plot
        # =========================
 
        fig, ax = plt.subplots(figsize=(8, 4))
 
        fig.patch.set_facecolor("black")
        ax.set_facecolor("black")
 
        ax.tick_params(colors="white")
        ax.title.set_color("white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
 
        for spine in ax.spines.values():
            spine.set_color("white")
 
        ax.grid(True, color="white", alpha=0.3)
 
        ax.bar(
            symmetry_df["Phase"],
            [a if pd.notna(a) else 0 for a in rom_difference],
            color="royalblue"
        )
 
        ax.axhline(15, linestyle="--", color="red", label="15% Threshold")
 
        ax.set_ylabel("Asymmetry (%)")
        ax.set_title(f"{joint_name} ROM Asymmetry by Phase")
 
        legend = ax.legend()
 
        legend.get_frame().set_facecolor("black")
        legend.get_frame().set_edgecolor("white")
 
        for text in legend.get_texts():
            text.set_color("white")
 
        st.pyplot(fig)
 
    # =========================
    # Healthy ROM Comparison
    # =========================
 
    st.subheader("Healthy ROM Comparison")
 
    st.caption(t("common.healthy_rom_caption"))
 
    st.caption(t("squat.deviation_caption"))
 
    fig = go.Figure(
 
        data=[
 
            go.Table(
 
                columnwidth=[120, 120, 120, 120],
 
                header=dict(
 
                    values=list(comparison_df.columns),
 
                    fill_color="black",
 
                    font=dict(color="white", size=18),
 
                    align="center",
 
                    line=dict(color="white", width=1)
 
                ),
 
                cells=dict(
 
                    values=[
                        comparison_df[col]
                        for col in comparison_df.columns
                    ],
 
                    fill_color="black",
 
                    font=dict(color="white", size=16),
 
                    align="center",
 
                    height=35,
 
                    line=dict(color="white", width=1)
 
                )
 
            )
 
        ]
 
    )
 
    fig.update_layout(
 
        paper_bgcolor="black",
 
        plot_bgcolor="black",
 
        height=300,
 
        margin=dict(l=10, r=10, t=10, b=10)
 
    )
 
    st.plotly_chart(fig, use_container_width=True)
 
    # =========================
    # Difference Bar Plot
    # =========================
 
    bar_colors = comparison_df["Out_of_Range"].map({
        True: "red",
        False: "royalblue"
    })
 
    fig, ax = plt.subplots(figsize=(10, 5))
 
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
 
    ax.tick_params(colors="white")
    ax.title.set_color("white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
 
    for spine in ax.spines.values():
        spine.set_color("white")
 
    ax.grid(True, color="white", alpha=0.3)
 
    ax.bar(
        comparison_df["Variable"],
        comparison_df["Deviation_deg"],
        color=bar_colors
    )
 
    ax.axhline(0, linestyle="--", color="white")
 
    ax.set_ylabel("Outside reference range (deg)")
    ax.set_title("Healthy ROM Comparison")
 
    plt.xticks(rotation=45, color="white")
 
    st.pyplot(fig)
 
# =========================
# Clinical Report
# =========================
with tab4:
 
    findings = []
 
    for joint_name, asym_value in asymmetry_results.items():
        if pd.notna(asym_value) and asym_value > 15:
            findings.append(
                f"Squat {joint_name.lower()} excursion asymmetry exceeds 15% ({asym_value:.1f}%)."
            )
 
    for _, row in comparison_df.iterrows():
 
        if row["Out_of_Range"]:
 
            findings.append(
                f"{row['Variable']} ROM outside healthy range."
            )
 
    if len(findings) == 0:
 
        st.success("No major abnormalities detected.")
 
    else:
 
        for item in findings:
            st.write("•", item)
 
# =========================
# Raw Data
# =========================
with tab5:
 
    st.subheader("Squat Raw Data")
 
    st.dataframe(
        df_phase,
        use_container_width=True
    )
 
    # =========================
    # CSV Download
    # =========================
 
    csv = df_phase.to_csv(
        index=False
    ).encode("utf-8-sig")
 
    st.download_button(
        "Download CSV",
        csv,
        "squat_raw_data.csv",
        "text/csv"
    )
 
    # =========================
    # Excel Download
    # =========================
 
    output = io.BytesIO()
 
    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:
 
        df_phase.to_excel(
            writer,
            index=False,
            sheet_name="RawData"
        )
 
    st.download_button(
        "Download Excel",
        output.getvalue(),
        "squat_raw_data.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
 
# =========================
# Dashboard
# =========================
with tab6:
 
    st.title("Squat Dashboard")
 
    st.caption(t("squat.dashboard_caption"))
 
    # =========================
    # KPI
    # =========================
 
    max_hip_flexion_r = df_phase["hip_flexion_r"].max()
    max_hip_flexion_l = df_phase["hip_flexion_l"].max()
 
    max_knee_flexion_r = df_phase["knee_angle_r"].max()
    max_knee_flexion_l = df_phase["knee_angle_l"].max()
 
    max_ankle_flexion_r = df_phase["ankle_angle_r"].max()
    max_ankle_flexion_l = df_phase["ankle_angle_l"].max()
 
    # lumbar_compensation / pelvic_compensation / pelvic_rotation_rom は
    # ファイル冒頭で「立位平均からの最大偏位」として計算済み
 
    st.subheader("Key Metrics")
 
    with st.expander(t("common.metrics_expander_label")):
 
        st.markdown(t("squat.metrics_table"))
 
    row1_col1, row1_col2, row1_col3, row1_col4, row1_col5, row1_col6 = st.columns(6)
 
    row1_col1.metric("Max Hip Flexion (R)", f"{max_hip_flexion_r:.1f}°")
 
    row1_col2.metric("Max Hip Flexion (L)", f"{max_hip_flexion_l:.1f}°")
 
    row1_col3.metric("Max Knee Flexion (R)", f"{max_knee_flexion_r:.1f}°")
 
    row1_col4.metric("Max Knee Flexion (L)", f"{max_knee_flexion_l:.1f}°")
 
    row1_col5.metric("Max Ankle Dorsiflexion (R)", f"{max_ankle_flexion_r:.1f}°")
 
    row1_col6.metric("Max Ankle Dorsiflexion (L)", f"{max_ankle_flexion_l:.1f}°")
 
    row2_col1, row2_col2, row2_col3 = st.columns(3)
 
    row2_col1.metric("Lumbar Compensation", f"{lumbar_compensation:.1f}°")
 
    row2_col2.metric("Pelvic Compensation", f"{pelvic_compensation:.1f}°")
 
    row2_col3.metric("Pelvic Rotation", f"{pelvic_rotation_rom:.1f}°")
 
    # =========================
    # Interactive Motion Viewer
    # =========================
 
    st.subheader("Interactive Motion Viewer")
 
    st.caption(t("squat.checkbox_instruction"))
 
    left_col, right_col = st.columns([1.2, 4])
 
    # ======================================
    # Left Panel
    # ======================================
 
    with left_col:
 
        st.markdown("### Lower Limb")
 
        st.markdown("#### Hip")
 
        show_hip_r = st.checkbox("Right Hip", value=True)
 
        show_hip_l = st.checkbox("Left Hip", value=True)
 
        st.markdown("#### Knee")
 
        show_knee_r = st.checkbox("Right Knee", value=True)
 
        show_knee_l = st.checkbox("Left Knee", value=True)
 
        st.markdown("#### Ankle")
 
        show_ankle_r = st.checkbox("Right Ankle")
 
        show_ankle_l = st.checkbox("Left Ankle")
 
        st.markdown("---")
 
        st.markdown("### Pelvis")
 
        show_tilt = st.checkbox("Tilt")
 
        show_obliquity = st.checkbox("Obliquity")
 
        show_rotation = st.checkbox("Rotation")
 
        show_ml = st.checkbox("Medial-Lateral Deviation")
 
        show_vertical = st.checkbox("Vertical Displacement")
 
        show_ap = st.checkbox("Anterior-Posterior Deviation")
 
        st.markdown("---")
 
        st.markdown("### Lumbar")
 
        show_lumbar = st.checkbox("Extension")
 
    # ======================================
    # Right Panel
    # ======================================
 
    with right_col:
 
        time = np.arange(len(df_phase)) / 60
 
        # =========================
        # Joint Motion
        # =========================
 
        fig, ax = plt.subplots(
            figsize=(15, 6),
            facecolor="black"
        )
 
        ax.set_facecolor("black")
 
        ax.tick_params(colors="white")
        ax.title.set_color("white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
 
        for spine in ax.spines.values():
            spine.set_color("white")
 
        ax.grid(color="white", alpha=0.25)
 
        if show_hip_r:
 
            ax.plot(
                time,
                df_phase["hip_flexion_r"],
                label="Right Hip",
                linewidth=2
            )
 
        if show_hip_l:
 
            ax.plot(
                time,
                df_phase["hip_flexion_l"],
                label="Left Hip",
                linewidth=2
            )
 
        if show_knee_r:
 
            ax.plot(
                time,
                df_phase["knee_angle_r"],
                label="Right Knee",
                linewidth=2
            )
 
        if show_knee_l:
 
            ax.plot(
                time,
                df_phase["knee_angle_l"],
                label="Left Knee",
                linewidth=2
            )
 
        if show_ankle_r:
 
            ax.plot(
                time,
                df_phase["ankle_angle_r"],
                label="Right Ankle",
                linewidth=2
            )
 
        if show_ankle_l:
 
            ax.plot(
                time,
                df_phase["ankle_angle_l"],
                label="Left Ankle",
                linewidth=2
            )
 
        if show_lumbar:
 
            ax.plot(
                time,
                df_phase["lumbar_extension"],
                label="Lumbar Extension",
                linewidth=2
            )
 
        ax.set_title("Squat Joint Motion")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Angle (deg) / Position (m)")
 
        legend = ax.legend(loc="upper right", ncol=2, fontsize=9)
 
        legend.get_frame().set_facecolor("black")
        legend.get_frame().set_edgecolor("white")
 
        for text in legend.get_texts():
            text.set_color("white")
 
        st.pyplot(fig)
 
        # ======================================
        # Pelvic Motion
        # ======================================
 
        st.subheader("Pelvic Motion")
 
        fig2, ax2 = plt.subplots(
            figsize=(15, 5),
            facecolor="black"
        )
 
        ax2.set_facecolor("black")
 
        ax2.tick_params(colors="white")
        ax2.xaxis.label.set_color("white")
        ax2.yaxis.label.set_color("white")
        ax2.title.set_color("white")
 
        for spine in ax2.spines.values():
            spine.set_color("white")
 
        ax2.grid(color="white", alpha=0.25)
 
        if show_tilt:
 
            ax2.plot(
                time,
                df_phase["pelvis_tilt"],
                label="Tilt",
                linewidth=2
            )
 
        if show_obliquity:
 
            ax2.plot(
                time,
                df_phase["pelvis_list"],
                label="Obliquity",
                linewidth=2
            )
 
        if show_rotation:
 
            ax2.plot(
                time,
                df_phase["pelvis_rotation"],
                label="Rotation",
                linewidth=2
            )
 
        if show_ml:
 
            ax2.plot(
                time,
                df_phase["pelvis_tx"] * 1000,
                label="Medial-Lateral (mm)",
                linewidth=2
            )
 
        if show_vertical:
 
            ax2.plot(
                time,
                df_phase["pelvis_ty"] * 1000,
                label="Vertical (mm)",
                linewidth=2
            )
 
        if show_ap:
 
            ax2.plot(
                time,
                df_phase["pelvis_tz"] * 1000,
                label="Anterior-Posterior (mm)",
                linewidth=2
            )
 
        # Lumbar Extension is grouped visually under the Pelvis
        # section in the left panel, but was previously not drawn
        # anywhere on this chart — only on the "Joint Motion" chart
        # above. Draw it here too so checking "Extension" is
        # reflected in the Pelvic Motion plot itself.
        if show_lumbar:
 
            ax2.plot(
                time,
                df_phase["lumbar_extension"],
                label="Lumbar Extension",
                linewidth=2,
                linestyle="--"
            )
 
        ax2.set_title("Squat Pelvic Motion")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Angle (deg) / Translation (mm)")
 
        legend2 = ax2.legend(loc="upper right", ncol=2, fontsize=9)
 
        legend2.get_frame().set_facecolor("black")
        legend2.get_frame().set_edgecolor("white")
 
        for text in legend2.get_texts():
            text.set_color("white")
 
        st.pyplot(fig2)
 
    # =========================
    # Joint ROM Summary
    # =========================
 
    st.subheader("Joint ROM Summary")
 
    with st.expander(t("common.joint_rom_expander_label")):
 
        st.markdown(t("squat.joint_rom_content"))
 
    x_pos = np.arange(len(JOINT_PAIRS))
    bar_w = 0.38
    rom_r_values = [round(joint_excursions[r], 1) for r, _ in JOINT_PAIRS.values()]
    rom_l_values = [round(joint_excursions[l], 1) for _, l in JOINT_PAIRS.values()]

    fig, ax = plt.subplots(
        figsize=(8, 4),
        facecolor="black"
    )

    ax.set_facecolor("black")

    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")

    for spine in ax.spines.values():
        spine.set_color("white")

    ax.grid(color="white", alpha=0.25, axis="y")

    bars_r = ax.bar(x_pos - bar_w / 2, rom_r_values, bar_w, label="Right")
    bars_l = ax.bar(x_pos + bar_w / 2, rom_l_values, bar_w, label="Left")

    for bars, values in ((bars_r, rom_r_values), (bars_l, rom_l_values)):
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:.1f}°",
                ha="center",
                va="bottom",
                color="white",
                fontsize=9
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(list(JOINT_PAIRS.keys()))
    ax.set_ylabel("Excursion from standing (deg)")
    ax.set_title("Squat Joint Excursion (peak − standing baseline)")

    rom_legend = ax.legend()
    rom_legend.get_frame().set_facecolor("black")
    rom_legend.get_frame().set_edgecolor("white")
    for text in rom_legend.get_texts():
        text.set_color("white")
 
    st.pyplot(fig)
 
    # =========================
    # Joint Asymmetry
    # =========================
 
    st.subheader("Joint Asymmetry")
 
    with st.expander(t("common.joint_asymmetry_expander_label")):
 
        st.markdown(t("squat.joint_asymmetry_content"))
 
    asymmetry_joints = {
 
        "Hip": ("hip_flexion_r", "hip_flexion_l"),
        "Knee": ("knee_angle_r", "knee_angle_l"),
        "Ankle": ("ankle_angle_r", "ankle_angle_l")
 
    }
 
    # asymmetry_results はファイル冒頭で計算済み（立位からの可動量の左右差）
    asym_plot_values = [
        v if pd.notna(v) else 0 for v in asymmetry_results.values()
    ]

    fig, ax = plt.subplots(
        figsize=(8, 4),
        facecolor="black"
    )

    ax.set_facecolor("black")

    ax.tick_params(colors="white")
    ax.title.set_color("white")

    for spine in ax.spines.values():
        spine.set_color("white")

    ax.grid(color="white", alpha=0.25, axis="y")

    bars = ax.bar(
        list(asymmetry_results.keys()),
        asym_plot_values
    )

    for bar, value in zip(bars, asymmetry_results.values()):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value if pd.notna(value) else 0,
            f"{value:.1f}%" if pd.notna(value) else "n/a",
            ha="center",
            va="bottom",
            color="white"
        )
 
    ax.axhline(15, color="red", linestyle="--", label="15% Threshold")
 
    ax.set_ylabel("Asymmetry (%)")
    ax.set_title("Joint Asymmetry")
 
    legend = ax.legend()
 
    legend.get_frame().set_facecolor("black")
    legend.get_frame().set_edgecolor("white")
 
    for text in legend.get_texts():
        text.set_color("white")
 
    st.pyplot(fig)
 
# =========================
# Movement Score
# =========================
with tab7:

    # =========================
    # Movement Features
    # =========================

    st.subheader("Movement Features")

    st.caption(t("squat.feature_caption"))

    with st.expander(t("common.feature_expander_label")):

        st.markdown(t("squat.feature_table"))

    squat_depth = pelvis_max - pelvis_min

    # 骨盤の安定性：立位・最下点での骨盤側方傾斜（pelvis_list）の標準偏差（最下点は反復間平均）
    pelvis_list_row = phase_summary_df[phase_summary_df["Variable"] == "pelvis_list"]
    if len(pelvis_list_row):
        pelvis_stability = float(np.nanmean([
            pelvis_list_row["Standing_Std"].iloc[0],
            pelvis_list_row["Bottom_Std"].iloc[0],
        ]))
    else:
        pelvis_stability = np.nan

    # 腰椎の代償 = 立位平均からの最大偏位（主要指標の「腰椎代償」と同じ値）
    trunk_compensation = lumbar_compensation

    hip_asymmetry = asymmetry_results["Hip"]

    knee_asymmetry = asymmetry_results["Knee"]

    ankle_asymmetry = asymmetry_results["Ankle"]

    def _fmt_feature(value, digits):
        return f"{value:.{digits}f}" if pd.notna(value) else "—"

    feature_df = pd.DataFrame({

        "Feature": [

            "Squat Depth (m)",

            "Pelvic Stability (obliquity SD, °)",

            "Lumbar Compensation (max dev. from standing, °)",

            "Hip Asymmetry (%)",

            "Knee Asymmetry (%)",

            "Ankle Asymmetry (%)"

        ],

        "Value": [

            _fmt_feature(squat_depth, 3),

            _fmt_feature(pelvis_stability, 2),

            _fmt_feature(trunk_compensation, 1),

            _fmt_feature(hip_asymmetry, 1),

            _fmt_feature(knee_asymmetry, 1),

            _fmt_feature(ankle_asymmetry, 1)

        ]
    })

    # =========================
    # Plotly Feature Table
    # =========================

    fig = go.Figure(

        data=[

            go.Table(

                columnwidth=[250, 120],

                header=dict(

                    values=["Feature", "Value"],

                    fill_color="black",

                    font=dict(color="white", size=16),

                    align="center",

                    line=dict(color="white", width=1)

                ),

                cells=dict(

                    values=[
                        feature_df["Feature"],
                        feature_df["Value"]
                    ],

                    fill_color="black",

                    height=45,

                    font=dict(color="white", size=15),

                    align="center",

                    line=dict(color="white", width=1)

                )

            )

        ]


    )

    fig.update_layout(

        height=230,

        margin=dict(l=10, r=10, t=10, b=5),

        paper_bgcolor="black",

        plot_bgcolor="black"

    )

    st.plotly_chart(fig, use_container_width=True)

    # =========================
    # Movement Score
    # =========================

    # NaN（動きが小さく左右差を評価できない関節）は0%として扱う
    overall_asymmetry = float(np.mean(np.nan_to_num(
        [hip_asymmetry, knee_asymmetry, ankle_asymmetry], nan=0.0
    )))

    symmetry_score = max(0, min(100, 100 - overall_asymmetry))

    stability_score = max(0, min(100, 100 - np.nan_to_num(pelvis_stability, nan=0.0) * 10))

    compensation_score = max(0, min(100, 100 - trunk_compensation * 2))

    mobility_score = max(0, min(100, squat_depth * 500))

    overall_score = round(

        (
            symmetry_score * 0.35
            +
            stability_score * 0.30
            +
            compensation_score * 0.25
            +
            mobility_score * 0.10
        ),

        1
    )

    st.subheader("Movement Score")

    st.caption(t("squat.score_caption"))

    with st.expander(t("common.score_expander_label")):

        st.markdown(t("squat.score_content"))

    st.metric(
        "Overall Score",
        f"{overall_score}/100"
    )
# =========================
# PDF Report
# =========================
with tab8:
    lang_choice = st.radio(
        "レポート言語 / Report Language",
        ["日本語", "English"],
        index=0 if get_lang() == "ja" else 1,
        horizontal=True
    )
    lang_code = "ja" if lang_choice == "日本語" else "en"
    UI_LABELS = {
         "ja": {
            "header": "PDFレポート",
            "caption": "Squat Analysisの主要な結果をまとめた統合PDFレポートを生成します。",
            "subject_name": "対象者名",
            "exam_date": "測定日",
            "examiner": "検者",
            "comment_heading": "総合評価 (Clinical Impression)",
            "comment_label": "検者による総合所見・コメントを記入してください（PDFに反映されます）",
            "auto_generate_button": "🪄 コメントを自動生成（下書き）",
            "auto_generate_caption": "実測値をもとに下書きコメントを自動生成します。内容を確認・編集してからPDFを生成してください。",
            "generate_button": "📄 PDFレポートを生成",
            "download_label": "📥 PDFレポートをダウンロード",
            "success_message": "PDFレポートを生成しました。上のボタンからダウンロードしてください。"
        },
        "en": {
            "header": "PDF Report",
            "caption": "Generate a comprehensive PDF report summarizing the key Squat Analysis results.",
            "subject_name": "Subject Name",
            "exam_date": "Exam Date",
            "examiner": "Examiner",
            "comment_heading": "Clinical Impression",
            "comment_label": "Enter the examiner's overall clinical impression / comments (included in the PDF)",
            "auto_generate_button": "🪄 Auto-generate Comment (Draft)",
            "auto_generate_caption": "Generates a draft comment from the measured values. Please review and edit before generating the PDF.",
            "generate_button": "📄 Generate PDF Report",
            "download_label": "📥 Download PDF Report",
            "success_message": "PDF report generated. Use the button above to download it."
        }
    }
    UL = UI_LABELS[lang_code]
    def generate_squat_auto_comment(
        lang_code, overall_score, asymmetry_results, comparison_df,
        lumbar_compensation, pelvic_compensation, pelvic_rotation_rom,
        phase_summary_df, phase_order
    ):
        out_of_range_rows = comparison_df[comparison_df["Out_of_Range"]]
        asym_flags = [
            (joint, value)
            for joint, value in asymmetry_results.items()
            if value > 15
        ]
        # ---- Phase Statistics由来の所見 ----
        phase_stats_variables = {
            "Hip Flexion (R)": "hip_flexion_r",
            "Hip Flexion (L)": "hip_flexion_l",
            "Knee Angle (R)": "knee_angle_r",
            "Knee Angle (L)": "knee_angle_l",
            "Ankle Angle (R)": "ankle_angle_r",
            "Ankle Angle (L)": "ankle_angle_l",
            "Pelvic Tilt": "pelvis_tilt",
            "Pelvic Rotation": "pelvis_rotation",
            "Lumbar Extension": "lumbar_extension",
        }
        joint_pairs = {
            "Hip": ("hip_flexion_r", "hip_flexion_l"),
            "Knee": ("knee_angle_r", "knee_angle_l"),
            "Ankle": ("ankle_angle_r", "ankle_angle_l"),
        }
        # 1) Standing / Bottom フェーズでの姿勢安定性（Stdが大きい = 動揺あり）
        # ※ しきい値2.0°は仮の基準です。臨床基準に合わせて調整してください。
        STATIC_PHASES = ["Standing", "Bottom"]
        STD_THRESHOLD = 2.0
        instability_flags = []
        for stat_label, variable in phase_stats_variables.items():
            var_row = phase_summary_df[phase_summary_df["Variable"] == variable]
            if len(var_row) == 0:
                continue
            for phase in STATIC_PHASES:
                std_v = var_row[f"{phase}_Std"].iloc[0]
                if pd.notna(std_v) and std_v > STD_THRESHOLD:
                    instability_flags.append((stat_label, phase, std_v))
        # 2) 各関節でROMが最大となるフェーズ（主要な可動局面）
        dominant_phase_per_joint = {}
        for joint_name, (right_var, left_var) in joint_pairs.items():
            right_row = phase_summary_df[phase_summary_df["Variable"] == right_var]
            left_row = phase_summary_df[phase_summary_df["Variable"] == left_var]
            if len(right_row) == 0 or len(left_row) == 0:
                continue
            avg_rom_by_phase = {}
            for phase in phase_order:
                r_val = right_row[f"{phase}_ROM"].iloc[0]
                l_val = left_row[f"{phase}_ROM"].iloc[0]
                avg_rom_by_phase[phase] = np.nanmean([r_val, l_val])
            dominant_phase_per_joint[joint_name] = max(avg_rom_by_phase, key=avg_rom_by_phase.get)
        # 3) Descending（下降）と Ascending（上昇）のROM差（遠心性・求心性の動作制御差）
        # ※ しきい値15%は左右対称性と同じ基準を仮採用しています。
        ecc_con_flags = []
        for joint_name, (right_var, left_var) in joint_pairs.items():
            right_row = phase_summary_df[phase_summary_df["Variable"] == right_var]
            left_row = phase_summary_df[phase_summary_df["Variable"] == left_var]
            if len(right_row) == 0 or len(left_row) == 0:
                continue
            desc_avg = np.nanmean([
                right_row["Descending_ROM"].iloc[0],
                left_row["Descending_ROM"].iloc[0]
            ])
            asc_avg = np.nanmean([
                right_row["Ascending_ROM"].iloc[0],
                left_row["Ascending_ROM"].iloc[0]
            ])
            if max(desc_avg, asc_avg) == 0:
                continue
            diff_pct = abs(desc_avg - asc_avg) / max(desc_avg, asc_avg) * 100
            if diff_pct > 15:
                ecc_con_flags.append((joint_name, desc_avg, asc_avg, diff_pct))
        if lang_code == "ja":
            if overall_score >= 80:
                score_line = f"総合スコアは{overall_score}/100と良好で、動作全体のパフォーマンスに大きな問題は見られません。"
            elif overall_score >= 60:
                score_line = f"総合スコアは{overall_score}/100であり、動作の一部に改善の余地が見られます。"
            else:
                score_line = f"総合スコアは{overall_score}/100であり、動作パターン全体に注意が必要な所見が複数見られます。"
            lines = [score_line]
            if asym_flags:
                asym_text = "、".join(f"{joint}関節で{value:.1f}%" for joint, value in asym_flags)
                lines.append(
                    f"左右対称性については、{asym_text}の非対称性が15%のしきい値を超えており、"
                    "片側への負荷偏重や代償動作の可能性が考えられます。"
                )
            else:
                lines.append("左右対称性については、いずれの関節も15%のしきい値以内に収まっており、明らかな偏りは見られませんでした。")
            if len(out_of_range_rows) > 0:
                range_text = "、".join(out_of_range_rows["Variable"].tolist())
                lines.append(
                    f"健常可動域との比較では、{range_text}が基準範囲外となっており、可動域の制限または過可動が疑われます。"
                )
            else:
                lines.append("健常可動域との比較では、すべての項目が基準範囲内に収まっていました。")
            compensation_notes = []
            if lumbar_compensation > 10:
                compensation_notes.append(f"腰椎伸展の代償動作（{lumbar_compensation:.1f}°）")
            if pelvic_compensation > 10:
                compensation_notes.append(f"骨盤前後傾の代償動作（{pelvic_compensation:.1f}°）")
            if pelvic_rotation_rom > 10:
                compensation_notes.append(f"骨盤回旋の代償動作（{pelvic_rotation_rom:.1f}°）")
            if compensation_notes:
                lines.append(
                    "体幹・骨盤の代償動作として、" + "、".join(compensation_notes) +
                    "が観察されており、動作制御の代償パターンとして注意が必要です。"
                )
            if instability_flags:
                instab_text = "、".join(f"{phase}フェーズの{label}" for label, phase, std_v in instability_flags)
                lines.append(
                    f"静止保持局面の安定性については、{instab_text}で標準偏差が大きく、"
                    "保持中の姿勢動揺（不安定性）が疑われます。"
                )
            else:
                lines.append("静止保持局面（Standing / Bottom）の姿勢安定性については、標準偏差の観点から顕著な動揺は見られませんでした。")
            if dominant_phase_per_joint:
                dominant_text = "、".join(f"{joint}は{phase}フェーズ" for joint, phase in dominant_phase_per_joint.items())
                lines.append(f"各関節の主要な可動局面は、{dominant_text}で最大のROMを示しています。")
            if ecc_con_flags:
                ecc_text = "、".join(
                    f"{joint}（下降 {desc:.1f}° ／ 上昇 {asc:.1f}°、差 {diff:.1f}%）"
                    for joint, desc, asc, diff in ecc_con_flags
                )
                lines.append(
                    f"下降局面（Descending）と上昇局面（Ascending）の可動域を比較すると、{ecc_text}で15%を超える差が見られ、"
                    "遠心性収縮と求心性収縮の間で動作制御パターンに違いがある可能性があります。"
                )
            else:
                lines.append("下降局面と上昇局面のROMを比較すると、いずれの関節も15%以内の差に収まっており、局面間で大きな制御の差は見られませんでした。")
            lines.append("以上は実測値からの自動生成による下書きです。臨床所見・触診所見と合わせて内容をご確認のうえ、必要に応じて修正してください。")
            return "\n".join(lines)
        else:
            if overall_score >= 80:
                score_line = f"The overall score is {overall_score}/100, indicating generally good movement performance with no major concerns."
            elif overall_score >= 60:
                score_line = f"The overall score is {overall_score}/100, indicating some areas of the movement pattern that could be improved."
            else:
                score_line = f"The overall score is {overall_score}/100, indicating several findings across the movement pattern that warrant attention."
            lines = [score_line]
            if asym_flags:
                asym_text = ", ".join(f"{joint} ({value:.1f}%)" for joint, value in asym_flags)
                lines.append(
                    f"Regarding left-right symmetry, asymmetry exceeding the 15% threshold was observed at the {asym_text}, "
                    "suggesting possible unilateral loading or compensatory movement."
                )
            else:
                lines.append("Regarding left-right symmetry, all joints remained within the 15% threshold, with no clear asymmetry observed.")
            if len(out_of_range_rows) > 0:
                range_text = ", ".join(out_of_range_rows["Variable"].tolist())
                lines.append(
                    f"Compared to the healthy ROM reference, {range_text} fell outside the reference range, "
                    "suggesting possible restricted or excessive range of motion."
                )
            else:
                lines.append("Compared to the healthy ROM reference, all measured variables fell within the reference range.")
            compensation_notes = []
            if lumbar_compensation > 10:
                compensation_notes.append(f"lumbar extension compensation ({lumbar_compensation:.1f}°)")
            if pelvic_compensation > 10:
                compensation_notes.append(f"pelvic tilt compensation ({pelvic_compensation:.1f}°)")
            if pelvic_rotation_rom > 10:
                compensation_notes.append(f"pelvic rotation compensation ({pelvic_rotation_rom:.1f}°)")
            if compensation_notes:
                lines.append(
                    "Trunk/pelvic compensation was observed, including " + ", ".join(compensation_notes) +
                    ", which should be noted as a compensatory movement pattern."
                )
            if instability_flags:
                instab_text = ", ".join(f"{label} during {phase}" for label, phase, std_v in instability_flags)
                lines.append(
                    f"Regarding stability during static hold phases, elevated standard deviation was observed for {instab_text}, "
                    "suggesting possible postural instability during the hold."
                )
            else:
                lines.append("Regarding stability during the static hold phases (Standing / Bottom), no notable instability was observed based on standard deviation.")
            if dominant_phase_per_joint:
                dominant_text = ", ".join(f"{joint} peaks during {phase}" for joint, phase in dominant_phase_per_joint.items())
                lines.append(f"The dominant phase of motion for each joint was as follows: {dominant_text}.")
            if ecc_con_flags:
                ecc_text = ", ".join(
                    f"{joint} (Descending {desc:.1f}° / Ascending {asc:.1f}°, diff {diff:.1f}%)"
                    for joint, desc, asc, diff in ecc_con_flags
                )
                lines.append(
                    f"Comparing the Descending and Ascending phases, a difference exceeding 15% was observed for {ecc_text}, "
                    "suggesting a possible difference in motor control between eccentric and concentric contraction."
                )
            else:
                lines.append("Comparing the Descending and Ascending phases, all joints remained within a 15% difference, with no major difference in control between phases.")
            lines.append("This draft was auto-generated from the measured values. Please review it alongside clinical examination and palpation findings, and edit as needed.")
            return "\n".join(lines)
    st.subheader(UL["header"])
    st.caption(UL["caption"])
    col1, col2, col3 = st.columns(3)
    with col1:
        subject_name = st.text_input(UL["subject_name"], value="")
    with col2:
        exam_date = st.text_input(UL["exam_date"], value="")
    with col3:
        examiner_name = st.text_input(UL["examiner"], value="")
    if not (subject_name.strip() and exam_date.strip() and examiner_name.strip()):
        st.warning(
            "対象者名・測定日・検者が未入力の項目があります（PDFには「-」と表示されます）。"
            if lang_code == "ja" else
            "Subject name, exam date or examiner is empty (it will appear as '-' in the PDF)."
        )
    st.markdown(f"#### {UL['comment_heading']}")
    if "squat_clinical_comment" not in st.session_state:
        st.session_state["squat_clinical_comment"] = ""
    if st.button(UL["auto_generate_button"]):
        st.session_state["squat_clinical_comment"] = gen_clinical_comment(
            lang_code, overall_score, squat_details
        )
    st.caption(UL["auto_generate_caption"])
    clinical_comment = st.text_area(
        UL["comment_label"],
        key="squat_clinical_comment",
        height=150
    )
    if st.button("📄 Generate PDF Report"):
        LABELS = {
            "ja": {
                "title": "Squat Analysis 臨床レポート",
                "subject_info": "対象者名: {name} ｜ 測定日: {date} ｜ 検者: {examiner}",
                "event_info": "検出した反復回数: {n} 回 ｜ 最深反復の最下点: {b:.2f} 秒 ／ 立位復帰: {s:.2f} 秒",
                "phase_detection_heading": "スクワット位相検出",
                "key_metrics_heading": "主要指標",
                "metric_col": "指標", "right_col": "右", "left_col": "左",
                "max_hip": "股関節屈曲：最大角度 (°)",
                "base_hip": "股関節屈曲：立位時の角度 (°)",
                "exc_hip": "股関節屈曲：立位からの可動量 (°)",
                "max_knee": "膝関節屈曲：最大角度 (°)",
                "base_knee": "膝関節屈曲：立位時の角度 (°)",
                "exc_knee": "膝関節屈曲：立位からの可動量 (°)",
                "max_ankle": "足関節背屈：最大角度 (°)",
                "base_ankle": "足関節背屈：立位時の角度 (°)",
                "exc_ankle": "足関節背屈：立位からの可動量 (°)",
                "key_metrics_note": "※ 最大角度＝全反復中の最大値。立位時の角度＝立位フレームの平均。可動量＝最大角度−立位時の角度。",
                "compensation_line": "体幹・骨盤の代償（立位からの最大偏位）　腰椎伸展: {l:.1f}°　骨盤前後傾: {p:.1f}°　骨盤回旋: {r:.1f}°",
                "joint_rom_heading": "関節可動量サマリー（立位からの可動量）",
                "joint_col": "関節", "asym_col": "左右差(%)",
                "timeseries_heading": "関節角度の時系列（位相を色分け）",
                "phase_stats_heading": "フェーズ別統計",
                "phase_stats_note": "※ 下降・最下点・上昇は反復ごとに算出し、{n}回の平均を表示。立位は全立位フレームから算出。",
                "phase_label": "フェーズ",
                "duration_label": "所要時間",
                "ps_variable_col": "項目",
                "ps_min_col": "最小",
                "ps_max_col": "最大",
                "ps_mean_col": "平均",
                "ps_std_col": "標準偏差",
                "ps_rom_col": "ROM (°)",
                "ps_start_col": "開始角度",
                "ps_end_col": "終了角度",
                "ps_vel_col": "最大角速度 (°/s)",
                "rep_heading": "反復ごとの比較",
                "rep_cols": ["反復", "下降(s)", "最下点(s)", "上昇(s)", "深さ(cm)",
                             "股R(°)", "股L(°)", "膝R(°)", "膝L(°)", "腰椎偏位(°)"],
                "rep_mean_sd": "平均±SD",
                "rep_note": "※ 股・膝は各反復のピーク角度。腰椎偏位は立位平均からの最大偏位。",
                "symmetry_heading": "左右対称性分析（フェーズ別ROM）",
                "phase_col": "フェーズ", "right_rom_col": "右ROM", "left_rom_col": "左ROM", "asym_pct_col": "非対称性(%)",
                "max_avg_label": "{joint}　(最大: {mx} / 平均: {avg})",
                "asym_na": "—（ROM<5°）",
                "asym_note": "※ 非対称性(%)＝|右−左| / 大きい方 × 100。左右ともROMが5°未満の局面は、%が過大になるため評価対象外。",
                "healthy_rom_heading": "健常可動域比較",
                "hr_cols": ["項目", "測定値(°)", "基準下限", "基準上限", "範囲外の量(°)", "範囲外"],
                "yes": "あり",
                "healthy_note": "※ 関節＝立位からの可動量、体幹・骨盤＝立位からの最大偏位。体幹・骨盤の基準（0–10°）は暫定値です。",
                "clinical_findings_heading": "臨床所見",
                "no_findings": "重大な異常所見は検出されませんでした。",
                "asym_finding": "{joint}の可動量の左右差が15%を超えています（{v:.1f}%）。",
                "range_finding": "{var}: {v:.1f}° — 基準範囲より {d:.1f}° {dir}。",
                "below": "小さい", "above": "大きい",
                "clinical_impression_heading": "Clinical Impression（総合評価）",
                "auto_draft_prefix": "【自動生成の下書き・検者未確認】",
                "movement_score_heading": "動作スコア",
                "overall_score_label": "総合スコア: {s} / 100",
                "feature_col": "特徴量", "value_col": "値",
            },
            "en": {
                "title": "Squat Analysis Clinical Report",
                "subject_info": "Subject: {name}  |  Exam Date: {date}  |  Examiner: {examiner}",
                "event_info": "Repetitions detected: {n}  |  Deepest rep bottom: {b:.2f} s / back to standing: {s:.2f} s",
                "phase_detection_heading": "Squat Phase Detection",
                "key_metrics_heading": "Key Metrics",
                "metric_col": "Metric", "right_col": "Right", "left_col": "Left",
                "max_hip": "Hip flexion: peak angle (°)",
                "base_hip": "Hip flexion: standing angle (°)",
                "exc_hip": "Hip flexion: excursion from standing (°)",
                "max_knee": "Knee flexion: peak angle (°)",
                "base_knee": "Knee flexion: standing angle (°)",
                "exc_knee": "Knee flexion: excursion from standing (°)",
                "max_ankle": "Ankle dorsiflexion: peak angle (°)",
                "base_ankle": "Ankle dorsiflexion: standing angle (°)",
                "exc_ankle": "Ankle dorsiflexion: excursion from standing (°)",
                "key_metrics_note": "Peak = maximum across all reps. Standing angle = mean of standing frames. Excursion = peak − standing angle.",
                "compensation_line": "Trunk/pelvic compensation (max deviation from standing)  Lumbar extension: {l:.1f}°  Pelvic tilt: {p:.1f}°  Pelvic rotation: {r:.1f}°",
                "joint_rom_heading": "Joint Excursion Summary (from standing)",
                "joint_col": "Joint", "asym_col": "Asymmetry (%)",
                "timeseries_heading": "Joint Angle Time Series (phases shaded)",
                "phase_stats_heading": "Phase Statistics",
                "phase_stats_note": "Descending, Bottom and Ascending are calculated per rep and averaged over {n} reps. Standing uses all standing frames.",
                "phase_label": "Phase",
                "duration_label": "Duration",
                "ps_variable_col": "Variable",
                "ps_min_col": "Min",
                "ps_max_col": "Max",
                "ps_mean_col": "Mean",
                "ps_std_col": "SD",
                "ps_rom_col": "ROM (deg)",
                "ps_start_col": "Start",
                "ps_end_col": "End",
                "ps_vel_col": "Peak ang. vel. (°/s)",
                "rep_heading": "Rep-by-Rep Comparison",
                "rep_cols": ["Rep", "Descent (s)", "Bottom (s)", "Ascent (s)", "Depth (cm)",
                             "Hip R", "Hip L", "Knee R", "Knee L", "Lumbar dev."],
                "rep_mean_sd": "Mean±SD",
                "rep_note": "Hip and knee values are peak angles per rep (°). Lumbar dev. = max deviation from standing (°).",
                "symmetry_heading": "Symmetry Analysis (ROM by phase)",
                "phase_col": "Phase", "right_rom_col": "Right ROM", "left_rom_col": "Left ROM", "asym_pct_col": "Asymmetry (%)",
                "max_avg_label": "{joint}  (Max: {mx} / Avg: {avg})",
                "asym_na": "— (ROM<5°)",
                "asym_note": "Asymmetry (%) = |R − L| / larger side × 100. Phases where both sides move less than 5° are not evaluated, because the percentage becomes inflated.",
                "healthy_rom_heading": "Healthy ROM Comparison",
                "hr_cols": ["Variable", "Value (°)", "Ref. min", "Ref. max", "Outside by (°)", "Out of range"],
                "yes": "Yes",
                "healthy_note": "Joints = excursion from standing; trunk/pelvis = max deviation from standing. The 0–10° trunk/pelvis reference is provisional.",
                "clinical_findings_heading": "Clinical Findings",
                "no_findings": "No major abnormalities detected.",
                "asym_finding": "{joint} excursion asymmetry exceeds 15% ({v:.1f}%).",
                "range_finding": "{var}: {v:.1f}° — {d:.1f}° {dir} the reference range.",
                "below": "below", "above": "above",
                "clinical_impression_heading": "Clinical Impression",
                "auto_draft_prefix": "[Auto-generated draft — not yet reviewed by the examiner]",
                "movement_score_heading": "Movement Score",
                "overall_score_label": "OVERALL SCORE: {s} / 100",
                "feature_col": "Feature", "value_col": "Value",
            },
        }
        LB = LABELS[lang_code]
        report_buffer = BytesIO()
        doc = SimpleDocTemplate(
            report_buffer,
            pagesize=A4,
            topMargin=1.5 * cm,
            bottomMargin=1.5 * cm,
            leftMargin=1.5 * cm,
            rightMargin=1.5 * cm
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "TitleJP", parent=styles["Title"],
            fontName=FONT_JP, fontSize=18
        )
        heading_style = ParagraphStyle(
            "HeadingJP", parent=styles["Heading2"],
            fontName=FONT_JP, spaceBefore=12, spaceAfter=6
        )
        normal_style = ParagraphStyle(
            "NormalJP", parent=styles["Normal"],
            fontName=FONT_JP, fontSize=9,
            wordWrap="CJK" if lang_code == "ja" else None
        )
        # ---- Overall Score用ハイライトスタイル（コンパクト版） ----
        if overall_score >= 80:
            score_color = colors.HexColor("#1B7A3D")   # 緑
        elif overall_score >= 60:
            score_color = colors.HexColor("#B8860B")   # 黄土色
        else:
            score_color = colors.HexColor("#C0392B")   # 赤
        score_style = ParagraphStyle(
            "ScoreStyle",
            parent=styles["Normal"],
            fontName=FONT_JP,
            fontSize=16,
            leading=20,
            textColor=colors.white,
            backColor=score_color,
            alignment=TA_CENTER,
            spaceBefore=6,
            spaceAfter=8,
            borderPadding=6
        )
        # ※ しきい値(80/60)は仮の基準です。臨床基準に合わせて調整してください。
        TABLE_STYLE = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ("FONTNAME", (0, 0), (-1, -1), FONT_JP),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ])
        colors_phase_pdf = {
            "Standing": "dodgerblue",
            "Descending": "orange",
            "Bottom": "red",
            "Ascending": "limegreen"
        }
        elements = []
        # ---- Title / Subject Info ----
        elements.append(Paragraph(LB["title"], title_style))
        elements.append(Spacer(1, 6))
        info_text = LB["subject_info"].format(
            name=subject_name or "-",
            date=exam_date or "-",
            examiner=examiner_name or "-"
        )
        elements.append(Paragraph(info_text, normal_style))
        elements.append(
            Paragraph(
                LB["event_info"].format(n=n_reps, b=bottom_idx / FS, s=standing_idx / FS),
                normal_style
            )
        )
        elements.append(Spacer(1, 12))
        # ---- helpers ----
        def fmt_num(value, digits=1):
            return f"{value:.{digits}f}" if pd.notna(value) else "-"

        def fmt_asym(value):
            return f"{value:.1f}" if pd.notna(value) else LB["asym_na"]

        def style_with(*extra):
            return TableStyle(list(TABLE_STYLE.getCommands()) + list(extra))

        t_sec = df_phase.index.to_numpy() / FS
        shade_colors = {"Descending": "orange", "Bottom": "red", "Ascending": "limegreen"}

        def shade_phases(ax_):
            for r in reps:
                ax_.axvspan(r["descent_start"] / FS, r["bottom_start"] / FS,
                            color=shade_colors["Descending"], alpha=0.10, lw=0)
                ax_.axvspan(r["bottom_start"] / FS, (r["bottom_end"] + 1) / FS,
                            color=shade_colors["Bottom"], alpha=0.14, lw=0)
                ax_.axvspan((r["bottom_end"] + 1) / FS, r["ascent_end"] / FS,
                            color=shade_colors["Ascending"], alpha=0.10, lw=0)

        # ---- Squat Phase Detection Plot ----
        elements.append(Paragraph(LB["phase_detection_heading"], heading_style))
        pdf_phase_fig, pdf_phase_ax = plt.subplots(figsize=(10, 4))
        pelvis_vals = df_phase["pelvis_ty"].to_numpy()
        pdf_phase_ax.plot(t_sec, pelvis_vals, color="black", linewidth=1, alpha=0.4)
        for phase in phase_order:
            idx = (df_phase["Phase"] == phase).to_numpy()
            pdf_phase_ax.scatter(
                t_sec[idx], pelvis_vals[idx],
                c=colors_phase_pdf[phase], s=8, label=phase
            )
        for r in reps:
            pdf_phase_ax.annotate(
                f"Rep {r['rep']}", (r["bottom"] / FS, pelvis_vals[r["bottom"]]),
                textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8
            )
        pdf_phase_ax.margins(y=0.18)
        pdf_phase_ax.set_title("Phase Detection Plot")
        pdf_phase_ax.set_xlabel("Time (s)")
        pdf_phase_ax.set_ylabel("Pelvis Vertical Position (m)")
        pdf_phase_ax.legend(fontsize=8, loc="upper right")
        pdf_phase_ax.grid(alpha=0.3)
        elements.append(fig_to_rl_image(pdf_phase_fig, width_cm=16))
        elements.append(Spacer(1, 12))

        # ---- Key Metrics（最大角度・立位時の角度・立位からの可動量） ----
        elements.append(Paragraph(LB["key_metrics_heading"], heading_style))
        key_metrics_data = [[LB["metric_col"], LB["right_col"], LB["left_col"]]]
        for jkey, (rv, lv) in zip(["hip", "knee", "ankle"], JOINT_PAIRS.values()):
            key_metrics_data.append([LB[f"max_{jkey}"], fmt_num(df_phase[rv].max()), fmt_num(df_phase[lv].max())])
            key_metrics_data.append([LB[f"base_{jkey}"], fmt_num(standing_baselines[rv]), fmt_num(standing_baselines[lv])])
            key_metrics_data.append([LB[f"exc_{jkey}"], fmt_num(joint_excursions[rv]), fmt_num(joint_excursions[lv])])
        key_metrics_table = Table(key_metrics_data, hAlign="LEFT")
        key_metrics_table.setStyle(style_with(
            ("BACKGROUND", (0, 4), (-1, 6), colors.HexColor("#F1F4F9")),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ))
        elements.append(key_metrics_table)
        elements.append(Spacer(1, 4))
        elements.append(Paragraph(LB["key_metrics_note"], normal_style))
        elements.append(Spacer(1, 4))
        elements.append(Paragraph(
            LB["compensation_line"].format(
                l=lumbar_compensation, p=pelvic_compensation, r=pelvic_rotation_rom
            ),
            normal_style
        ))
        elements.append(Spacer(1, 12))

        # ---- Joint Excursion Summary（左右とも表示） ----
        elements.append(Paragraph(LB["joint_rom_heading"], heading_style))
        rom_summary_rows = [[LB["joint_col"], LB["right_col"], LB["left_col"], LB["asym_col"]]]
        for joint_name, (rv, lv) in JOINT_PAIRS.items():
            rom_summary_rows.append([
                joint_name, fmt_num(joint_excursions[rv]), fmt_num(joint_excursions[lv]),
                fmt_asym(asymmetry_results.get(joint_name))
            ])
        rom_summary_table = Table(rom_summary_rows, hAlign="LEFT")
        rom_summary_table.setStyle(style_with(("ALIGN", (1, 1), (-1, -1), "RIGHT")))
        elements.append(rom_summary_table)
        elements.append(Spacer(1, 12))

        # ---- Joint angle time series with phase shading ----
        from matplotlib.patches import Patch
        ts_fig, ts_axes = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True)
        for ax_ in ts_axes:
            shade_phases(ax_)
            ax_.grid(alpha=0.3)
        ts_specs = [
            ("Hip Flexion", "hip_flexion_r", "hip_flexion_l"),
            ("Knee Flexion", "knee_angle_r", "knee_angle_l"),
            ("Ankle Dorsiflexion", "ankle_angle_r", "ankle_angle_l"),
        ]
        for ax_, (ttl, rv, lv) in zip(ts_axes[:3], ts_specs):
            ax_.plot(t_sec, df_phase[rv], color="#1f4e9c", lw=1.4, label="Right")
            ax_.plot(t_sec, df_phase[lv], color="#c0392b", lw=1.4, ls="--", label="Left")
            ax_.set_ylabel("Angle (deg)")
            ax_.set_title(ttl, fontsize=10, loc="left")
        ts_axes[3].plot(t_sec, df_phase["lumbar_extension"], color="#6a3d9a", lw=1.4, label="Lumbar extension")
        ts_axes[3].axhline(standing_baselines["lumbar_extension"], color="gray", ls=":", lw=1.2, label="Standing baseline")
        ts_axes[3].set_ylabel("Angle (deg)")
        ts_axes[3].set_title("Lumbar Extension", fontsize=10, loc="left")
        ts_axes[3].set_xlabel("Time (s)")
        ts_axes[3].legend(fontsize=8, loc="lower right")
        phase_handles = [Patch(color=c, alpha=0.3, label=p) for p, c in shade_colors.items()]
        line_handles, line_labels = ts_axes[0].get_legend_handles_labels()
        ts_axes[0].legend(line_handles + phase_handles, line_labels + list(shade_colors.keys()),
                          fontsize=8, loc="upper right", ncol=5)
        ts_fig.tight_layout()
        elements.append(KeepTogether([
            Paragraph(LB["timeseries_heading"], heading_style),
            fig_to_rl_image(ts_fig, width_cm=17),
        ]))
        elements.append(Spacer(1, 12))

        # ---- Phase Statistics ----
        #   静止局面（Standing / Bottom）: 平均・標準偏差・最小・最大
        #   動的局面（Descending / Ascending）: 開始・終了角度・ROM・最大角速度
        elements.append(Paragraph(LB["phase_stats_heading"], heading_style))
        elements.append(Paragraph(LB["phase_stats_note"].format(n=n_reps), normal_style))
        elements.append(Spacer(1, 4))
        phase_stats_variables = {
            "Hip Flexion (R)": "hip_flexion_r",
            "Hip Flexion (L)": "hip_flexion_l",
            "Knee Angle (R)": "knee_angle_r",
            "Knee Angle (L)": "knee_angle_l",
            "Ankle Angle (R)": "ankle_angle_r",
            "Ankle Angle (L)": "ankle_angle_l",
            "Pelvic Tilt": "pelvis_tilt",
            "Pelvic Rotation": "pelvis_rotation",
            "Lumbar Extension": "lumbar_extension",
        }
        for phase in phase_order:
            ph_rows = rep_phase_df[rep_phase_df["Phase"] == phase]
            title = f"{LB['phase_label']}: {phase}"
            if phase != "Standing":
                durations = ph_rows.loc[ph_rows["Variable"] == "hip_flexion_r", "Duration_s"]
                if len(durations):
                    sd = durations.std() if len(durations) > 1 else 0.0
                    title += f"　｜　{LB['duration_label']}: {durations.mean():.2f} ± {sd:.2f} s"
            elements.append(Paragraph(title, normal_style))

            if phase in STATIC_PHASES:
                phase_stats_rows = [[
                    LB["ps_variable_col"], LB["ps_mean_col"], LB["ps_std_col"],
                    LB["ps_min_col"], LB["ps_max_col"]
                ]]
                for stat_label, variable in phase_stats_variables.items():
                    var_row = phase_summary_df[phase_summary_df["Variable"] == variable]
                    if len(var_row) == 0:
                        continue
                    phase_stats_rows.append([stat_label] + [
                        fmt_num(var_row[f"{phase}_{s}"].iloc[0]) for s in ["Mean", "Std", "Min", "Max"]
                    ])
            else:
                phase_stats_rows = [[
                    LB["ps_variable_col"], LB["ps_start_col"], LB["ps_end_col"],
                    LB["ps_rom_col"], LB["ps_vel_col"]
                ]]
                for stat_label, variable in phase_stats_variables.items():
                    v_rows = ph_rows[ph_rows["Variable"] == variable]
                    if len(v_rows) == 0:
                        phase_stats_rows.append([stat_label, "-", "-", "-", "-"])
                        continue
                    phase_stats_rows.append([
                        stat_label,
                        fmt_num(v_rows["Start"].mean()),
                        fmt_num(v_rows["End"].mean()),
                        fmt_num(v_rows["ROM"].mean()),
                        fmt_num(v_rows["PeakVel"].mean(), 0),
                    ])
            phase_stats_table = Table(phase_stats_rows, hAlign="LEFT")
            phase_stats_table.setStyle(style_with(("ALIGN", (1, 1), (-1, -1), "RIGHT")))
            elements.append(phase_stats_table)
            elements.append(Spacer(1, 8))
        elements.append(Spacer(1, 4))

        # ---- Rep-by-rep comparison ----
        if len(rep_summary_df):
            elements.append(Paragraph(LB["rep_heading"], heading_style))
            rep_keys = ["Rep", "Descent_s", "Bottom_s", "Ascent_s", "Depth_cm",
                        "Hip_R_peak", "Hip_L_peak", "Knee_R_peak", "Knee_L_peak", "Lumbar_dev"]
            rep_digits = [0, 2, 2, 2, 1, 1, 1, 1, 1, 1]
            rep_rows = [LB["rep_cols"]]
            for _, rrow in rep_summary_df.iterrows():
                rep_rows.append([
                    fmt_num(rrow.get(k, np.nan), d) for k, d in zip(rep_keys, rep_digits)
                ])
            if len(rep_summary_df) >= 2:
                mean_sd = [LB["rep_mean_sd"]]
                for k, d in zip(rep_keys[1:], rep_digits[1:]):
                    col = rep_summary_df[k] if k in rep_summary_df.columns else pd.Series(dtype=float)
                    mean_sd.append(f"{col.mean():.{d}f}±{col.std():.{d}f}" if len(col) else "-")
                rep_rows.append(mean_sd)
            rep_table = Table(rep_rows, hAlign="LEFT")
            rep_style_extra = [("ALIGN", (1, 1), (-1, -1), "RIGHT")]
            if len(rep_summary_df) >= 2:
                rep_style_extra.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F1F4F9")))
            rep_table.setStyle(style_with(*rep_style_extra))
            elements.append(rep_table)
            elements.append(Spacer(1, 4))
            elements.append(Paragraph(LB["rep_note"], normal_style))
            elements.append(Spacer(1, 12))

        # ---- Symmetry Analysis (表 + グラフ) ----
        elements.append(Paragraph(LB["symmetry_heading"], heading_style))
        elements.append(Paragraph(LB["asym_note"], normal_style))
        elements.append(Spacer(1, 4))
        symmetry_joints_pdf = JOINT_PAIRS
        for joint_name, (right_var, left_var) in symmetry_joints_pdf.items():
            right_df = phase_summary_df[phase_summary_df["Variable"] == right_var]
            left_df = phase_summary_df[phase_summary_df["Variable"] == left_var]
            rows = [[LB["phase_col"], LB["right_rom_col"], LB["left_rom_col"], LB["asym_pct_col"]]]
            asym_values = []
            for phase in phase_order:
                right_rom = right_df[f"{phase}_ROM"].iloc[0]
                left_rom = left_df[f"{phase}_ROM"].iloc[0]
                asymmetry = asym_pct(right_rom, left_rom, ASYM_MIN_ROM)
                asym_values.append(asymmetry)
                rows.append([phase, fmt_num(right_rom, 2), fmt_num(left_rom, 2), fmt_asym(asymmetry)])
            valid = [a for a in asym_values if pd.notna(a)]
            elements.append(Paragraph(
                LB["max_avg_label"].format(
                    joint=joint_name,
                    mx=f"{max(valid):.1f}%" if valid else "-",
                    avg=f"{np.mean(valid):.1f}%" if valid else "-",
                ),
                normal_style
            ))
            joint_table = Table(rows, hAlign="LEFT")
            joint_table.setStyle(style_with(("ALIGN", (1, 1), (-1, -1), "RIGHT")))
            elements.append(joint_table)
            elements.append(Spacer(1, 6))
            sym_fig, sym_ax = plt.subplots(figsize=(6, 3))
            sym_ax.bar(phase_order, [a if pd.notna(a) else 0 for a in asym_values], color="royalblue")
            for i, a in enumerate(asym_values):
                if pd.isna(a):
                    sym_ax.text(i, 0.5, "n/a\n(ROM<5°)", ha="center", va="bottom", fontsize=7, color="gray")
            sym_ax.axhline(15, color="red", linestyle="--", linewidth=1, label="15% Threshold")
            sym_ax.set_ylim(0, max([20] + [a * 1.15 for a in valid]))
            sym_ax.set_ylabel("Asymmetry (%)")
            sym_ax.set_title(f"{joint_name} ROM Asymmetry by Phase")
            sym_ax.legend(fontsize=8)
            sym_ax.grid(alpha=0.3, axis="y")
            elements.append(fig_to_rl_image(sym_fig, width_cm=11))
            elements.append(Spacer(1, 10))

        # ---- Healthy ROM Comparison (表 + グラフ) ----
        elements.append(Paragraph(LB["healthy_rom_heading"], heading_style))
        hrom_rows = [LB["hr_cols"]]
        for _, row in comparison_df.iterrows():
            dev = row["Deviation_deg"]
            hrom_rows.append([
                row["Variable"],
                fmt_num(row["Subject_ROM"]),
                f"{row['Healthy_Min']:.0f}",
                f"{row['Healthy_Max']:.0f}",
                f"{dev:+.1f}" if dev != 0 else "0.0",
                LB["yes"] if row["Out_of_Range"] else "-",
            ])
        hrom_table = Table(hrom_rows, hAlign="LEFT")
        hrom_extra = [("ALIGN", (1, 1), (-1, -1), "RIGHT")]
        for i, (_, row) in enumerate(comparison_df.iterrows(), start=1):
            if row["Out_of_Range"]:
                hrom_extra.append(("TEXTCOLOR", (4, i), (5, i), colors.HexColor("#C0392B")))
        hrom_table.setStyle(style_with(*hrom_extra))
        elements.append(hrom_table)
        elements.append(Spacer(1, 4))
        elements.append(Paragraph(LB["healthy_note"], normal_style))
        elements.append(Spacer(1, 8))
        hrom_fig, hrom_ax = plt.subplots(figsize=(10, 4))
        bar_colors_pdf = [
            "red" if row["Out_of_Range"] else "royalblue"
            for _, row in comparison_df.iterrows()
        ]
        hrom_ax.bar(
            comparison_df["Variable"],
            comparison_df["Deviation_deg"],
            color=bar_colors_pdf
        )
        hrom_ax.axhline(0, color="black", linestyle="--", linewidth=1)
        hrom_ax.set_ylabel("Outside reference range (deg)")
        hrom_ax.set_title("Healthy ROM Comparison (0 = within range)")
        plt.setp(hrom_ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        hrom_ax.grid(alpha=0.3, axis="y")
        elements.append(fig_to_rl_image(hrom_fig, width_cm=16))
        elements.append(Spacer(1, 12))

        # ---- Clinical Findings ----
        elements.append(Paragraph(LB["clinical_findings_heading"], heading_style))
        pdf_findings = []
        for joint_name in symmetry_joints_pdf.keys():
            asym_value = asymmetry_results.get(joint_name, np.nan)
            if pd.notna(asym_value) and asym_value > 15:
                pdf_findings.append(LB["asym_finding"].format(joint=joint_name, v=asym_value))
        for _, row in comparison_df.iterrows():
            if row["Out_of_Range"]:
                pdf_findings.append(LB["range_finding"].format(
                    var=row["Variable"], v=row["Subject_ROM"], d=abs(row["Deviation_deg"]),
                    dir=LB["below"] if row["Deviation_deg"] < 0 else LB["above"]
                ))
        if len(pdf_findings) == 0:
            elements.append(Paragraph(LB["no_findings"], normal_style))
        else:
            for item in pdf_findings:
                elements.append(Paragraph(f"・{escape(item)}", normal_style))
        elements.append(Spacer(1, 12))

        # ---- Clinical Impression（検者記入欄。空欄なら自動生成の下書きを明示して挿入） ----
        elements.append(Paragraph(LB["clinical_impression_heading"], heading_style))
        if clinical_comment.strip():
            comment_text = escape(clinical_comment).replace("\n", "<br/>")
        else:
            draft_text = gen_clinical_comment(lang_code, overall_score, squat_details)
            comment_text = (
                f"<b>{LB['auto_draft_prefix']}</b><br/>"
                + escape(draft_text).replace("\n", "<br/>")
            )
        elements.append(Paragraph(comment_text, normal_style))
        elements.append(Spacer(1, 12))

        # ---- Movement Score（ハイライト表示・コンパクト） ----
        elements.append(Paragraph(LB["movement_score_heading"], heading_style))
        elements.append(Paragraph(
            LB["overall_score_label"].format(s=overall_score),
            score_style
        ))
        feature_rows = [[LB["feature_col"], LB["value_col"]]]
        for _, row in feature_df.iterrows():
            feature_rows.append([str(row["Feature"]), str(row["Value"])])
        feature_table = Table(feature_rows, hAlign="LEFT")
        feature_table.setStyle(style_with(("ALIGN", (1, 1), (-1, -1), "RIGHT")))
        elements.append(feature_table)
        doc.build(elements)
        st.download_button(
            UL["download_label"],
            data=report_buffer.getvalue(),
            file_name="Squat_Clinical_Report.pdf",
            mime="application/pdf"
        )
        st.success(UL["success_message"])
 
# =========================
# Client Report (一般ユーザー向けPDF)
# =========================
with tab9:
 
    client_lang_choice = st.radio(
        "レポート言語 / Report Language",
        ["日本語", "English"],
        index=0 if get_lang() == "ja" else 1,
        horizontal=True,
        key="client_lang_radio"
    )
    client_lang_code = "ja" if client_lang_choice == "日本語" else "en"
 
    CLIENT_UI = {
        "ja": {
            "header": "クライアント向けレポート",
            "caption": "専門用語を減らし、スコアと図解を中心にした、対象者本人にそのまま渡せるレポートです。",
            "subject_name": "対象者名",
            "exam_date": "測定日",
            "examiner": "検者",
            "comment_heading": "総合コメント",
            "comment_label": "対象者向けの総合コメントを記入してください（PDFに反映されます）",
            "auto_generate_button": "🪄 コメントを自動生成（下書き）",
            "auto_generate_caption": "実測値をもとに、専門用語を減らした下書きコメントを自動生成します。内容を確認・編集してからPDFを生成してください。",
            "generate_button": "📄 クライアント向けレポートを生成",
            "download_label": "📥 クライアント向けレポートをダウンロード",
            "success_message": "クライアント向けレポートを生成しました。上のボタンからダウンロードしてください。",
            "healthy_heading": "正常範囲との比較（目立つ差）",
            "healthy_include": "正常範囲との比較コメントをPDFに含める",
            "healthy_label": "正常範囲との比較コメント（編集できます）",
            "healthy_auto_button": "🪄 正常範囲との差からコメントを自動生成",
        },
        "en": {
            "header": "Client Report",
            "caption": "A plain-language report with scores and visuals, ready to hand directly to the client.",
            "subject_name": "Subject Name",
            "exam_date": "Exam Date",
            "examiner": "Examiner",
            "comment_heading": "Comment",
            "comment_label": "Enter an overall comment for the client (included in the PDF)",
            "auto_generate_button": "🪄 Auto-generate Comment (Draft)",
            "auto_generate_caption": "Generates a plain-language draft comment from the measured values. Please review and edit before generating the PDF.",
            "generate_button": "📄 Generate Client Report",
            "download_label": "📥 Download Client Report",
            "success_message": "Client report generated. Use the button above to download it.",
            "success_message": "Client report generated. Use the button above to download it.",
            "healthy_heading": "Compared with Healthy Reference (Notable Differences)",
            "healthy_include": "Include healthy-reference comparison in the PDF",
            "healthy_label": "Healthy-reference comment (editable)",
            "healthy_auto_button": "🪄 Auto-generate from healthy-reference differences",
        },
    }
    CUI = CLIENT_UI[client_lang_code]
 
    st.subheader(CUI["header"])
    st.caption(CUI["caption"])
 
    client_col1, client_col2, client_col3 = st.columns(3)
    with client_col1:
        client_subject_name = st.text_input(
            CUI["subject_name"], value="", key="client_subject_name_input"
        )
    with client_col2:
        client_exam_date = st.text_input(
            CUI["exam_date"], value="", key="client_exam_date_input"
        )
    with client_col3:
        client_examiner_name = st.text_input(
            CUI["examiner"], value="", key="client_examiner_name_input"
        )
 
    JOINT_LABEL = {
        "ja": {
            "hip_flexion_r": "股関節（右）", "hip_flexion_l": "股関節（左）",
            "knee_angle_r": "ひざ（右）", "knee_angle_l": "ひざ（左）",
            "ankle_angle_r": "足首（右）", "ankle_angle_l": "足首（左）",
            "pelvis_tilt": "骨盤の前後の傾き", "pelvis_rotation": "骨盤の左右の回旋",
            "lumbar_extension": "腰の反り（腰椎伸展）",
        },
        "en": {
            "hip_flexion_r": "Hip (Right)", "hip_flexion_l": "Hip (Left)",
            "knee_angle_r": "Knee (Right)", "knee_angle_l": "Knee (Left)",
            "ankle_angle_r": "Ankle (Right)", "ankle_angle_l": "Ankle (Left)",
            "pelvis_tilt": "Pelvic Tilt", "pelvis_rotation": "Pelvic Rotation",
            "lumbar_extension": "Lumbar Extension",
        },
    }
    JOINT_SIMPLE_JA = {"Hip": "股関節", "Knee": "ひざ", "Ankle": "足首"}

    HEALTHY_COL_CANDIDATES = {
        "min": ["Healthy_Min", "Normal_Min", "Ref_Min", "Reference_Min", "Healthy_ROM_Min"],
        "max": ["Healthy_Max", "Normal_Max", "Ref_Max", "Reference_Max", "Healthy_ROM_Max"],
    }

    def _find_col(df, candidates):
        for c in candidates:
            if c in df.columns:
                return c
        return None

    def build_healthy_diff_items(comparison_df, top_n=3, min_diff=3.0):
        """健常範囲から外れた項目を、差が大きい順に最大 top_n 件返す"""
        min_col = _find_col(comparison_df, HEALTHY_COL_CANDIDATES["min"])
        max_col = _find_col(comparison_df, HEALTHY_COL_CANDIDATES["max"])
        if min_col is None or max_col is None:
            return []
        items = []
        for _, row in comparison_df.iterrows():
            val, lo, hi = row["Subject_ROM"], row[min_col], row[max_col]
            if pd.isna(val) or pd.isna(lo) or pd.isna(hi):
                continue
            if val < lo:
                diff, direction = lo - val, "low"
            elif val > hi:
                diff, direction = val - hi, "high"
            else:
                continue
            if diff < min_diff:          # 数度程度の小さな差は「顕著」とみなさない
                continue
            width = max(hi - lo, 1.0)    # 範囲の広さで割って、関節間で比較できるようにする
            items.append({"var": row["Variable"], "value": val, "lo": lo, "hi": hi,
                          "diff": diff, "direction": direction, "rel": diff / width})
        items.sort(key=lambda d: d["rel"], reverse=True)
        return items[:top_n]

    def generate_healthy_diff_comment(items, lang_code):
        JL = JOINT_LABEL[lang_code]
        if not items:
            return ("正常範囲と比べて、大きな差は見られませんでした。"
                    if lang_code == "ja" else
                    "No notable differences from the healthy reference range were found.")
        if lang_code == "ja":
            lines = ["正常範囲と比べて、特に差が大きかったのは次の点です。"]
            for it in items:
                name = JL.get(it["var"], it["var"])
                base = f"・{name}：{it['value']:.1f}°（正常範囲 {it['lo']:.0f}〜{it['hi']:.0f}°）"
                if it["direction"] == "low":
                    lines.append(base + f"で、正常範囲より約{it['diff']:.0f}°小さめでした。動きが硬くなっている可能性があります。")
                else:
                    lines.append(base + f"で、正常範囲より約{it['diff']:.0f}°大きめでした。動きすぎ、または他の部位をかばっている可能性があります。")
            lines.append("これらのポイントを中心に、次回までのエクササイズを進めていきましょう。")
        else:
            lines = ["Compared with the healthy reference, the biggest differences were:"]
            for it in items:
                name = JL.get(it["var"], it["var"])
                base = f"- {name}: {it['value']:.1f}° (reference {it['lo']:.0f}–{it['hi']:.0f}°)"
                if it["direction"] == "low":
                    lines.append(base + f", about {it['diff']:.0f}° below the reference. This may indicate some stiffness.")
                else:
                    lines.append(base + f", about {it['diff']:.0f}° above the reference. This may indicate excess motion or compensation.")
            lines.append("We'll focus the exercises on these points before the next check.")
        return "\n".join(lines)
 
    def client_tier(score, lang_code):
        if score >= 80:
            hex_c, bg_hex, ja, en = "#2E7D32", "#E8F5E9", "良好", "Good"
        elif score >= 60:
            hex_c, bg_hex, ja, en = "#B8860B", "#FFF8E1", "この調子で", "Keep it up"
        else:
            hex_c, bg_hex, ja, en = "#C62828", "#FFEBEE", "サポートが必要", "Needs support"
        label = ja if lang_code == "ja" else en
        return hex_c, bg_hex, label
 
    def make_client_gauge(score, color_hex, width_cm=8.6):
        gfig, gax = plt.subplots(figsize=(4.6, 2.6), subplot_kw={"aspect": "equal"})
        theta_bg = np.linspace(180, 0, 200)
        r_outer, r_inner = 1.0, 0.72
        x_out = r_outer * np.cos(np.radians(theta_bg))
        y_out = r_outer * np.sin(np.radians(theta_bg))
        x_in = r_inner * np.cos(np.radians(theta_bg[::-1]))
        y_in = r_inner * np.sin(np.radians(theta_bg[::-1]))
        gax.fill(np.concatenate([x_out, x_in]), np.concatenate([y_out, y_in]), color="#E0E0E0")
        theta_end = 180 - (max(0, min(100, score)) / 100) * 180
        theta_score = np.linspace(180, theta_end, 200)
        xo = r_outer * np.cos(np.radians(theta_score))
        yo = r_outer * np.sin(np.radians(theta_score))
        xi = r_inner * np.cos(np.radians(theta_score[::-1]))
        yi = r_inner * np.sin(np.radians(theta_score[::-1]))
        gax.fill(np.concatenate([xo, xi]), np.concatenate([yo, yi]), color=color_hex)
        gax.text(0, -0.05, f"{score:.0f}", ha="center", va="center", fontsize=38, fontweight="bold", color=color_hex)
        gax.text(0, -0.38, "/ 100", ha="center", va="center", fontsize=12, color="#78909C")
        gax.set_xlim(-1.15, 1.15)
        gax.set_ylim(-0.5, 1.15)
        gax.axis("off")
        return fig_to_rl_image(gfig, width_cm=width_cm)
 
    def make_client_score_bars(score_items):
        bfig, bax = plt.subplots(figsize=(8.6, 0.62 * len(score_items) + 0.6))
        y_pos = np.arange(len(score_items))[::-1]
        labels = [lbl for lbl, _ in score_items]
        values = [val for _, val in score_items]
        bax.barh(y_pos, [100] * len(values), height=0.5, color="#ECEFF1", zorder=1)
        for y, v in zip(y_pos, values):
            c_hex, _, _ = client_tier(v, "en")
            bax.barh(y, max(0, min(100, v)), height=0.5, color=c_hex, zorder=2)
            bax.text(min(100, max(0, v)) + 2, y, f"{v:.0f}", va="center", ha="left", fontsize=11, fontweight="bold", color="#263238")
        for x in (60, 80):
            bax.axvline(x, color="#B0BEC5", linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
        bax.set_yticks(y_pos)
        bax.set_yticklabels(labels, fontsize=11, color="#263238")
        bax.set_xlim(0, 112)
        bax.set_xticks([])
        for spine in bax.spines.values():
            spine.set_visible(False)
        bax.tick_params(left=False)
        bfig.tight_layout()
        return fig_to_rl_image(bfig, width_cm=15.5)
 
    def make_client_phase_timeline(phase_boxes):
        # phase_boxes: [(english_title, color_hex), ...] — English-only inside the
        # raster image on purpose. matplotlib's default font has no CJK glyphs and we
        # don't want a dependency on a Japanese font being installed on the server,
        # so Japanese labels/notes are placed as native PDF text just below this
        # image (see the small table right after) instead of inside the chart.
        n = len(phase_boxes)
        tfig, tax = plt.subplots(figsize=(15.5 / 2.2, 1.25))
        box_w, gap = 3.0, 0.6
        total_w = n * box_w + (n - 1) * gap
        x0 = -total_w / 2
        for i, (title, color_hex) in enumerate(phase_boxes):
            x = x0 + i * (box_w + gap)
            tax.add_patch(plt.Rectangle((x, 0), box_w, 1.0, facecolor=color_hex, alpha=0.15, edgecolor=color_hex, linewidth=1.6))
            tax.text(x + box_w / 2, 0.5, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#263238")
            if i < n - 1:
                tax.annotate("", xy=(x + box_w + gap - 0.05, 0.5), xytext=(x + box_w + 0.05, 0.5),
                             arrowprops=dict(arrowstyle="-|>", color="#90A4AE", lw=1.4))
        tax.set_xlim(x0 - 0.3, x0 + total_w + 0.3)
        tax.set_ylim(-0.15, 1.15)
        tax.axis("off")
        tfig.tight_layout()
        return fig_to_rl_image(tfig, width_cm=16)
 
    def generate_client_auto_comment(
        lang_code, overall_score, mobility_score, stability_score, symmetry_score, compensation_score,
        asymmetry_results, comparison_df, lumbar_compensation, pelvic_compensation, pelvic_rotation_rom
    ):
        # tab8のgenerate_squat_auto_commentの平易版。専門用語を避け、対象者本人が読んでも
        # 分かる言葉で下書きコメントを組み立てる。実測値ベースで動的に生成される。
        asym_flags = [(joint, value) for joint, value in asymmetry_results.items() if value > 15]
 
        if lang_code == "ja":
            if overall_score >= 80:
                lines = [f"今回の総合スコアは{overall_score:.0f}/100で、とても良い状態です。"]
            elif overall_score >= 60:
                lines = [f"今回の総合スコアは{overall_score:.0f}/100でした。全体的には悪くありませんが、いくつか気をつけたい点があります。"]
            else:
                lines = [f"今回の総合スコアは{overall_score:.0f}/100でした。いくつか改善していきたいポイントが見つかりました。"]
 
            if mobility_score >= 80:
                lines.append("しゃがむ深さ（可動域）はしっかり出せています。")
            else:
                lines.append("しゃがむ深さ（可動域）には、まだ伸びしろがあります。")
 
            if symmetry_score >= 80:
                lines.append("左右の動きもよく揃っていました。")
            elif asym_flags:
                joint_text = "・".join(JOINT_SIMPLE_JA.get(j, j) for j, _ in asym_flags)
                lines.append(f"{joint_text}を中心に、左右の動きにやや差が見られました。")
 
            if stability_score >= 80 and compensation_score >= 80:
                lines.append("動作中の姿勢も安定しており、腰や骨盤への負担も少なめです。")
            else:
                notes = []
                if stability_score < 80:
                    notes.append("動作中に骨盤が少し揺れやすい")
                if compensation_score < 80:
                    notes.append("しゃがむ・立ち上がる際に腰や骨盤が反りやすい")
                if notes:
                    lines.append("、また".join(notes) + "傾向が見られました。")
 
            lines.append("次回までに、下のおすすめアクションを無理のない範囲で続けてみましょう。")
            return "\n".join(lines)
        else:
            if overall_score >= 80:
                lines = [f"This check scored {overall_score:.0f}/100 overall — a great result."]
            elif overall_score >= 60:
                lines = [f"This check scored {overall_score:.0f}/100 overall. Things look reasonably good, with a few points worth keeping an eye on."]
            else:
                lines = [f"This check scored {overall_score:.0f}/100 overall. A few areas stood out that are worth working on."]
 
            if mobility_score >= 80:
                lines.append("Squat depth (mobility) looks solid.")
            else:
                lines.append("There's room to improve squat depth (mobility).")
 
            if symmetry_score >= 80:
                lines.append("The left and right sides moved very evenly.")
            elif asym_flags:
                joint_text = ", ".join(j for j, _ in asym_flags)
                lines.append(f"Some left-right difference was seen, mainly around the {joint_text}.")
 
            if stability_score >= 80 and compensation_score >= 80:
                lines.append("Posture stayed steady throughout, with little strain on the lower back or pelvis.")
            else:
                notes = []
                if stability_score < 80:
                    notes.append("some pelvic wobble during the movement")
                if compensation_score < 80:
                    notes.append("a tendency for the lower back/pelvis to arch while squatting")
                if notes:
                    lines.append("We noticed " + " and ".join(notes) + ".")
 
            lines.append("Try working through the recommended actions below at a comfortable pace before the next check.")
            return "\n".join(lines)
 
    st.markdown(f"#### {CUI['comment_heading']}")
    if "client_report_comment" not in st.session_state:
        st.session_state["client_report_comment"] = ""
    if st.button(CUI["auto_generate_button"], key="client_report_auto_comment_btn"):
        st.session_state["client_report_comment"] = gen_client_comment(
            client_lang_code, overall_score, squat_details,
            mobility_score, stability_score, symmetry_score, compensation_score
        )
    st.caption(CUI["auto_generate_caption"])
    client_comment = st.text_area(
        CUI["comment_label"],
        key="client_report_comment",
        height=150
    )

    st.markdown(f"#### {CUI['healthy_heading']}")
    include_healthy_diff = st.checkbox(CUI["healthy_include"], value=True, key="client_include_healthy_diff")
    if "client_healthy_diff_comment" not in st.session_state:
        st.session_state["client_healthy_diff_comment"] = ""
    if st.button(CUI["healthy_auto_button"], key="client_healthy_diff_auto_btn", disabled=not include_healthy_diff):
        st.session_state["client_healthy_diff_comment"] = generate_healthy_diff_comment(
            build_healthy_diff_items(comparison_df), client_lang_code
        )
    healthy_diff_comment = st.text_area(
        CUI["healthy_label"], key="client_healthy_diff_comment",
        height=130, disabled=not include_healthy_diff
    )
 
    if st.button(CUI["generate_button"], key="client_report_generate_btn"):
 
        from reportlab.platypus import PageBreak, HRFlowable
 
        # ---- 動的な所見の収集（実測値ベース） ----
        out_of_range_rows = comparison_df[comparison_df["Out_of_Range"]]
        asym_flags = [(joint, value) for joint, value in asymmetry_results.items() if value > 15]
 
        concern_flags = {
            "asymmetry": len(asym_flags) > 0,
            "range": len(out_of_range_rows) > 0,
            "compensation": (lumbar_compensation > 10) or (pelvic_compensation > 10) or (pelvic_rotation_rom > 10),
            "stability": stability_score < 60,
        }
 
        JL = JOINT_LABEL[client_lang_code]
 
        concern_items = []
        if concern_flags["compensation"]:
            if client_lang_code == "ja":
                concern_items.append((
                    "腰・骨盤が反りやすい" if lumbar_compensation > 10 else "骨盤が傾き／回旋しやすい",
                    f"しゃがむ・立ち上がる動きの中で、腰や骨盤が大きく動く場面が見られました"
                    f"(腰の反り {lumbar_compensation:.1f}°、骨盤の傾き {pelvic_compensation:.1f}°、"
                    f"骨盤の回旋 {pelvic_rotation_rom:.1f}°)。この状態が続くと、腰まわりへの負担が"
                    "蓄積しやすくなります。"
                ))
            else:
                concern_items.append((
                    "Lower back / pelvis compensation",
                    f"Noticeable lumbar and pelvic movement was observed during the squat "
                    f"(lumbar extension {lumbar_compensation:.1f}°, pelvic tilt {pelvic_compensation:.1f}°, "
                    f"pelvic rotation {pelvic_rotation_rom:.1f}°). Over time this can add strain around the lower back."
                ))
        if concern_flags["asymmetry"]:
            if client_lang_code == "ja":
                joint_text = "・".join(JOINT_SIMPLE_JA.get(joint, joint) for joint, _ in asym_flags)
                concern_items.append((
                    "左右差がある",
                    f"{joint_text}で、左右の動きの差が基準(15%)を超えていました。"
                    "片側に負担が偏っている可能性があります。"
                ))
            else:
                joint_text = ", ".join(joint for joint, _ in asym_flags)
                concern_items.append((
                    "Left-right difference",
                    f"The {joint_text} showed a left-right difference beyond the 15% guideline, "
                    "which may indicate uneven loading between sides."
                ))
        if concern_flags["range"]:
            if client_lang_code == "ja":
                range_text = "・".join(JL.get(v, v) for v in out_of_range_rows["Variable"].tolist())
                concern_items.append((
                    "可動域が基準の範囲外",
                    f"{range_text}が、一般的な正常範囲の外にありました。可動域の制限、"
                    "またはやや動きすぎている可能性があります。"
                ))
            else:
                range_text = ", ".join(JOINT_LABEL["en"].get(v, v) for v in out_of_range_rows["Variable"].tolist())
                concern_items.append((
                    "Range of motion outside reference",
                    f"{range_text} fell outside the typical healthy range, suggesting possible "
                    "restricted or excessive range of motion."
                ))
        if concern_flags["stability"]:
            if client_lang_code == "ja":
                concern_items.append((
                    "動作中のグラつき",
                    "しゃがむ・立ち上がる動作の中で、骨盤が横に揺れる場面がありました。"
                    "体幹やお尻まわりの筋力を使って、じっと支える意識をすると安定しやすくなります。"
                ))
            else:
                concern_items.append((
                    "Movement wobble",
                    "Some side-to-side pelvic movement was observed during the squat. "
                    "Engaging the core and hip muscles to hold steady can help improve stability."
                ))
        if len(concern_items) == 0:
            if client_lang_code == "ja":
                concern_items.append(("良い状態です", "今回のチェックでは、特に大きな気になるポイントはありませんでした。この調子を維持しましょう。"))
            else:
                concern_items.append(("Looking good", "No major concerns were found in this check. Keep up the good work."))
 
        # ---- アクション（気になるポイントに応じて選択、最大3件） ----
        action_pool_ja = [
            ("compensation", "毎日 10回", "お腹に軽く力を入れたまま、ゆっくりスクワット",
             "腰を反らさず、体幹で支える感覚をつかむ練習になります。"),
            ("asymmetry", "毎日 左右10回ずつ", "片足ずつのステップスクワット（浅めでOK）",
             "左右差を意識しながら、均等に負荷をかける練習になります。"),
            ("stability", "毎日 左右10秒ずつ", "片足立ち（つかまってOK）",
             "バランス感覚を養い、動作中のグラつきを減らします。"),
            ("range", "毎日 5回", "痛みのない範囲で、ゆっくり深くしゃがむ練習",
             "無理のない範囲で可動域を広げていく練習になります。"),
            ("default", "毎日 5秒×3回", "椅子に深く座り、背すじを伸ばしてキープ",
             "姿勢を保つための筋力を養います。"),
        ]
        action_pool_en = [
            ("compensation", "Daily x10", "Slow squats with gentle core engagement",
             "Builds the habit of supporting the movement with your core instead of arching your back."),
            ("asymmetry", "Daily x10/side", "Single-leg step squats (shallow is fine)",
             "Helps even out loading between the left and right sides."),
            ("stability", "Daily 10s/side", "Single-leg balance (holding on is fine)",
             "Builds balance and reduces wobble during movement."),
            ("range", "Daily x5", "Slow, pain-free deep squat practice",
             "Gradually improves range of motion within a comfortable limit."),
            ("default", "Daily 5s x3", "Sit tall in a chair and hold your posture",
             "Builds the postural strength needed to hold a good position."),
        ]
        action_pool = action_pool_ja if client_lang_code == "ja" else action_pool_en
        selected_actions = [a for a in action_pool if a[0] != "default" and concern_flags.get(a[0], False)]
        if len(selected_actions) == 0:
            selected_actions = [a for a in action_pool if a[0] == "default"]
        selected_actions = (selected_actions + [a for a in action_pool if a[0] == "default"])[:3]
 
        # ---- フェーズ別の一言メモ（実測値ベース） ----
        STATIC_PHASES_C = ["Standing", "Bottom"]
        STD_THRESHOLD_C = 2.0
        phase_std_flag = {p: False for p in STATIC_PHASES_C}
        for variable in ["pelvis_tilt", "pelvis_rotation", "lumbar_extension", "pelvis_list"]:
            var_row = phase_summary_df[phase_summary_df["Variable"] == variable]
            if len(var_row) == 0:
                continue
            for phase in STATIC_PHASES_C:
                std_v = var_row[f"{phase}_Std"].iloc[0]
                if pd.notna(std_v) and std_v > STD_THRESHOLD_C:
                    phase_std_flag[phase] = True
 
        # 図(画像)側は英語のみ。日本語ラベル・所見はネイティブPDFテキスト(下の表)で表示する。
        phase_titles_en = ["① Standing", "② Descending", "③ Bottom", "④ Ascending"]
        phase_colors = [
            "#2E7D32" if not phase_std_flag["Standing"] else "#B8860B",
            "#C62828" if lumbar_compensation > 10 else "#2E7D32",
            "#B8860B" if phase_std_flag["Bottom"] else "#2E7D32",
            "#B8860B" if len(asym_flags) > 0 else "#2E7D32",
        ]
        phase_boxes = list(zip(phase_titles_en, phase_colors))
 
        if client_lang_code == "ja":
            phase_titles_local = ["① 立つ", "② しゃがむ", "③ 最下点", "④ 立ち上がる"]
            phase_notes_local = [
                "立位は安定しています" if not phase_std_flag["Standing"] else "立位でやや不安定な様子がありました",
                "腰が反りやすい傾向があります" if lumbar_compensation > 10 else "スムーズにしゃがめています",
                "最下点でグラつきが見られました" if phase_std_flag["Bottom"] else "最下点は安定しています",
                "左右差が見られました" if len(asym_flags) > 0 else "安定して立ち上がれています",
            ]
        else:
            phase_titles_local = phase_titles_en
            phase_notes_local = [
                "Stable" if not phase_std_flag["Standing"] else "Slightly unstable",
                "Back tends to arch" if lumbar_compensation > 10 else "Smooth descent",
                "Some wobble observed" if phase_std_flag["Bottom"] else "Stable",
                "Left-right difference observed" if len(asym_flags) > 0 else "Stable, even rise",
            ]
 
        # ---- スタイル ----
        c_styles = getSampleStyleSheet()
        c_title_style = ParagraphStyle("CTitle", parent=c_styles["Title"], fontName=FONT_JP, fontSize=21, alignment=TA_CENTER, textColor=colors.white, spaceAfter=2)
        c_subtitle_style = ParagraphStyle("CSubtitle", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=10.5, alignment=TA_CENTER, textColor=colors.white)
        c_section_style = ParagraphStyle("CSection", parent=c_styles["Heading2"], fontName=FONT_JP, fontSize=13.5, textColor=colors.HexColor("#263238"), spaceBefore=9, spaceAfter=5)
        c_lead_style = ParagraphStyle("CLead", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=10.5, leading=16, textColor=colors.HexColor("#263238"), alignment=TA_CENTER, spaceAfter=4)
        c_body_style = ParagraphStyle("CBody", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=9.6, leading=14.5, textColor=colors.HexColor("#263238"), wordWrap="CJK" if client_lang_code == "ja" else None)
        c_small_muted_style = ParagraphStyle("CSmallMuted", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=8.3, leading=12.5, textColor=colors.HexColor("#607D8B"))
        c_card_title_style = ParagraphStyle("CCardTitle", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=10.5, textColor=colors.HexColor("#263238"), alignment=TA_CENTER)
        c_card_status_style = ParagraphStyle("CCardStatus", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=12, alignment=TA_CENTER)
        c_score_headline_style = ParagraphStyle("CScoreHeadline", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=12.5, alignment=TA_CENTER, textColor=colors.HexColor("#263238"), spaceBefore=8)
        c_footer_style = ParagraphStyle("CFooter", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=7.8, leading=11.5, textColor=colors.HexColor("#607D8B"), alignment=TA_CENTER)
        c_page_label_style = ParagraphStyle("CPageLabel", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=8, textColor=colors.HexColor("#607D8B"))
        c_action_head_style = ParagraphStyle("CActionHead", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=9.3, textColor=colors.white)
        c_action_body_style = ParagraphStyle("CActionBody", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=9.2, leading=13.5, textColor=colors.HexColor("#263238"))
        c_action_note_style = ParagraphStyle("CActionNote", parent=c_styles["Normal"], fontName=FONT_JP, fontSize=8.2, leading=12, textColor=colors.HexColor("#607D8B"))
 
        LINE_HEX_C = "#CFD8DC"
        BAND_C = colors.HexColor("#0D47A1")
        BLUE_C = colors.HexColor("#1565C0")
        BLUE_BG_C = "#E3F2FD"
 
        def c_tier_pack(score):
            return client_tier(score, client_lang_code)
 
        def make_client_card(label, score, desc):
            color_hex, bg_hex, tier_text = c_tier_pack(score)
            inner = Table(
                [
                    [Paragraph(label, c_card_title_style)],
                    [Spacer(1, 0.12 * cm)],
                    [Paragraph(f'<font color="{color_hex}"><b>{tier_text}</b></font>', c_card_status_style)],
                    [Spacer(1, 0.16 * cm)],
                    [Paragraph(desc, c_small_muted_style)],
                ],
                colWidths=[4.3 * cm]
            )
            inner.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg_hex)),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor(color_hex)),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            return inner
 
        if client_lang_code == "ja":
            card_data = [
                ("可動域", mobility_score, "しゃがむ深さは十分に出ています。" if mobility_score >= 80 else "しゃがむ深さに、もう少し伸びしろがあります。"),
                ("安定性", stability_score, "動作中の骨盤は落ち着いています。" if stability_score >= 80 else "動作中に骨盤が少し揺れる傾向があります。"),
                ("左右差", symmetry_score, "左右の動きはよく揃っています。" if symmetry_score >= 80 else "左右で動きの差がやや見られます。"),
                ("姿勢のクセ", compensation_score, "腰・骨盤の反りは少なめです。" if compensation_score >= 80 else "しゃがみ立ちの中で、腰や骨盤が反りやすい傾向があります。"),
            ]
        else:
            card_data = [
                ("Mobility", mobility_score, "Good squat depth." if mobility_score >= 80 else "There is room to deepen the squat further."),
                ("Stability", stability_score, "The pelvis stays steady during the movement." if stability_score >= 80 else "Some pelvic wobble was observed during the movement."),
                ("Symmetry", symmetry_score, "Left and right sides move very evenly." if symmetry_score >= 80 else "Some left-right difference was observed."),
                ("Posture Habit", compensation_score, "Minimal lower-back/pelvis compensation." if compensation_score >= 80 else "The lower back and pelvis tend to arch during the squat."),
            ]
 
        elements_c = []
 
        band = Table(
            [[Paragraph(
                "あなたのスクワットチェック結果" if client_lang_code == "ja" else "Your Squat Check Results",
                c_title_style
            )],
                [Paragraph(
                    (f"対象者：{client_subject_name or '-'}　｜　測定日：{client_exam_date or '-'}　｜　検者：{client_examiner_name or '-'}"
                     if client_lang_code == "ja" else
                     f"Subject: {client_subject_name or '-'}  |  Exam Date: {client_exam_date or '-'}  |  Examiner: {client_examiner_name or '-'}"),
                    c_subtitle_style
                )]],
            colWidths=[19 * cm]
        )
        band.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BAND_C),
            ("TOPPADDING", (0, 0), (0, 0), 14),
            ("BOTTOMPADDING", (0, 0), (0, 0), 2),
            ("TOPPADDING", (0, 1), (0, 1), 2),
            ("BOTTOMPADDING", (0, 1), (0, 1), 14),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        elements_c.append(band)
        elements_c.append(Spacer(1, 0.5 * cm))
 
        gauge_color_hex, _, gauge_tier_label = c_tier_pack(overall_score)
        gauge_img_c = make_client_gauge(overall_score, gauge_color_hex)
        gauge_table_c = Table([[gauge_img_c]], colWidths=[19 * cm])
        gauge_table_c.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        elements_c.append(gauge_table_c)
 
        if client_lang_code == "ja":
            elements_c.append(Paragraph(f"総合評価：<b>{gauge_tier_label}</b>", c_score_headline_style))
            elements_c.append(Paragraph(
                "スクワットの動き全体を、可動域・安定性・左右差・姿勢のクセの4つの視点でチェックしました。",
                c_lead_style
            ))
        else:
            elements_c.append(Paragraph(f"Overall: <b>{gauge_tier_label}</b>", c_score_headline_style))
            elements_c.append(Paragraph(
                "Your squat was checked across four areas: mobility, stability, symmetry, and posture habits.",
                c_lead_style
            ))
 
        elements_c.append(Spacer(1, 0.45 * cm))
        elements_c.append(Paragraph("4つのポイント" if client_lang_code == "ja" else "Four Key Areas", c_section_style))
 
        cards_row_c = Table([[make_client_card(*c) for c in card_data]], colWidths=[4.75 * cm] * 4)
        cards_row_c.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ]))
        elements_c.append(cards_row_c)
        elements_c.append(Spacer(1, 0.4 * cm))
 
        elements_c.append(Paragraph(
            "4つのスコアを見比べる" if client_lang_code == "ja" else "Comparing the Four Scores",
            c_section_style
        ))
        elements_c.append(Paragraph(
            ("点線は「この調子で(60点)」「良好(80点)」の目安ラインです。"
             if client_lang_code == "ja" else
             "The dotted lines mark the 60 (“keep it up”) and 80 (“good”) reference points."),
            c_body_style
        ))
        elements_c.append(Spacer(1, 0.12 * cm))
        score_bar_labels = ["Mobility", "Stability", "Symmetry", "Posture"]
        bars_img_c = make_client_score_bars(list(zip(score_bar_labels, [mobility_score, stability_score, symmetry_score, compensation_score])))
        bars_table_c = Table([[bars_img_c]], colWidths=[19 * cm])
        bars_table_c.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        elements_c.append(bars_table_c)
 
        elements_c.append(Spacer(1, 0.25 * cm))
        elements_c.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor(LINE_HEX_C)))
        elements_c.append(Spacer(1, 0.12 * cm))
        elements_c.append(Paragraph(
            "続きは次のページで、動きの流れとおすすめアクションをご紹介します。" if client_lang_code == "ja"
            else "Continued on the next page: movement flow and recommended actions.",
            c_page_label_style
        ))
        elements_c.append(PageBreak())
 
        elements_c.append(Paragraph("動きの流れをチェック" if client_lang_code == "ja" else "Movement Flow", c_section_style))
        elements_c.append(Paragraph(
            ("スクワットの動作を4つの場面に分けてみると、どこで体に負担がかかりやすいかが見えてきます。"
             if client_lang_code == "ja" else
             "Breaking the squat into four phases makes it easier to see where load tends to build up."),
            c_body_style
        ))
        elements_c.append(Spacer(1, 0.15 * cm))
        timeline_img_c = make_client_phase_timeline(phase_boxes)
        timeline_table_c = Table([[timeline_img_c]], colWidths=[19 * cm])
        timeline_table_c.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        elements_c.append(timeline_table_c)
        elements_c.append(Spacer(1, 0.15 * cm))
 
        phase_note_row_titles = [
            Paragraph(f"<font color='{phase_colors[i]}'><b>{phase_titles_local[i]}</b></font>", c_small_muted_style)
            for i in range(4)
        ]
        phase_note_row_notes = [
            Paragraph(phase_notes_local[i], c_small_muted_style)
            for i in range(4)
        ]
        phase_note_table = Table([phase_note_row_titles, phase_note_row_notes], colWidths=[4.75 * cm] * 4)
        phase_note_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (0, 0), 2),
        ]))
        elements_c.append(phase_note_table)
        elements_c.append(Spacer(1, 0.22 * cm))
 
        elements_c.append(Paragraph("気になるポイント" if client_lang_code == "ja" else "Points to Note", c_section_style))
        for title, desc in concern_items:
            row_c = Table(
                [[Paragraph(f"<font color='#C62828'><b>●</b></font>  <b>{title}</b>", c_action_body_style),
                  Paragraph(desc, c_action_body_style)]],
                colWidths=[4.4 * cm, 14.6 * cm]
            )
            row_c.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            elements_c.append(row_c)
        elements_c.append(Spacer(1, 0.16 * cm))
 
        elements_c.append(Paragraph(CUI["comment_heading"], c_section_style))
        comment_display = client_comment.strip() if client_comment and client_comment.strip() else (
            "(記入なし)" if client_lang_code == "ja" else "(No comment entered)"
        )
        comment_html = escape(comment_display).replace("\n", "<br/>")
        elements_c.append(Paragraph(comment_html, c_body_style))
        elements_c.append(Spacer(1, 0.16 * cm))

        if include_healthy_diff:
            healthy_items = build_healthy_diff_items(comparison_df)
            elements_c.append(Paragraph(CUI["healthy_heading"], c_section_style))

            if healthy_items:
                hdr = (["項目", "あなた", "正常範囲", "差"] if client_lang_code == "ja"
                       else ["Item", "You", "Reference", "Diff"])
                h_rows = [hdr]
                range_sep = "〜" if client_lang_code == "ja" else "–"
                for it in healthy_items:
                    sign = "-" if it["direction"] == "low" else "+"
                    h_rows.append([
                        JOINT_LABEL[client_lang_code].get(it["var"], it["var"]),
                        f"{it['value']:.1f}°",
                        f"{it['lo']:.0f}{range_sep}{it['hi']:.0f}°",
                        f"{sign}{it['diff']:.1f}°",
                    ])
                h_table = Table(h_rows, colWidths=[6 * cm, 3.5 * cm, 5 * cm, 4.5 * cm])
                h_table.setStyle(TableStyle([
                    ("FONTNAME", (0, 0), (-1, -1), FONT_JP),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#78909C")),
                    ("TEXTCOLOR", (0, 1), (-2, -1), colors.HexColor("#263238")),
                    ("TEXTCOLOR", (-1, 1), (-1, -1), colors.HexColor("#C62828")),
                    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE_HEX_C)),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ]))
                elements_c.append(h_table)
                elements_c.append(Spacer(1, 0.12 * cm))

            # 手入力が空なら自動文を使う
            h_text = (healthy_diff_comment.strip() if healthy_diff_comment and healthy_diff_comment.strip()
                      else generate_healthy_diff_comment(healthy_items, client_lang_code))
            elements_c.append(Paragraph(escape(h_text).replace("\n", "<br/>"), c_body_style))
            elements_c.append(Spacer(1, 0.16 * cm))
 
        elements_c.append(Paragraph(
            "おすすめのアクション（今週から）" if client_lang_code == "ja" else "Recommended Actions (Starting This Week)",
            c_section_style
        ))
        action_rows_c = [[
            Paragraph("回数の目安" if client_lang_code == "ja" else "Frequency", c_action_head_style),
            Paragraph("やること" if client_lang_code == "ja" else "What to Do", c_action_head_style),
            Paragraph("ねらい" if client_lang_code == "ja" else "Why", c_action_head_style),
        ]]
        for _, freq, what, why in selected_actions:
            action_rows_c.append([freq, Paragraph(what, c_action_body_style), Paragraph(why, c_action_note_style)])
        action_table_c = Table(action_rows_c, colWidths=[3.2 * cm, 8.4 * cm, 7.4 * cm])
        action_table_c.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), FONT_JP),
            ("FONTSIZE", (0, 0), (-1, -1), 9.2),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (0, 0), (0, -1), "CENTER"),
            ("BACKGROUND", (0, 0), (-1, 0), BLUE_C),
            ("BACKGROUND", (0, 1), (0, -1), colors.HexColor(BLUE_BG_C)),
            ("TEXTCOLOR", (0, 1), (0, -1), BLUE_C),
            ("LINEBELOW", (0, 0), (-1, -2), 0.5, colors.HexColor(LINE_HEX_C)),
            ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor(LINE_HEX_C)),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ]))
        elements_c.append(action_table_c)
        elements_c.append(Spacer(1, 0.16 * cm))
 
        detail_heading_c = Paragraph(
            "参考：今回の測定値（くわしく知りたい方向け）" if client_lang_code == "ja" else "Reference: Measured Values (For Those Who Want Detail)",
            c_section_style
        )
        if client_lang_code == "ja":
            detail_rows_c = [["項目", "測定値", "備考"]]
        else:
            detail_rows_c = [["Item", "Value", "Note"]]
 
        def in_range_note(var):
            row = comparison_df[comparison_df["Variable"] == var]
            if len(row) == 0:
                return "-"
            out = bool(row["Out_of_Range"].iloc[0])
            if client_lang_code == "ja":
                return "正常範囲外" if out else "正常範囲内"
            return "Outside reference" if out else "Within reference"
 
        # 左右を1行にまとめて表示（立位からの可動量）
        for joint_key, (var_r, var_l) in JOINT_PAIRS.items():
            rows_rl = [comparison_df[comparison_df["Variable"] == v] for v in (var_r, var_l)]
            if any(len(x) == 0 for x in rows_rl):
                continue
            val_r, val_l = (x["Subject_ROM"].iloc[0] for x in rows_rl)
            if client_lang_code == "ja":
                label = f"{JOINT_SIMPLE_JA.get(joint_key, joint_key)}（右／左）"
                note = f"右: {in_range_note(var_r)} ／ 左: {in_range_note(var_l)}"
            else:
                label = f"{joint_key} (R / L)"
                note = f"R: {in_range_note(var_r)} / L: {in_range_note(var_l)}"
            detail_rows_c.append([label, f"{val_r:.1f}° / {val_l:.1f}°", note])
        detail_rows_c.append([
            JOINT_LABEL[client_lang_code]["lumbar_extension"], f"{lumbar_compensation:.1f}°",
            ("やや大きめ" if lumbar_compensation > 10 else "少なめ") if client_lang_code == "ja" else ("Somewhat large" if lumbar_compensation > 10 else "Small")
        ])
        detail_rows_c.append([
            JOINT_LABEL[client_lang_code]["pelvis_tilt"], f"{pelvic_compensation:.1f}°",
            ("やや大きめ" if pelvic_compensation > 10 else "少なめ") if client_lang_code == "ja" else ("Somewhat large" if pelvic_compensation > 10 else "Small")
        ])
        detail_rows_c.append([
            JOINT_LABEL[client_lang_code]["pelvis_rotation"], f"{pelvic_rotation_rom:.1f}°",
            ("やや大きめ" if pelvic_rotation_rom > 10 else "少なめ") if client_lang_code == "ja" else ("Somewhat large" if pelvic_rotation_rom > 10 else "Small")
        ])
 
        detail_table_c = Table(detail_rows_c, colWidths=[6 * cm, 4 * cm, 9 * cm])
        detail_table_c.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), FONT_JP),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#78909C")),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#607D8B")),
            ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.HexColor(LINE_HEX_C)),
            ("TOPPADDING", (0, 0), (-1, -1), 2.8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ]))
        elements_c.append(KeepTogether([detail_heading_c, detail_table_c]))
        elements_c.append(Spacer(1, 0.16 * cm))
 
        elements_c.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor(LINE_HEX_C)))
        elements_c.append(Spacer(1, 0.12 * cm))
        elements_c.append(Paragraph(
            ("このレポートはスマートフォンの動画をもとにした簡易チェックの結果であり、医学的な診断ではありません。"
             "痛みや強い違和感がある場合は、無理をせず医療・専門家にご相談ください。")
            if client_lang_code == "ja" else
            ("This report is based on a simplified check from smartphone video and is not a medical diagnosis. "
             "If you experience pain or significant discomfort, please consult a healthcare professional."),
            c_footer_style
        ))
        def draw_client_bg(canvas, doc_):
            canvas.saveState()
            canvas.setFillColor(colors.HexColor("#FAFAFA"))
            canvas.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
            canvas.restoreState()
 
        # ページ数は「気になるポイント」の件数やコメントの長さによって変わるため、
        # 固定の「1/2」を書く代わりに、実際の総ページ数を描画時に計算してfooterに描く。
        from reportlab.pdfgen import canvas as canvas_module
 
        class _ClientReportNumberedCanvas(canvas_module.Canvas):
            def __init__(self, *args, **kwargs):
                canvas_module.Canvas.__init__(self, *args, **kwargs)
                self._saved_page_states = []
 
            def showPage(self):
                self._saved_page_states.append(dict(self.__dict__))
                self._startPage()
 
            def save(self):
                total_pages = len(self._saved_page_states)
                for state in self._saved_page_states:
                    self.__dict__.update(state)
                    self._draw_totalized_page_number(total_pages)
                    canvas_module.Canvas.showPage(self)
                canvas_module.Canvas.save(self)
 
            def _draw_totalized_page_number(self, total_pages):
                self.setFont(FONT_JP, 8)
                self.setFillColor(colors.HexColor("#607D8B"))
                self.drawString(1.6 * cm, 1.0 * cm, f"{self._pageNumber} / {total_pages}")
 
        client_report_buffer = BytesIO()
        client_doc = SimpleDocTemplate(
            client_report_buffer,
            pagesize=A4,
            topMargin=1.4 * cm, bottomMargin=1.4 * cm,
            leftMargin=1.6 * cm, rightMargin=1.6 * cm
        )
        client_doc.build(
            elements_c,
            onFirstPage=draw_client_bg,
            onLaterPages=draw_client_bg,
            canvasmaker=_ClientReportNumberedCanvas
        )
 
        st.download_button(
            CUI["download_label"],
            data=client_report_buffer.getvalue(),
            file_name="Squat_Client_Report.pdf",
            mime="application/pdf",
            key="client_report_download_btn"
        )
        st.success(CUI["success_message"])

# =========================
# Snowflake にデータを保存（同意がある場合のみ）
# =========================
from snowflake_store import render_save_from_page
with tab1:
    render_save_from_page(globals(), "Squat", [
        "overall_score", "mobility_score", "stability_score", "symmetry_score",
        "compensation_score", "hip_rom", "knee_rom", "ankle_rom",
    ])
 
