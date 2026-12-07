"""Generate 300-DPI presentation PNG charts directly from exported CSV tables and verified datasets."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
TABLES_DIR = ROOT_DIR / "results" / "presentation" / "tables"
CHARTS_DIR = ROOT_DIR / "results" / "presentation" / "charts"

BOC_COLOR = "#C0392B"
FED_COLOR = "#1F618D"
COMMS_COLOR = "#117864"
MACRO_COLOR = "#5D6D7E"
PRIOR_COLOR = "#7F8C8D"
HIGHLIGHT_COLOR = "#D68910"
PIVOT_SHADE = "#FADBD8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 9.2,
    "figure.titlesize": 14.5,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save_fig(fig: plt.Figure, filename: str) -> None:
    """Save figure tightly at 300 DPI and release memory cleanly."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CHARTS_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path.relative_to(ROOT_DIR)}")


def _style_grid(ax: plt.Axes, axis: str = "x") -> None:
    """Apply subtle background gridlines below plot artists."""
    ax.set_axisbelow(True)
    ax.grid(axis=axis, alpha=0.25, linestyle="-", linewidth=0.6)


def make_fig1_intro(comp: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Fig 1 (Intro Slides 1 & 3): Policy rate eras, class balance, and discrete bps steps."""
    comp = comp.copy()
    comp["date_dt"] = pd.to_datetime(comp["date"])

    fig = plt.figure(figsize=(15.0, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.23)

    # Panel A: Policy Rate Timeline (2001-2026)
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axvspan(pd.Timestamp("2001-01-01"), pd.Timestamp("2008-12-31"), color="#EBF5FB", alpha=0.55)
    ax_top.axvspan(pd.Timestamp("2009-01-01"), pd.Timestamp("2019-12-31"), color="#F4F6F7", alpha=0.85)
    ax_top.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2026-11-15"), color="#FEF5E7", alpha=0.75)

    for bank, color, label in [("BoC", BOC_COLOR, "Bank of Canada (BoC)"), ("Fed", FED_COLOR, "Federal Reserve (Fed)")]:
        sub = comp[comp["central_bank"] == bank].sort_values("date_dt")
        ax_top.step(sub["date_dt"], sub["policy_rate"], where="post", color=color, linewidth=2.2, label=label)

    ax_top.axvline(pd.Timestamp("2020-01-01"), color="#2C3E50", linestyle="--", linewidth=1.4)
    ax_top.text(pd.Timestamp("2005-03-01"), 6.15, "2001–2008: Active Cycles\n(~42–44% Hold)", ha="center", fontsize=9.2, color="#2C3E50")
    ax_top.text(pd.Timestamp("2014-06-01"), 6.15, "2009–2019: Low-Rate Era\n(~85–86% Hold | ~1.6% Avg Infl.)", ha="center", fontsize=9.2, color="#2C3E50")
    ax_top.text(pd.Timestamp("2023-06-01"), 6.15, "2020–2026: Out-of-Sample Test\n(COVID Cuts -> Inflation Hikes -> Turns)", ha="center", fontsize=9.2, fontweight="bold", color="#7E5109")

    ax_top.set_title("A. Official Policy Rates & Economic Eras (2001–2026): Training History vs. Out-of-Sample Test")
    ax_top.set_ylabel("Policy Rate (%)")
    ax_top.set_ylim(-0.2, 7.05)
    ax_top.set_xlim(pd.Timestamp("2000-10-01"), pd.Timestamp("2026-12-15"))
    ax_top.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _style_grid(ax_top, "y")
    # Place legend cleanly in open empty gap between 2010 and 2016 above low rates
    ax_top.legend(loc="center", bbox_to_anchor=(0.49, 0.49), frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Class Imbalance (Separated BoC vs Fed)
    ax_b = fig.add_subplot(gs[1, 0])
    classes = ["decrease_count", "maintain_count", "increase_count"]
    class_labels = ["Decrease (Cut)", "Maintain (Hold)", "Increase (Hike)"]
    x = np.arange(len(class_labels))
    width = 0.35

    for bank, color, offset in [("BoC", BOC_COLOR, -width / 2), ("Fed", FED_COLOR, width / 2)]:
        row = summary[summary["central_bank"] == bank].iloc[0]
        total = int(row["total_decisions"])
        pcts = [100.0 * row[c] / total for c in classes]
        counts = [int(row[c]) for c in classes]
        bars = ax_b.bar(x + offset, pcts, width, color=color, alpha=0.9, label=f"{bank} (n={total})")
        for bar, cnt, pct in zip(bars, counts, pcts):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.4,
                f"{pct:.1f}%\n({cnt})",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1C2833",
            )

    ax_b.set_title("B. Target Class Imbalance (~65–66% Maintain)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(class_labels)
    ax_b.set_ylabel("Share of Meetings (%)")
    ax_b.set_ylim(0, 82)
    _style_grid(ax_b, "y")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white")

    # Panel C: Discrete bps Grid (Why Classification > Regression)
    ax_c = fig.add_subplot(gs[1, 1])
    bps_bins = ["-75\nor Less", "-50\nbps", "-25\nbps", "0 bps\n(Hold)", "+25\nbps", "+50\nbps", "+75 /\n+100"]

    def _bin_series(series: pd.Series) -> list[float]:
        r = series.round(2)
        tot = len(r)
        counts = [
            int((r <= -75).sum()),
            int((r == -50).sum()),
            int((r == -25).sum()),
            int((r.abs() < 1e-6).sum()),
            int((r == 25).sum()),
            int((r == 50).sum()),
            int((r >= 75).sum()),
        ]
        return [100.0 * c / tot for c in counts]

    x_bps = np.arange(len(bps_bins))
    w_bps = 0.37
    for idx_b, (bank, color, offset) in enumerate([("BoC", BOC_COLOR, -w_bps / 2), ("Fed", FED_COLOR, w_bps / 2)]):
        sub = comp[comp["central_bank"] == bank]
        vals = _bin_series(sub["rate_change_bps"])
        bars = ax_c.bar(x_bps + offset, vals, w_bps, color=color, alpha=0.9, label=bank)
        for j, (bar, v) in enumerate(zip(bars, vals)):
            if v > 0:
                # Stagger slight vertical lift for tiny adjacent bars so labels never touch
                extra_y = 3.3 if (j in (0, 5, 6) and idx_b == 1) else 1.2
                lbl = f"{v:.0f}%" if j == 3 else f"{v:.1f}"
                ax_c.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + extra_y,
                    lbl,
                    ha="center", va="bottom", fontsize=7.9, fontweight="bold" if j == 3 else "normal", color="#1C2833",
                )

    ax_c.set_title("C. Why Not Regression? Moves Happen in Discrete 25 bps Steps (%)")
    ax_c.set_xticks(x_bps)
    ax_c.set_xticklabels(bps_bins, fontsize=8.4)
    ax_c.set_ylabel("Share of Meetings (%)")
    ax_c.set_ylim(0, 80)
    _style_grid(ax_c, "y")
    ax_c.text(
        0.97, 0.92,
        "Regression averages predict\nunreal moves like +10 bps\nand hide cut/hold/hike odds.",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=8.7,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF9E7", edgecolor=HIGHLIGHT_COLOR, alpha=0.95),
    )

    fig.suptitle("BoC & Fed Decision Dataset Overview (Jan 2001 – Oct 2026 | Strictly Separated)", y=0.985)
    _save_fig(fig, "fig1_intro_rate_timeline_and_classes.png")


def make_fig2_guardrail_diagram() -> None:
    """Fig 2 (Intro Slide 4): Causal anti-leakage timeline for a single meeting window."""
    fig, ax = plt.subplots(figsize=(14.0, 5.8))
    ax.set_xlim(-6, 120)
    ax.set_ylim(0, 10.4)
    ax.axis("off")

    t_prev, t_curr = 26, 96
    for xpos, title, sub in [
        (t_prev, "Previous Meeting (t - 1)", "prev_rate, days_since_prev,\nPrior Policy Statement"),
        (t_curr, "Upcoming Decision (t)", "Target to Predict:\n[P(dec), P(hold), P(inc)]"),
    ]:
        ax.axvline(xpos, ymin=0.10, ymax=0.84, color="#2C3E50", linestyle="--", linewidth=1.6, zorder=1)
        ax.text(xpos, 9.0, title, ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#1C2833")
        ax.text(xpos, 0.55, sub, ha="center", va="top", fontsize=9.2, color="#34495E")

    # Track 1: Official Policy Rates (BIS d+1)
    y1 = 7.25
    ax.plot([20, t_curr + 12], [y1, y1], color="#D5D8DC", linewidth=4, solid_capstyle="round", zorder=2)
    ax.scatter([t_prev, t_curr, t_curr + 3.2], [y1, y1, y1], s=[120, 120, 95], color=[FED_COLOR, "#95A5A6", BOC_COLOR], zorder=5)
    ax.text(-4, y1, "1. Policy Rates\n(BIS Daily)", fontweight="bold", fontsize=10.2, va="center", ha="left", color=FED_COLOR)
    ax.text(t_prev + 2.2, y1 + 0.35, "Prior effective rate known", fontsize=9.2, color="#2C3E50")
    ax.annotate(
        "BIS d+1 effective rate used for\nground truth ONLY after decision t",
        xy=(t_curr + 3.2, y1 + 0.14), xytext=(t_curr - 32, y1 + 1.05),
        arrowprops=dict(arrowstyle="->", color=BOC_COLOR, lw=1.4),
        fontsize=8.9, fontweight="bold", color=BOC_COLOR,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.9),
    )

    # Track 2: Macro Indicators (+2m / +6m lag)
    y2 = 4.75
    ax.barh(y2, width=63, left=t_prev - 2, height=0.9, color="#AED6F1", edgecolor=FED_COLOR, linewidth=1.4, zorder=3)
    ax.barh(y2, width=9.5, left=t_curr - 8, height=0.9, color="#FADBD8", edgecolor=BOC_COLOR, linewidth=1.4, hatch="//", zorder=3)
    ax.text(-4, y2, "2. 6 Macro Factors\n(+2m / +6m Lags)", fontweight="bold", fontsize=10.2, va="center", ha="left", color=FED_COLOR)
    ax.text(t_prev + 29, y2, "Only reports with available_date <= decision_date", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#154360", zorder=4)
    ax.text(
        t_curr - 3.2, y2 - 0.80, "Blocked recent months\n(+2m monthly / +6m quarterly lag)",
        ha="center", va="top", fontsize=8.4, color=BOC_COLOR, zorder=6,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.92),
    )

    # Track 3: Communications (prev_date <= doc_date < decision_date)
    y3 = 2.15
    ax.barh(y3, width=68.5, left=t_prev, height=1.05, color="#A9DFBF", edgecolor=COMMS_COLOR, linewidth=1.4, zorder=3)
    # Place speech dots cleanly along bottom rim of Track 3 bar so label never touches a dot
    ax.scatter([t_prev + 11, t_prev + 28, t_prev + 45, t_prev + 60], [y3 - 0.34] * 4, color=COMMS_COLOR, s=42, zorder=5)
    ax.text(-4, y3, "3. Statements &\nSpeeches (NLP)", fontweight="bold", fontsize=10.2, va="center", ha="left", color=COMMS_COLOR)
    ax.text(
        t_prev + 34.2, y3 + 0.14, "Prior statement + speeches strictly BEFORE decision day (doc_date < t)",
        ha="center", va="center", fontsize=8.9, fontweight="bold", color="#0E6251", zorder=6,
    )
    ax.text(t_curr + 2.0, y3, "New statement\nexcluded for t", ha="left", va="center", fontsize=8.8, fontweight="bold", color=BOC_COLOR)

    fig.suptitle("How We Prevent Data Leakage: Strictly Causal Window for Every Meeting Prediction", y=0.98)
    _save_fig(fig, "fig2_intro_guardrail_timeline.png")


def make_fig_part2_classifier_tradeoffs(part2: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Fig Part 2 (Teammates' Model Presentation): 4-classifier comparison separated by bank."""
    sub = part2[part2["feature_configuration"].isin(["all_factors", "all_factors_plus_sentiment"])].copy()
    classifiers = ["lightgbm", "logistic", "xgboost", "ordinal_probit"]
    clf_labels = ["LightGBM", "Logistic", "XGBoost", "Ordinal Probit"]

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.6), sharex="col")
    plt.subplots_adjust(hspace=0.34, wspace=0.23, top=0.86)

    for row_idx, bank in enumerate(["BoC", "Fed"]):
        prior = summary[summary["central_bank"] == bank].iloc[0]
        bank_df = sub[sub["central_bank"] == bank]
        x = np.arange(len(classifiers))
        w = 0.36

        metrics_spec = [
            ("brier", "Brier Score (Lower = Better)", prior["baseline_prior_brier"], 0.92),
            ("log_loss", "Log-Loss (Lower = Better)", prior["baseline_prior_log_loss"], 5.45),
            ("macro_f1", "Macro-F1 (Higher = Better)", prior["baseline_prior_macro_f1"], 0.88),
        ]

        for col_idx, (col_name, title, prior_val, ylim_max) in enumerate(metrics_spec):
            ax = axes[row_idx, col_idx]
            vals_macro = [float(bank_df[(bank_df["classifier"] == c) & (bank_df["feature_configuration"] == "all_factors")][col_name].iloc[0]) for c in classifiers]
            vals_comms = [float(bank_df[(bank_df["classifier"] == c) & (bank_df["feature_configuration"] == "all_factors_plus_sentiment")][col_name].iloc[0]) for c in classifiers]

            b1 = ax.bar(x - w / 2, vals_macro, w, color=MACRO_COLOR, label="All 6 Macro Factors (38 feats)")
            b2 = ax.bar(x + w / 2, vals_comms, w, color=BOC_COLOR if bank == "BoC" else FED_COLOR, label=f"{bank}: All 6 + Comms (49 feats)")
            ax.axhline(prior_val, color=PRIOR_COLOR, linestyle="--", linewidth=1.3, label="Historical Prior Baseline (dashed)")

            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, h + ylim_max * 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=8.1)

            if row_idx == 0:
                ax.set_title(title)
            if col_idx == 0:
                ax.set_ylabel(f"{bank} (n={int(bank_df['n_test'].iloc[0])})", fontweight="bold", fontsize=11.5)
            ax.set_xticks(x)
            ax.set_xticklabels(clf_labels, rotation=15, ha="right")
            ax.set_ylim(0, ylim_max)
            _style_grid(ax, "y")

            # Clean non-overlapping callouts on Log-Loss column
            if col_idx == 1 and row_idx == 0:
                ax.annotate(
                    "XGB hugs prior\n(std=0.17, F1~0.49)",
                    xy=(2.0, 1.05), xytext=(1.75, 2.25),
                    arrowprops=dict(arrowstyle="->", color="#34495E", lw=1.1),
                    ha="center", fontsize=8.0, color="#34495E",
                )
                ax.text(2.85, 3.35, "Unregularized Probit\noverfits 38–49 feats", ha="center", fontsize=8.0, color=BOC_COLOR, fontweight="bold")
            if col_idx == 1 and row_idx == 1:
                ax.annotate(
                    "Unregularized Probit\nblows up on collinearity",
                    xy=(2.76, 3.65), xytext=(1.45, 3.65),
                    arrowprops=dict(arrowstyle="->", color=BOC_COLOR, lw=1.1),
                    ha="center", fontsize=8.0, color=BOC_COLOR, fontweight="bold",
                )

    handles = [
        mpatches.Patch(color=MACRO_COLOR, label="All 6 Macro Factors (38 feats)"),
        mpatches.Patch(color=BOC_COLOR, label="BoC + Comms (49 feats)"),
        mpatches.Patch(color=FED_COLOR, label="Fed + Comms (49 feats)"),
        plt.Line2D([0], [0], color=PRIOR_COLOR, linestyle="--", linewidth=1.4, label="Historical Prior Baseline"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4, frameon=True, facecolor="white")
    fig.suptitle("Part 2 Model Presentation: Classifier Family Tradeoffs Across Separated BoC & Fed (2020–2026)", y=0.985)
    _save_fig(fig, "fig_models_classifier_tradeoffs.png")


def make_fig3_rq1(rq1: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Fig 3 (Part 3 Slide 6 — RQ1): Best standalone macro factors vs all_factors per bank."""
    order_cfgs = [
        "all_factors",
        "standalone_unemployment",
        "standalone_bond_yield",
        "standalone_inflation",
        "standalone_housing",
        "standalone_stock_market",
        "standalone_gdp",
    ]
    labels_map = {
        "all_factors": "All 6 Macro Factors",
        "standalone_unemployment": "Unemployment",
        "standalone_bond_yield": "Bond Yield",
        "standalone_inflation": "Inflation",
        "standalone_housing": "Housing",
        "standalone_stock_market": "Stock Market",
        "standalone_gdp": "GDP (+6m Lag)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2), sharey="row")
    plt.subplots_adjust(hspace=0.38, wspace=0.18, bottom=0.14)

    for row_idx, (bank, accent) in enumerate([("BoC", BOC_COLOR), ("Fed", FED_COLOR)]):
        prior = summary[summary["central_bank"] == bank].iloc[0]
        lgb = rq1[(rq1["central_bank"] == bank) & (rq1["classifier"] == "lightgbm")].set_index("feature_configuration")
        standalone_sorted = lgb.loc[[c for c in order_cfgs if c != "all_factors"]].sort_values("brier", ascending=False).index.tolist()
        y_cfgs = standalone_sorted + ["all_factors"]
        y_labels = [labels_map[c] for c in y_cfgs]
        y_pos = np.arange(len(y_cfgs))

        # Left Panel: Brier Score (Lower = Better)
        ax_l = axes[row_idx, 0]
        briers = [float(lgb.loc[c, "brier"]) for c in y_cfgs]
        colors_l = [HIGHLIGHT_COLOR if c == "all_factors" else accent for c in y_cfgs]
        bars_l = ax_l.barh(y_pos, briers, height=0.58, color=colors_l, alpha=0.92)
        ax_l.axvline(float(prior["baseline_prior_brier"]), color=PRIOR_COLOR, linestyle="--", linewidth=1.6,
                     label=f"Historical Prior ({prior['baseline_prior_brier']:.3f})")
        for bar, val in zip(bars_l, briers):
            ax_l.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.9, fontweight="bold")

        if bank == "Fed":
            by_probit = float(rq1[(rq1["central_bank"] == "Fed") & (rq1["classifier"] == "ordinal_probit") & (rq1["feature_configuration"] == "standalone_bond_yield")]["brier"].iloc[0])
            inf_log = float(rq1[(rq1["central_bank"] == "Fed") & (rq1["classifier"] == "logistic") & (rq1["feature_configuration"] == "standalone_inflation")]["brier"].iloc[0])
            by_idx = y_cfgs.index("standalone_bond_yield")
            inf_idx = y_cfgs.index("standalone_inflation")
            ax_l.scatter([by_probit, inf_log], [by_idx, inf_idx], marker="D", s=70, color="#117864", edgecolor="white", linewidth=0.9, zorder=6,
                         label="Parametric Standalone (Probit / Logistic)")
            pill = dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#117864", linewidth=0.8, alpha=0.95)
            ax_l.text(by_probit - 0.015, by_idx, f"{by_probit:.3f}", ha="right", va="center", fontsize=8.3, fontweight="bold", color="#0E6251", bbox=pill, zorder=7)
            ax_l.text(inf_log - 0.015, inf_idx, f"{inf_log:.3f}", ha="right", va="center", fontsize=8.3, fontweight="bold", color="#0E6251", bbox=pill, zorder=7)

        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels(y_labels, fontweight="bold")
        ax_l.set_xlim(0.28, 0.67)
        ax_l.set_title(f"{bank} (n={int(lgb['n_test'].iloc[0])}) — Brier Score (Lower = Better)")
        _style_grid(ax_l, "x")
        if row_idx == 0:
            ax_l.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")
        else:
            ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.2, frameon=True, facecolor="white")

        # Right Panel: Macro-F1 & QWK (Higher = Better)
        ax_r = axes[row_idx, 1]
        f1s = [float(lgb.loc[c, "macro_f1"]) for c in y_cfgs]
        qwks = [float(lgb.loc[c, "qwk"]) for c in y_cfgs]
        h = 0.34
        b_f1 = ax_r.barh(y_pos + h / 2, f1s, height=h, color=accent, alpha=0.92, label="Macro-F1")
        b_qwk = ax_r.barh(y_pos - h / 2, qwks, height=h, color="#85C1E9" if bank == "Fed" else "#F5B7B1", edgecolor=accent, linewidth=0.8, label="QWK (Ordinal Skill)")
        ax_r.axvline(float(prior["baseline_prior_macro_f1"]), color=PRIOR_COLOR, linestyle="--", linewidth=1.6,
                     label=f"Prior Macro-F1 ({prior['baseline_prior_macro_f1']:.3f})")
        for bar, val in zip(b_f1, f1s):
            ax_r.text(max(val, 0) + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.6, fontweight="bold")
        for bar, val in zip(b_qwk, qwks):
            ax_r.text(max(val, 0) + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.3, color="#2C3E50")

        ax_r.set_xlim(-0.06, 0.86)
        ax_r.set_title(f"{bank} — Directional & Ordinal Skill (Higher = Better)")
        _style_grid(ax_r, "x")
        ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15) if row_idx == 1 else (0.5, -0.12),
                    ncol=3, fontsize=8.2, frameon=True, facecolor="white")

    fig.suptitle("RQ1 Results: Single Economic Factors vs. Combining All 6 (LightGBM Benchmark, 2020–2026)", y=0.985)
    _save_fig(fig, "fig3_rq1_standalone_vs_composite.png")


def make_fig4_rq2(rq2: pd.DataFrame) -> None:
    """Fig 4 (Part 3 Slide 7 — RQ2): Paired impact of adding central bank communications."""
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 8.6))
    plt.subplots_adjust(hspace=0.45, wspace=0.25, bottom=0.11)

    for row_idx, (bank, accent) in enumerate([("BoC", BOC_COLOR), ("Fed", FED_COLOR)]):
        lgb = rq2[(rq2["central_bank"] == bank) & (rq2["classifier"] == "lightgbm")].iloc[0]
        n = int(lgb["n_test"])

        # Left Panel: LightGBM Before -> After on 4 Core Metrics
        ax_l = axes[row_idx, 0]
        names = ["Brier Score\n(Lower = Better)", "Log-Loss\n(Lower = Better)", "Macro-F1\n(Higher = Better)", "QWK\n(Higher = Better)"]
        before_vals = [lgb["brier_macro_only"], lgb["log_loss_macro_only"], lgb["macro_f1_macro_only"], lgb["qwk_macro_only"]]
        after_vals = [lgb["brier_plus_comms"], lgb["log_loss_plus_comms"], lgb["macro_f1_plus_comms"], lgb["qwk_plus_comms"]]
        deltas = [lgb["delta_brier"], lgb["delta_log_loss"], lgb["delta_macro_f1"], lgb["delta_qwk"]]

        x = np.arange(len(names))
        w = 0.36
        b1 = ax_l.bar(x - w / 2, before_vals, w, color=MACRO_COLOR, label="All 6 Macro Only")
        b2 = ax_l.bar(x + w / 2, after_vals, w, color=COMMS_COLOR, label="All 6 + Comms Sentiment")

        for j, (bar1, bar2, d) in enumerate(zip(b1, b2, deltas)):
            ax_l.text(bar1.get_x() + bar1.get_width() / 2, bar1.get_height() + 0.02, f"{bar1.get_height():.3f}", ha="center", va="bottom", fontsize=8.3, color="#2C3E50")
            ax_l.text(bar2.get_x() + bar2.get_width() / 2, bar2.get_height() + 0.02, f"{bar2.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COMMS_COLOR)
            top_y = max(bar1.get_height(), bar2.get_height()) + 0.12
            sign = "+" if d > 0 else ""
            good = (d < 0) if j < 2 else (d > 0)
            ax_l.text(x[j], top_y, f"({sign}{d:.3f})", ha="center", fontsize=8.6, fontweight="bold", color=COMMS_COLOR if good else BOC_COLOR)

        ax_l.set_title(f"{bank} (n={n}) — LightGBM Improves on ALL 4 Core Metrics")
        ax_l.set_xticks(x)
        ax_l.set_xticklabels(names, fontsize=9.0)
        ax_l.set_ylim(0, 1.28)
        _style_grid(ax_l, "y")
        if row_idx == 1:
            ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.8, frameon=True, facecolor="white")

        # Right Panel: Per-Meeting Calibration Win Rate Across Classifiers
        ax_r = axes[row_idx, 1]
        bank_rq2 = rq2[rq2["central_bank"] == bank].set_index("classifier")
        clfs = ["lightgbm", "logistic", "xgboost", "ordinal_probit"]
        clf_names = ["LightGBM", "Logistic", "XGBoost", "Ordinal Probit"]
        br_win = [100.0 * float(bank_rq2.loc[c, "pct_brier_improved"]) for c in clfs]
        ll_win = [100.0 * float(bank_rq2.loc[c, "pct_log_loss_improved"]) for c in clfs]
        br_cnt = [int(bank_rq2.loc[c, "meetings_brier_improved"]) for c in clfs]
        ll_cnt = [int(bank_rq2.loc[c, "meetings_log_loss_improved"]) for c in clfs]

        y_pos = np.arange(len(clfs))
        h = 0.34
        b_br = ax_r.barh(y_pos + h / 2, br_win, height=h, color=accent, alpha=0.88, label="Brier Improved (%)")
        b_ll = ax_r.barh(y_pos - h / 2, ll_win, height=h, color=COMMS_COLOR, alpha=0.88, label="Log-Loss Improved (%)")
        ax_r.axvline(50.0, color=PRIOR_COLOR, linestyle="--", linewidth=1.3, label="50% Break-Even")

        for bar, pct, cnt in zip(b_br, br_win, br_cnt):
            ax_r.text(pct + 1.2, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}% ({cnt}/{n})", va="center", fontsize=8.4, fontweight="bold")
        for bar, pct, cnt in zip(b_ll, ll_win, ll_cnt):
            ax_r.text(pct + 1.2, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}% ({cnt}/{n})", va="center", fontsize=8.4, color="#0E6251", fontweight="bold")

        ax_r.set_yticks(y_pos)
        ax_r.set_yticklabels(clf_names, fontweight="bold")
        ax_r.invert_yaxis()
        ax_r.set_xlim(0, 90)
        if row_idx == 1:
            ax_r.set_xlabel("Share of Test Meetings Improved (%)")
        ax_r.set_title(f"{bank} — Share of Meetings Where Comms Lowered Probability Error")
        _style_grid(ax_r, "x")
        if row_idx == 1:
            handles_r = [
                mpatches.Patch(color=COMMS_COLOR, label="Log-Loss Improved (%)"),
                mpatches.Patch(color=BOC_COLOR, label="BoC Brier Improved (%)"),
                mpatches.Patch(color=FED_COLOR, label="Fed Brier Improved (%)"),
                plt.Line2D([0], [0], color=PRIOR_COLOR, linestyle="--", linewidth=1.3, label="50% Break-Even"),
            ]
            ax_r.legend(handles=handles_r, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.5, frameon=True, facecolor="white")

    fig.suptitle("RQ2 Results: Adding Statements & Speeches Sharpens Probabilities on Both Banks (2020–2026)", y=0.985)
    _save_fig(fig, "fig4_rq2_comms_paired_impact.png")


def make_fig5a_yearly_regimes(yearly: pd.DataFrame) -> None:
    """Fig 5a (Part 3 Slide 8): 2020-2026 annual cycle accuracy & Brier calibration."""
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 8.2), sharex="col")
    plt.subplots_adjust(hspace=0.25, wspace=0.18)

    short_regimes = {
        2020: "2020\nCOVID\nCuts",
        2021: "2021\nZero\nHold",
        2022: "2022\nRapid\nHikes",
        2023: "2023\nPause\nPivot",
        2024: "2024\nEasing\nPivot",
        2025: "2025\nCuts /\nPause",
        2026: "2026\nHold ->\nHike",
    }
    pivot_years = [2023, 2025, 2026]

    for col_idx, (bank, accent) in enumerate([("BoC", BOC_COLOR), ("Fed", FED_COLOR)]):
        sub = yearly[yearly["central_bank"] == bank].sort_values("test_year")
        years = sub["test_year"].to_numpy()
        x = np.arange(len(years))
        x_labels = [short_regimes[int(yr)] for yr in years]

        ax_acc = axes[0, col_idx]
        ax_br = axes[1, col_idx]

        for ax in (ax_acc, ax_br):
            for idx, yr in enumerate(years):
                if yr in pivot_years:
                    ax.axvspan(idx - 0.42, idx + 0.42, color=PIVOT_SHADE, alpha=0.45, zorder=0)

        acc_macro = 100.0 * sub["lgbm_accuracy_macro_only"].to_numpy()
        acc_comms = 100.0 * sub["lgbm_accuracy_plus_comms"].to_numpy()
        ax_acc.plot(x, acc_macro, marker="o", linestyle="--", color=MACRO_COLOR, linewidth=2.0, label="All 6 Macro Only")
        ax_acc.plot(x, acc_comms, marker="s", linestyle="-", color=accent, linewidth=2.4, label="All 6 + Comms")
        for xi, vm, vc in zip(x, acc_macro, acc_comms):
            dy = -6.5 if (vc < vm and vc > 45) else 4.0
            va = "top" if dy < 0 else "bottom"
            ax_acc.text(xi, vc + dy, f"{vc:.0f}%", ha="center", va=va, fontsize=8.4, fontweight="bold", color=accent)

        ax_acc.set_title(f"{bank} (2020–2026): Strong in Clear Cycles, Harder at Pivots", fontweight="bold")
        if col_idx == 0:
            ax_acc.set_ylabel("Yearly Accuracy (%)")
        ax_acc.set_ylim(25, 116)
        _style_grid(ax_acc, "y")
        if col_idx == 1:
            patch = mpatches.Patch(color=PIVOT_SHADE, alpha=0.6, label="Pivot / Pause Transition Years")
            handles, labels = ax_acc.get_legend_handles_labels()
            ax_acc.legend(handles + [patch], labels + ["Pivot / Pause Transition Years"], loc="lower left", fontsize=8.3, frameon=True, facecolor="white")
        else:
            ax_acc.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="white")

        br_macro = sub["lgbm_brier_macro_only"].to_numpy()
        br_comms = sub["lgbm_brier_plus_comms"].to_numpy()
        ax_br.plot(x, br_macro, marker="o", linestyle="--", color=MACRO_COLOR, linewidth=2.0, label="All 6 Macro Only")
        ax_br.plot(x, br_comms, marker="s", linestyle="-", color=COMMS_COLOR, linewidth=2.4, label="All 6 + Comms")
        halo = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82)
        for xi, vm, vc in zip(x, br_macro, br_comms):
            if vc < vm:
                ax_br.text(xi, vc - 0.055, f"{vc:.2f}", ha="center", va="top", fontsize=8.3, fontweight="bold", color=COMMS_COLOR, bbox=halo)
            else:
                ax_br.text(xi, vc + 0.055, f"{vc:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=COMMS_COLOR, bbox=halo)

        if col_idx == 0:
            ax_br.set_ylabel("Yearly Brier Error (Lower = Better)")
            ax_br.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")
        ax_br.set_ylim(-0.14, 1.08)
        ax_br.set_xticks(x)
        ax_br.set_xticklabels(x_labels, fontsize=8.6)
        _style_grid(ax_br, "y")

    fig.suptitle("Economic Cycle Breakdown (2020–2026): Trend Years vs. Turning Points (LightGBM)", y=0.985)
    _save_fig(fig, "fig5a_yearly_regimes.png")


def make_fig5b_confusion_matrices(cm_df: pd.DataFrame) -> None:
    """Fig 5b (Part 3 Slide 8): BoC vs Fed confusion matrices confirming 0 reversal errors."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))
    plt.subplots_adjust(wspace=0.28, top=0.81)
    labels = ["decrease", "maintain", "increase"]
    display_labels = ["Decrease\n(Cut)", "Maintain\n(Hold)", "Increase\n(Hike)"]

    for ax, bank, cmap in [(axes[0], "BoC", "Reds"), (axes[1], "Fed", "Blues")]:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color("#BDC3C7")

        sub = cm_df[(cm_df["central_bank"] == bank) & (cm_df["feature_configuration"] == "all_factors_plus_sentiment")]
        mat = np.zeros((3, 3), dtype=int)
        pct_mat = np.zeros((3, 3), dtype=float)
        for r_i, a_cls in enumerate(labels):
            for c_i, p_cls in enumerate(labels):
                row = sub[(sub["actual_class"] == a_cls) & (sub["predicted_class"] == p_cls)].iloc[0]
                mat[r_i, c_i] = int(row["count"])
                pct_mat[r_i, c_i] = float(row["row_pct"]) * 100.0

        total = int(sub["bank_total_decisions"].iloc[0])
        opp = int(sub["opposite_direction_errors_total"].iloc[0])
        correct = int(np.trace(mat))

        ax.imshow(mat, cmap=cmap, vmin=0, vmax=max(mat.max(), 1))
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(display_labels, fontweight="bold")
        ax.set_yticklabels(display_labels, fontweight="bold")
        ax.set_xlabel("Predicted Class", fontweight="bold")
        if bank == "BoC":
            ax.set_ylabel("Actual Decision", fontweight="bold")

        thresh = mat.max() * 0.52
        for r_i in range(3):
            for c_i in range(3):
                val = mat[r_i, c_i]
                pct = pct_mat[r_i, c_i]
                txt_color = "white" if val > thresh else "#1C2833"
                ax.text(c_i, r_i, f"{val}\n({pct:.0f}%)", ha="center", va="center", fontsize=10.8, fontweight="bold", color=txt_color)

        for r_i, c_i in [(0, 2), (2, 0)]:
            rect = mpatches.Rectangle((c_i - 0.46, r_i - 0.46), 0.92, 0.92, fill=False, edgecolor="#117864", linewidth=2.2, linestyle="--")
            ax.add_patch(rect)

        ax.set_title(f"{bank} (n={total}) — {correct}/{total} Exact ({100*correct/total:.1f}%)\n{opp} Opposite-Direction (Cut <-> Hike) Errors", pad=10)

    fig.suptitle("Error Safety (LightGBM + Comms, 2020–2026): Zero Cut ↔ Hike Reversal Mistakes", y=0.98)
    _save_fig(fig, "fig5b_confusion_matrices.png")


def main() -> None:
    comp = pd.read_csv(DATA_DIR / "composite_dataset.csv")
    summary = pd.read_csv(TABLES_DIR / "01_dataset_summary_by_bank.csv")
    part2 = pd.read_csv(TABLES_DIR / "02_part2_classifier_tradeoffs_by_bank.csv")
    rq1 = pd.read_csv(TABLES_DIR / "03_rq1_standalone_vs_all_factors_by_bank.csv")
    rq2 = pd.read_csv(TABLES_DIR / "04_rq2_communications_impact_by_bank.csv")
    yearly = pd.read_csv(TABLES_DIR / "05_yearly_cycles_2020_2026_by_bank.csv")
    cm_df = pd.read_csv(TABLES_DIR / "06_confusion_matrices_lightgbm_by_bank.csv")

    make_fig1_intro(comp, summary)
    make_fig2_guardrail_diagram()
    make_fig_part2_classifier_tradeoffs(part2, summary)
    make_fig3_rq1(rq1, summary)
    make_fig4_rq2(rq2)
    make_fig5a_yearly_regimes(yearly)
    make_fig5b_confusion_matrices(cm_df)


if __name__ == "__main__":
    main()
