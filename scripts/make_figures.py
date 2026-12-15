#!/usr/bin/env python3
"""Regenerate the result figures in ``figures/`` from the committed summary CSVs.

The three figures below are the ones the README embeds. They read only the stage
summary files under ``results/`` (mean / standard deviation over the five seeds,
written by ``run_experiment.py`` through ``src.metrics``), so the pictures and the
numbers in the README can never drift apart: change a CSV, rerun this script, and
every panel follows. Nothing here trains a model or touches the datasets.

    python scripts/make_figures.py                     # results/ -> figures/
    python scripts/make_figures.py --results-dir X --figures-dir Y

Conventions shared by the figures: the calibration scheme is the colour, the
booster is the line/marker style (XGBoost = solid circles, LightGBM = dashed
squares), the grey dashed line is the nominal ``1 - alpha``, and every point is
the mean over seeds 42-46.

Outputs
-------
``figures/fig1_pooled_vs_mondrian.png``
    The central claim on one score (stage-2 winning arm, ``unweighted_raw``):
    the pooled (standard) split holds marginal coverage at ``1 - alpha`` while
    its *fraud* coverage collapses, and the Mondrian split buys the
    class-conditional guarantee back with review-queue size. Left column:
    fraud coverage against the nominal line, with the marginal coverage of all
    four configurations as a grey band behind it. Right column: the manual
    review queue (``{0, 1}``) that the guarantee costs.

``figures/fig2_stage2_ablation.png``
    The stage-2 ablation at ``alpha = 0.05``. Left column: every one of the ten
    arms placed on the (review queue, fraud coverage) plane, so re-weighting and
    recalibration can be read as a single move. Right column: expected
    calibration error before (``ece_raw``) and after the arm's calibrator
    (``ece``) on log-log axes — points on the diagonal are arms whose
    recalibration changed nothing, which is the invariance the tests assert.

``figures/fig3_stage3_adaptive.png``
    The stage-3 comparison across the whole ``alpha`` grid. Columns: fraud
    coverage on the full test block, the review queue it costs, and fraud
    coverage in the *newer* half of the stream, which is where a static
    threshold loses the guarantee first.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

DATASETS = [("ulb", "ULB (0.172 % fraud)"), ("ieee_cis", "IEEE-CIS (\u2248 3.5 % fraud)")]
MODELS = ["xgboost", "lightgbm"]
MODEL_LABELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}
MODEL_MARKERS = {"xgboost": "o", "lightgbm": "s"}
MODEL_LINESTYLES = {"xgboost": "-", "lightgbm": "--"}

SCHEMES = ["standard", "mondrian", "adaptive_mondrian"]
SCHEME_LABELS = {
    "standard": "standard split (pooled)",
    "mondrian": "Mondrian (class-conditional)",
    "adaptive_mondrian": "adaptive Mondrian (ACI)",
}
SCHEME_SHORT = {
    "standard": "standard",
    "mondrian": "Mondrian",
    "adaptive_mondrian": "ACI",
}
SCHEME_COLORS = {
    "standard": "#c44e52",
    "mondrian": "#4c72b0",
    "adaptive_mondrian": "#3f8f5a",
}

VARIANTS = [
    "weighted_raw",
    "weighted_platt",
    "unweighted_raw",
    "unweighted_platt",
    "unweighted_isotonic",
]
VARIANT_COLORS = {
    "weighted_raw": "#c44e52",
    "weighted_platt": "#e49444",
    "unweighted_raw": "#4c72b0",
    "unweighted_platt": "#6aa84f",
    "unweighted_isotonic": "#8172b3",
}

GRID = dict(alpha=0.3, linewidth=0.6, color="0.75")
NOMINAL = 0.25


# --------------------------------------------------------------------------- io
def summary_path(results_dir, dataset, stage):
    return os.path.join(results_dir, f"{dataset}_stage{stage}_summary_metrics.csv")


def load_summary(results_dir, dataset, stage):
    """Return the rows of one stage summary CSV as dicts with float values cast."""
    path = summary_path(results_dir, dataset, stage)
    if not os.path.exists(path):
        sys.exit(f"missing summary file: {path}")
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return [{key: _cast(value) for key, value in row.items()}
                for row in csv.DictReader(handle)]


def _cast(value):
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return value


def select(rows, **filters):
    """Rows matching every ``(column, value)`` pair; ``alpha`` is compared numerically."""
    out = []
    for row in rows:
        keep = True
        for column, wanted in filters.items():
            got = row.get(column)
            if column == "alpha":
                keep = keep and got is not None and abs(float(got) - float(wanted)) < 1e-9
            else:
                keep = keep and got == wanted
            if not keep:
                break
        if keep:
            out.append(row)
    return out


def one(rows, **filters):
    cell = select(rows, **filters)
    if len(cell) != 1:
        sys.exit(f"expected exactly one row for {filters}, found {len(cell)}")
    return cell[0]


def alphas_of(rows):
    return sorted({float(row["alpha"]) for row in rows})


def alpha_tick_labels(alphas):
    return [f"{alpha:.2f}" for alpha in alphas]


def pct(value):
    return 100.0 * float(value)


def log_ticks(low, high):
    """Sparse 1-2-5 decade ticks inside ``[low, high]`` for the small log axes."""
    ticks = []
    for exponent in range(-6, 1):
        for mantissa in (1.0, 2.0, 5.0):
            value = mantissa * 10.0 ** exponent
            if low < value < high:
                ticks.append(value)
    return ticks


# -------------------------------------------------------------------- legends
def scheme_handles():
    return [
        plt.Line2D([], [], color=SCHEME_COLORS[scheme], linewidth=2.2,
                   label=SCHEME_LABELS[scheme])
        for scheme in SCHEMES
    ]


def model_handles():
    return [
        plt.Line2D([], [], color="0.35", linestyle=MODEL_LINESTYLES[model],
                   marker=MODEL_MARKERS[model], markersize=7, linewidth=1.6,
                   label=MODEL_LABELS[model])
        for model in MODELS
    ]


def nominal_handle():
    return plt.Line2D([], [], color=str(NOMINAL), linestyle="--", linewidth=1.4,
                      label="nominal $1-\\alpha$")


# ------------------------------------------------------------------- figure 1
def figure_pooled_vs_mondrian(results_dir, figures_dir):
    """Pooled vs Mondrian on one score: fraud coverage collapses while the queue pays."""
    alpha_grid = {}
    for dataset, _ in DATASETS:
        alpha_grid[dataset] = alphas_of(
            select(load_summary(results_dir, dataset, 2), variant="unweighted_raw"))

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.8))
    for row_index, (dataset, title) in enumerate(DATASETS):
        rows = select(load_summary(results_dir, dataset, 2), variant="unweighted_raw")
        alphas = alpha_grid[dataset]
        positions = list(range(len(alphas)))

        for column_index, (key, std_key, panel_title, ylabel) in enumerate([
            ("coverage_fraud_mean", "coverage_fraud_std",
             "coverage of the fraud class", "empirical coverage (%)"),
            ("triage_rate_mean", "triage_rate_std",
             "manual review queue ($\\{0,1\\}$)", "share of transactions reviewed (%)"),
        ]):
            ax = axes[row_index][column_index]

            if key == "coverage_fraud_mean":
                # The pooled scheme's *marginal* coverage is the number that stays
                # healthy while its fraud curve has already collapsed.
                for model in MODELS:
                    values = [pct(one(rows, method="standard", model=model,
                                      alpha=alpha)["coverage_mean"]) for alpha in alphas]
                    ax.plot(positions, values, color=SCHEME_COLORS["standard"],
                            linestyle=":", linewidth=1.3, alpha=0.8, zorder=2)
                ax.plot(positions, [pct(1.0 - alpha) for alpha in alphas], color=str(NOMINAL),
                        linestyle="--", linewidth=1.4, zorder=2)

            for scheme in ("standard", "mondrian"):
                color = SCHEME_COLORS[scheme]
                for model in MODELS:
                    values, errors = [], []
                    for alpha in alphas:
                        cell = one(rows, method=scheme, model=model, alpha=alpha)
                        values.append(pct(cell[key]))
                        errors.append(pct(cell[std_key]))
                    ax.errorbar(positions, values, yerr=errors, color=color,
                                linestyle=MODEL_LINESTYLES[model],
                                marker=MODEL_MARKERS[model], markersize=6,
                                capsize=3, linewidth=1.8, zorder=3)

            ax.set_title(f"{title}\n{panel_title}", fontsize=10.6)
            ax.set_ylabel(ylabel)
            ax.set_ylim(-4, 106)
            ax.set_xticks(positions)
            ax.set_xticklabels(alpha_tick_labels(alphas))
            ax.set_xlabel("$\\alpha$ (target miscoverage)")
            ax.grid(True, **GRID)

    handles = [nominal_handle(),
               plt.Line2D([], [], color=SCHEME_COLORS["standard"], linewidth=2.2,
                          label=SCHEME_LABELS["standard"]),
               plt.Line2D([], [], color=SCHEME_COLORS["mondrian"], linewidth=2.2,
                          label=SCHEME_LABELS["mondrian"]),
               plt.Line2D([], [], color=SCHEME_COLORS["standard"], linestyle=":",
                          linewidth=1.4, label="pooled marginal coverage")] + model_handles()
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=7.8,
               bbox_to_anchor=(0.5, 0.945), framealpha=0.0, handlelength=2.2)
    fig.suptitle(
        "Pooled vs class-conditional split CP on one score "
        "(stage-2 winning arm `unweighted_raw`, seeds 42-46, newest 20 % test block)",
        fontsize=11.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    path = os.path.join(figures_dir, "fig1_pooled_vs_mondrian.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ------------------------------------------------------------------- figure 2
def figure_stage2_ablation(results_dir, figures_dir):
    """Ten ablation arms on the (queue, fraud coverage) plane and on ECE, at alpha = 0.05."""
    alpha = 0.05
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.6))

    variant_handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                   color=VARIANT_COLORS[variant], label=variant)
        for variant in VARIANTS
    ]
    booster_handles = [
        plt.Line2D([], [], marker=MODEL_MARKERS[model], linestyle="", markersize=8,
                   color="0.55", label=MODEL_LABELS[model])
        for model in MODELS
    ]

    for row_index, (dataset, title) in enumerate(DATASETS):
        rows = select(load_summary(results_dir, dataset, 2), alpha=alpha, method="mondrian")

        ax = axes[row_index][0]
        coverage_values = []
        for variant in VARIANTS:
            for model in MODELS:
                cell = one(rows, variant=variant, model=model)
                x, y = pct(cell["triage_rate_mean"]), pct(cell["coverage_fraud_mean"])
                coverage_values.append(y)
                ax.scatter(x, y, s=105, marker=MODEL_MARKERS[model],
                           color=VARIANT_COLORS[variant], edgecolor="white",
                           linewidth=0.9, zorder=3)
        ax.axhline(pct(1.0 - alpha), color=str(NOMINAL), linestyle="--", linewidth=1.3, zorder=1)
        ax.annotate(f"nominal {pct(1.0 - alpha):.0f} %", (103, pct(1.0 - alpha)),
                    fontsize=7.6, color=str(NOMINAL), ha="right", va="bottom")
        ax.set_title(f"{title}: what each arm costs and covers", fontsize=10.8)
        ax.set_xlabel("manual review queue (%)")
        ax.set_ylabel("fraud coverage (%)")
        ax.set_xlim(-5, 105)
        ax.set_ylim(min(coverage_values) - 2.0, max(coverage_values) + 2.5)
        ax.grid(True, **GRID)
        color_legend = ax.legend(handles=variant_handles, fontsize=7.4, loc="upper left",
                                 ncol=2, framealpha=0.94, title="arm", title_fontsize=7.6)
        ax.add_artist(color_legend)
        ax.legend(handles=booster_handles, fontsize=7.4, loc="lower right", framealpha=0.94,
                  title="booster", title_fontsize=7.6)

        ax = axes[row_index][1]
        raw_values = [cell["ece_raw_mean"] for cell in rows]
        cal_values = [cell["ece_mean"] for cell in rows]
        low = min(raw_values + cal_values) * 0.7
        high = max(raw_values + cal_values) * 1.45
        ax.plot([low, high], [low, high], color="0.45", linestyle=":", linewidth=1.2, zorder=1)
        mid = low * (high / low) ** 0.55
        ax.annotate("no change from the calibrator", (mid, mid), textcoords="offset points",
                    xytext=(-6, -10), fontsize=7.2, color="0.35", rotation=45,
                    rotation_mode="anchor", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="none", alpha=0.85))
        for variant in VARIANTS:
            for model in MODELS:
                cell = one(rows, variant=variant, model=model)
                ax.scatter(cell["ece_raw_mean"], cell["ece_mean"], s=105,
                           marker=MODEL_MARKERS[model], color=VARIANT_COLORS[variant],
                           edgecolor="white", linewidth=0.9, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ticks = log_ticks(low, high)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([f"{tick:g}" for tick in ticks])
        ax.set_yticklabels([f"{tick:g}" for tick in ticks])
        ax.minorticks_off()
        ax.set_title(f"{title}: ECE before and after the arm's calibrator", fontsize=10.8)
        ax.set_xlabel("ECE of the booster output (`ece_raw`)")
        ax.set_ylabel("ECE of the score the CP layer uses (`ece`)")
        ax.grid(True, which="major", **GRID)
        ax.legend(handles=booster_handles, fontsize=7.4, loc="upper left", framealpha=0.94,
                  title="booster", title_fontsize=7.6)

    fig.suptitle(
        "Stage-2 ablation at $\\alpha = 0.05$: re-weighting and recalibration, seeds 42-46 "
        "(`*_raw` and `*_platt` markers coincide where recalibration leaves the sets unchanged)",
        fontsize=10.6,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    path = os.path.join(figures_dir, "fig2_stage2_ablation.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ------------------------------------------------------------------- figure 3
def figure_stage3_adaptive(results_dir, figures_dir):
    """Static vs adaptive class-conditional CP across the alpha grid, whole and late half."""
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.0))
    panels = [
        ("coverage_fraud_mean", "fraud coverage, whole test block", "empirical coverage (%)", True),
        ("triage_rate_mean", "manual review queue", "share reviewed (%)", False),
        ("coverage_fraud_second_half_mean", "fraud coverage, newer half of the stream",
         "empirical coverage (%)", True),
    ]

    for row_index, (dataset, title) in enumerate(DATASETS):
        rows = load_summary(results_dir, dataset, 3)
        alphas = alphas_of(rows)
        positions = list(range(len(alphas)))

        for column_index, (key, panel_title, ylabel, show_nominal) in enumerate(panels):
            ax = axes[row_index][column_index]
            if show_nominal:
                ax.plot(positions, [pct(1.0 - alpha) for alpha in alphas], color=str(NOMINAL),
                        linestyle="--", linewidth=1.4, zorder=1)
            for scheme in SCHEMES:
                color = SCHEME_COLORS[scheme]
                for model in MODELS:
                    values = [pct(one(rows, method=scheme, model=model, alpha=alpha)[key])
                              for alpha in alphas]
                    ax.plot(positions, values, color=color,
                            linestyle=MODEL_LINESTYLES[model], marker=MODEL_MARKERS[model],
                            markersize=6, linewidth=1.8, zorder=3)
            ax.set_title(f"{title}\n{panel_title}", fontsize=10.4)
            ax.set_ylabel(ylabel)
            ax.set_ylim(-4, 106)
            ax.set_xticks(positions)
            ax.set_xticklabels(alpha_tick_labels(alphas))
            ax.set_xlabel("$\\alpha$ (target miscoverage)")
            ax.grid(True, **GRID)

    handles = [nominal_handle()] + scheme_handles() + model_handles()
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=8.0,
               bbox_to_anchor=(0.5, 0.943), framealpha=0.0, handlelength=2.2)
    fig.suptitle(
        "Stage 3 at seeds 42-46: pooled / Mondrian / adaptive Mondrian on the same score "
        "(`unweighted_raw`)",
        fontsize=11.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.905))
    path = os.path.join(figures_dir, "fig3_stage3_adaptive.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------ cli
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", default="results",
                        help="directory holding <dataset>_stage<n>_summary_metrics.csv")
    parser.add_argument("--figures-dir", default="figures", help="where the PNGs are written")
    args = parser.parse_args(argv)

    os.makedirs(args.figures_dir, exist_ok=True)
    written = [
        figure_pooled_vs_mondrian(args.results_dir, args.figures_dir),
        figure_stage2_ablation(args.results_dir, args.figures_dir),
        figure_stage3_adaptive(args.results_dir, args.figures_dir),
    ]
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
