#!/usr/bin/env python3
"""
Analysis Walkthrough: Step-by-step visualization of the data processing pipeline.

Generates a comprehensive multi-page PDF (results/figures/analysis_walkthrough.pdf)
showing data distributions and diagnostics at every processing stage:
  Page 1: Raw data overview (density, missing values, correlation)
  Page 2: VSN normalization (before/after density, QQ plot, boxplot)
  Page 3: Perseus imputation (observed vs imputed, correlation impact)
  Page 4: Differential expression (volcano, p-value histogram, FC distribution)
  Page 5: Community composition (pie charts, stacked bar, EM convergence)
  Page 6: Method summary table

Usage:
  python analysis_walkthrough.py
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy import stats

# Nord-style diverging colormap (matches R publication figures)
NORD_CMAP = LinearSegmentedColormap.from_list(
    'nord', ['#3F6FA0', '#d9d9d9', '#B36A6A'], N=100)


def set_pub_style():
    """Set publication-quality matplotlib style matching R ggplot2 theme."""
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.labelweight': 'bold',
        'axes.titlesize': 14,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.titlesize': 16,
        'axes.linewidth': 1.0,
        'axes.edgecolor': 'black',
        'axes.facecolor': 'none',
        'axes.grid': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

# ===== Configuration (mirrors downstream_analysis.py) =====
DEFAULT_WORKDIR = os.path.dirname(os.path.abspath(__file__))
WORKDIR = os.environ.get("BLISG_WORKDIR", DEFAULT_WORKDIR)
DIANN_DIR = os.environ.get("BLISG_DIANN_DIR", os.path.join(WORKDIR, "diann_output"))
RESULTS_DIR = os.environ.get("BLISG_RESULTS_DIR", os.path.join(WORKDIR, "results"))
FIG_DIR = os.environ.get("BLISG_FIG_DIR", os.path.join(RESULTS_DIR, "figures"))

PG_MATRIX = os.path.join(DIANN_DIR, "report.pg_matrix.tsv")
VSN_DATA = os.path.join(RESULTS_DIR, "vsn_normalized.tsv")
DIFF_DATA = os.path.join(RESULTS_DIR, "differential_analysis.tsv")
EM_REL = os.path.join(RESULTS_DIR, "strain_relative_abundance_EM.tsv")

SAMPLE_GROUPS = {
    "12833_MOL0308_S001_Q1": "M9",
    "12834_MOL0308_S002_Q5": "M9_lignin",
    "12835_MOL0308_S003_Q3": "M9",
    "12836_MOL0308_S004_Q8": "M9_lignin",
    "12837_MOL0308_S005_Q2": "M9",
    "12838_MOL0308_S006_Q6": "M9_lignin",
    "12839_MOL0308_S007_Q4": "M9",
    "12840_MOL0308_S008_Q7": "M9_lignin",
}

STRAIN_COLORS = {
    'B.saf': '#1f77b4', 'B.para': '#ff7f0e', 'B.alt': '#2ca02c',
    'B.sub(K)': '#d62728', 'L.pak': '#9467bd', 'B.vel(11)': '#8c564b',
    'B.toy': '#e377c2', 'B.vel(13)': '#7f7f7f', 'B.sub(D)': '#bcbd22',
    'B.lic': '#17becf', 'Paeni': '#aec7e8',
}

M9_COLOR = '#3F6FA0'       # Muted blue (matches R publication style)
LIG_COLOR = '#B36A6A'      # Muted red (matches R publication style)
NS_COLOR = '#b3b3b3'       # grey70
UP_COLOR = '#B36A6A'
DN_COLOR = '#3F6FA0'


def match_sample_column(col):
    col_base = os.path.basename(str(col)).replace('.d', '')
    for sid in SAMPLE_GROUPS:
        if sid in col_base:
            return sid
    return None


def get_sample_label(sid):
    import re
    if sid is None:
        return "unknown"
    m = re.search(r'_Q(\d+)$', sid)
    cond = SAMPLE_GROUPS.get(sid, 'unknown')
    if m:
        return f"Q{m.group(1)}_{cond}"
    return sid


def load_data():
    """Load all required data files."""
    print("[LOAD] Reading data files...")

    # Raw PG matrix
    pg = pd.read_csv(PG_MATRIX, sep='\t', index_col=0)
    is_contam = pg.index.to_series().str.contains('CONT_', na=False)
    pg = pg[~is_contam]

    sample_cols = [c for c in pg.columns if match_sample_column(c)]
    m9_cols = [c for c in sample_cols if SAMPLE_GROUPS.get(match_sample_column(c)) == 'M9']
    lig_cols = [c for c in sample_cols if SAMPLE_GROUPS.get(match_sample_column(c)) == 'M9_lignin']

    raw_data = pg[sample_cols].copy()
    print(f"  Raw PG matrix: {raw_data.shape[0]} proteins x {raw_data.shape[1]} samples")

    # VSN normalized
    vsn_data = pd.read_csv(VSN_DATA, sep='\t', index_col=0)
    print(f"  VSN data: {vsn_data.shape[0]} proteins")

    # Differential analysis
    diff_df = pd.read_csv(DIFF_DATA, sep='\t')
    print(f"  DE results: {len(diff_df)} proteins")

    # EM community composition
    em_rel = None
    if os.path.exists(EM_REL):
        em_rel = pd.read_csv(EM_REL, sep='\t', index_col=0)
        em_rel.index = [idx.split(' (')[0] for idx in em_rel.index]
        print(f"  EM data: {em_rel.shape[0]} strains x {em_rel.shape[1]} samples")

    return raw_data, vsn_data, diff_df, em_rel, sample_cols, m9_cols, lig_cols


def page1_raw_data(pdf, raw_data, sample_cols, m9_cols, lig_cols):
    """Page 1: Raw data overview."""
    print("[Page 1] Raw data overview...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('Page 1: Raw Data Overview', fontsize=16, fontweight='bold', y=0.98)

    # Panel A: Density plot of raw log2 intensities per sample
    ax = axes[0, 0]
    raw_log2 = np.log2(raw_data.replace(0, np.nan))
    for col in sample_cols:
        vals = raw_log2[col].dropna()
        sid = match_sample_column(col)
        color = M9_COLOR if SAMPLE_GROUPS.get(sid) == 'M9' else LIG_COLOR
        label = get_sample_label(sid)
        vals.plot.kde(ax=ax, color=color, alpha=0.7, label=label, linewidth=1.2)
    ax.set_xlabel('log2(raw intensity)')
    ax.set_ylabel('Density')
    ax.set_title('A. Raw log2 Intensity Distribution', fontweight='bold')
    ax.legend(fontsize=7, loc='upper left')
    ax.set_xlim(10, 35)

    # Panel B: Missing value % per sample
    ax = axes[0, 1]
    missing_pct = (raw_data[sample_cols] == 0).sum(axis=0) + raw_data[sample_cols].isna().sum(axis=0)
    missing_pct = missing_pct / len(raw_data) * 100
    labels = [get_sample_label(match_sample_column(c)) for c in sample_cols]
    colors = [M9_COLOR if SAMPLE_GROUPS.get(match_sample_column(c)) == 'M9' else LIG_COLOR
              for c in sample_cols]
    bars = ax.bar(range(len(sample_cols)), missing_pct.values, color=colors, alpha=0.8, edgecolor='white')
    ax.set_xticks(range(len(sample_cols)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Missing Values (%)')
    ax.set_title('B. Missing Values per Sample', fontweight='bold')
    for bar, pct in zip(bars, missing_pct.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{pct:.1f}%', ha='center', fontsize=7)

    # Panel C: Sample-sample correlation heatmap (raw data)
    ax = axes[1, 0]
    raw_log2_for_corr = raw_log2[sample_cols].dropna()
    if len(raw_log2_for_corr) > 100:
        corr = raw_log2_for_corr.corr()
        corr_labels = [get_sample_label(match_sample_column(c)) for c in sample_cols]
        sns.heatmap(corr, ax=ax, annot=True, fmt='.3f', cmap=NORD_CMAP,
                    vmin=0.85, vmax=1.0, square=True, linewidths=0.5,
                    xticklabels=corr_labels, yticklabels=corr_labels,
                    annot_kws={'fontsize': 7})
        ax.set_title('C. Sample Correlation (raw log2)', fontweight='bold')
        ax.tick_params(labelsize=7)
    else:
        ax.text(0.5, 0.5, 'Insufficient complete cases', ha='center', va='center')
        ax.set_title('C. Sample Correlation', fontweight='bold')

    # Panel D: Protein count per sample
    ax = axes[1, 1]
    valid_counts = (raw_data[sample_cols] > 0).sum(axis=0)
    ax.bar(range(len(sample_cols)), valid_counts.values, color=colors, alpha=0.8, edgecolor='white')
    ax.set_xticks(range(len(sample_cols)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Protein Groups Quantified')
    ax.set_title('D. Identified Proteins per Sample', fontweight='bold')
    for i, v in enumerate(valid_counts.values):
        ax.text(i, v + 20, str(v), ha='center', fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()


def page2_vsn(pdf, raw_data, vsn_data, sample_cols, m9_cols, lig_cols):
    """Page 2: VSN normalization before/after."""
    print("[Page 2] VSN normalization...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('Page 2: VSN Normalization', fontsize=16, fontweight='bold', y=0.98)

    labels = [get_sample_label(match_sample_column(c)) for c in sample_cols]
    colors = [M9_COLOR if SAMPLE_GROUPS.get(match_sample_column(c)) == 'M9' else LIG_COLOR
              for c in sample_cols]

    # Panel A: Before VSN — density curves
    ax = axes[0, 0]
    raw_log2 = np.log2(raw_data[sample_cols].replace(0, np.nan))
    for i, col in enumerate(sample_cols):
        vals = raw_log2[col].dropna()
        vals.plot.kde(ax=ax, color=colors[i], alpha=0.7, label=labels[i], linewidth=1.2)
    ax.set_xlabel('log2(raw intensity)')
    ax.set_ylabel('Density')
    ax.set_title('A. Before VSN — Density Curves', fontweight='bold')
    ax.legend(fontsize=7, loc='upper left')
    ax.set_xlim(10, 35)

    # Panel B: After VSN — density curves
    ax = axes[0, 1]
    for i, col in enumerate(sample_cols):
        vals = vsn_data[col].dropna()
        if len(vals) > 10:
            vals.plot.kde(ax=ax, color=colors[i], alpha=0.7, label=labels[i], linewidth=1.2)
    ax.set_xlabel('VSN-transformed intensity')
    ax.set_ylabel('Density')
    ax.set_title('B. After VSN — Density Curves', fontweight='bold')
    ax.legend(fontsize=7, loc='upper left')

    # Panel C: QQ plot (VSN values vs. normal distribution)
    ax = axes[1, 0]
    all_vsn = vsn_data[sample_cols].values.flatten()
    all_vsn = all_vsn[~np.isnan(all_vsn)]
    theoretical_q = np.random.RandomState(42).normal(np.mean(all_vsn), np.std(all_vsn), len(all_vsn))
    theoretical_q.sort()
    all_vsn_sorted = np.sort(all_vsn)
    # Subsample for plotting speed
    n = len(all_vsn_sorted)
    idx = np.linspace(0, n-1, min(2000, n), dtype=int)
    ax.scatter(theoretical_q[idx], all_vsn_sorted[idx], s=3, alpha=0.4, c=DN_COLOR, edgecolors='none')
    lims = [min(theoretical_q[idx].min(), all_vsn_sorted[idx].min()),
            max(theoretical_q[idx].max(), all_vsn_sorted[idx].max())]
    ax.plot(lims, lims, 'r--', linewidth=1, alpha=0.8, label='y=x')
    ax.set_xlabel('Theoretical Normal Quantiles')
    ax.set_ylabel('VSN-Normalized Quantiles')
    ax.set_title('C. QQ Plot — VSN vs. Normal', fontweight='bold')
    ax.legend(fontsize=8)

    # Panel D: Boxplot comparison — raw vs VSN
    ax = axes[1, 1]
    n_samples = len(sample_cols)
    positions_raw = np.arange(n_samples) * 2.5
    positions_vsn = positions_raw + 1

    raw_box_data = [raw_log2[c].dropna().values for c in sample_cols]
    vsn_box_data = [vsn_data[c].dropna().values for c in sample_cols]

    bp1 = ax.boxplot(raw_box_data, positions=positions_raw, widths=0.8,
                     patch_artist=True, showfliers=False)
    bp2 = ax.boxplot(vsn_box_data, positions=positions_vsn, widths=0.8,
                     patch_artist=True, showfliers=False)
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.4)
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_xticks(positions_raw + 0.5)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('Intensity (log2 scale)')
    ax.set_title('D. Raw (light) vs VSN (dark)', fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()


def page3_imputation(pdf, vsn_data, diff_df, sample_cols, m9_cols, lig_cols):
    """Page 3: Perseus imputation visualization."""
    print("[Page 3] Perseus imputation...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('Page 3: Perseus-Style Imputation', fontsize=16, fontweight='bold', y=0.98)

    # Recreate imputation to show observed vs imputed
    DOWNSHIFT, WIDTH = 1.8, 0.3
    np.random.seed(42)
    imputed_data = vsn_data[sample_cols].copy()
    imp_mask = pd.DataFrame(False, index=vsn_data.index, columns=sample_cols)
    imp_params = {}

    for col in sample_cols:
        valid = vsn_data[col].dropna()
        if len(valid) > 0:
            mu, sigma = valid.mean(), valid.std()
            imp_mu = mu - DOWNSHIFT * sigma
            imp_sigma = WIDTH * sigma
            missing = vsn_data[col].isna()
            n_miss = missing.sum()
            if n_miss > 0:
                imputed_data.loc[missing, col] = np.random.normal(imp_mu, imp_sigma, n_miss)
                imp_mask.loc[missing, col] = True
            imp_params[col] = (mu, sigma, imp_mu, imp_sigma, n_miss)

    labels = [get_sample_label(match_sample_column(c)) for c in sample_cols]
    colors = [M9_COLOR if SAMPLE_GROUPS.get(match_sample_column(c)) == 'M9' else LIG_COLOR
              for c in sample_cols]

    # Panel A: VSN distribution with imputed distribution overlay (global)
    ax = axes[0, 0]
    all_observed = vsn_data[sample_cols].values.flatten()
    all_observed = all_observed[~np.isnan(all_observed)]
    all_imputed_vals = []
    for col in sample_cols:
        imp_vals = imputed_data.loc[imp_mask[col], col].values
        all_imputed_vals.extend(imp_vals)
    all_imputed_vals = np.array(all_imputed_vals)

    bins = np.linspace(min(all_observed.min(), all_imputed_vals.min()) - 1,
                       all_observed.max() + 1, 80)
    ax.hist(all_observed, bins=bins, density=True, alpha=0.6, color=DN_COLOR,
            label=f'Observed (n={len(all_observed):,})', edgecolor='none')
    ax.hist(all_imputed_vals, bins=bins, density=True, alpha=0.6, color=UP_COLOR,
            label=f'Imputed (n={len(all_imputed_vals):,})', edgecolor='none')
    ax.set_xlabel('VSN-transformed intensity')
    ax.set_ylabel('Density')
    ax.set_title('A. Observed vs Imputed Values (global)', fontweight='bold')
    ax.legend(fontsize=9)

    # Panel B: Per-sample density — observed (solid) vs imputed (dashed)
    ax = axes[0, 1]
    from scipy.stats import gaussian_kde
    for i, col in enumerate(sample_cols):
        obs_vals = vsn_data[col].dropna().values
        imp_vals = imputed_data.loc[imp_mask[col], col].values
        x_range = np.linspace(0, 30, 300)
        if len(obs_vals) > 10:
            kde = gaussian_kde(obs_vals)
            ax.plot(x_range, kde(x_range), color=colors[i], alpha=0.6, linewidth=1)
        if len(imp_vals) > 10:
            kde = gaussian_kde(imp_vals)
            ax.plot(x_range, kde(x_range), color=colors[i], alpha=0.6, linewidth=1, linestyle='--')
    # Legend entries
    ax.plot([], [], 'k-', linewidth=1.5, label='Observed')
    ax.plot([], [], 'k--', linewidth=1.5, label='Imputed')
    ax.set_xlabel('VSN-transformed intensity')
    ax.set_ylabel('Density')
    ax.set_title('B. Per-Sample: Observed (solid) vs Imputed (dashed)', fontweight='bold')
    ax.legend(fontsize=9)

    # Panel C: Missing values per protein (histogram)
    ax = axes[1, 0]
    n_missing_per_protein = vsn_data[sample_cols].isna().sum(axis=1)
    ax.hist(n_missing_per_protein, bins=range(0, len(sample_cols) + 2),
            color='#34495e', alpha=0.8, edgecolor='white', align='left')
    ax.set_xlabel('Number of Missing Values (out of 8 samples)')
    ax.set_ylabel('Number of Proteins')
    ax.set_title('C. Missing Values per Protein', fontweight='bold')
    ax.set_xticks(range(0, len(sample_cols) + 1))

    # Panel D: Correlation before vs after imputation
    ax = axes[1, 1]
    # Before: pairwise complete
    complete_before = vsn_data[sample_cols].dropna()
    corr_before = complete_before.corr() if len(complete_before) > 50 else vsn_data[sample_cols].corr(min_periods=50)
    # After: complete (imputed)
    corr_after = imputed_data.corr()

    corr_labels_short = [get_sample_label(match_sample_column(c)).split('_')[0] for c in sample_cols]
    upper = np.triu_indices(len(sample_cols), k=1)
    before_vals = corr_before.values[upper]
    after_vals = corr_after.values[upper]
    ax.scatter(before_vals, after_vals, s=30, alpha=0.7, c='#2c3e50', edgecolors='white', linewidth=0.5)
    lims = [min(before_vals.min(), after_vals.min()) - 0.01,
            max(before_vals.max(), after_vals.max()) + 0.01]
    ax.plot(lims, lims, 'r--', linewidth=1, alpha=0.7, label='y=x')
    ax.set_xlabel('Correlation (before imputation)')
    ax.set_ylabel('Correlation (after imputation)')
    ax.set_title('D. Pairwise Correlation: Before vs After', fontweight='bold')
    ax.legend(fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()


def page4_de(pdf, diff_df):
    """Page 4: Differential expression results."""
    print("[Page 4] Differential expression...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('Page 4: Differential Expression (limma)', fontsize=16, fontweight='bold', y=0.98)

    # Panel A: Volcano plot
    ax = axes[0, 0]
    valid = diff_df['adj_p_value'].notna() & diff_df['log2FC'].notna()
    df = diff_df[valid].copy()
    df['neg_log10p'] = -np.log10(df['adj_p_value'].clip(lower=1e-300))

    ns = df[df['direction'] == 'ns']
    up = df[df['direction'] == 'up_in_lignin']
    dn = df[df['direction'] == 'down_in_lignin']

    ax.scatter(ns['log2FC'], ns['neg_log10p'], s=4, alpha=0.3, c='grey', edgecolors='none', label=f'NS ({len(ns)})')
    ax.scatter(up['log2FC'], up['neg_log10p'], s=6, alpha=0.5, c=UP_COLOR, edgecolors='none', label=f'Up ({len(up)})')
    ax.scatter(dn['log2FC'], dn['neg_log10p'], s=6, alpha=0.5, c=DN_COLOR, edgecolors='none', label=f'Down ({len(dn)})')
    ax.axhline(-np.log10(0.05), color='grey', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.axvline(1, color='grey', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.axvline(-1, color='grey', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.set_xlabel('log2 Fold Change (M9+lignin / M9)')
    ax.set_ylabel('-log10(adjusted p-value)')
    ax.set_title('A. Volcano Plot', fontweight='bold')
    ax.legend(fontsize=8, markerscale=2)

    # Panel B: P-value histogram
    ax = axes[0, 1]
    p_vals = diff_df['p_value'].dropna()
    ax.hist(p_vals, bins=50, color='#34495e', alpha=0.8, edgecolor='white')
    ax.axhline(len(p_vals) / 50, color='red', linestyle='--', linewidth=1,
               alpha=0.7, label='Uniform expectation')
    ax.set_xlabel('Raw p-value')
    ax.set_ylabel('Frequency')
    ax.set_title('B. P-value Distribution', fontweight='bold')
    ax.legend(fontsize=9)

    # Panel C: log2FC distribution
    ax = axes[1, 0]
    fc = diff_df['log2FC'].dropna()
    ax.hist(fc, bins=80, color='#34495e', alpha=0.8, edgecolor='none')
    ax.axvline(0, color='black', linewidth=0.8)
    ax.axvline(1, color='red', linestyle='--', linewidth=0.8, alpha=0.6, label='|log2FC|=1')
    ax.axvline(-1, color='red', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.set_xlabel('log2 Fold Change')
    ax.set_ylabel('Frequency')
    ax.set_title('C. Fold Change Distribution', fontweight='bold')
    ax.legend(fontsize=9)

    # Panel D: DE protein counts by category
    ax = axes[1, 1]
    cats = {
        'Both conditions': len(diff_df[diff_df['category'] == 'both']),
        'M9-specific\n(imputed in lignin)': len(diff_df[diff_df['category'] == 'M9_specific']),
        'Lignin-specific\n(imputed in M9)': len(diff_df[diff_df['category'] == 'lignin_specific']),
    }
    sig_counts = {}
    for cat_label, cat_key in [('Both conditions', 'both'),
                                ('M9-specific\n(imputed in lignin)', 'M9_specific'),
                                ('Lignin-specific\n(imputed in M9)', 'lignin_specific')]:
        sub = diff_df[diff_df['category'] == cat_key]
        sig_counts[cat_label] = sub['significant'].sum()

    x = np.arange(len(cats))
    bars1 = ax.bar(x, cats.values(), color='#bdc3c7', edgecolor='white', label='Total')
    bars2 = ax.bar(x, sig_counts.values(), color=UP_COLOR, alpha=0.7, edgecolor='white', label='Significant')
    ax.set_xticks(x)
    ax.set_xticklabels(cats.keys(), fontsize=9)
    ax.set_ylabel('Number of Proteins')
    ax.set_title('D. Proteins by Detection Category', fontweight='bold')
    ax.legend(fontsize=9)
    for bar, val in zip(bars1, cats.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                str(val), ha='center', fontsize=8, color='grey')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()


def page5_community(pdf, em_rel):
    """Page 5: Community composition."""
    print("[Page 5] Community composition...")
    if em_rel is None:
        print("  [SKIP] EM data not available")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('Page 5: Community Composition (EM Deconvolution)', fontsize=16, fontweight='bold', y=0.98)

    m9_c = [c for c in em_rel.columns if 'M9_lignin' not in c and 'M9' in c]
    lig_c = [c for c in em_rel.columns if 'M9_lignin' in c]

    m9_mean = em_rel[m9_c].mean(axis=1).sort_values(ascending=False)
    lig_mean = em_rel[lig_c].mean(axis=1).sort_values(ascending=False)
    strain_order = m9_mean.index.tolist()

    colors = [STRAIN_COLORS.get(s, '#ccc') for s in strain_order]

    # Panel A: Pie chart — M9
    ax = axes[0, 0]
    def autopct_func(pct):
        return f'{pct:.1f}%' if pct >= 2.0 else ''
    ax.pie(m9_mean.values, labels=None, colors=colors, autopct=autopct_func,
           pctdistance=0.75, startangle=90, counterclock=False,
           wedgeprops={'edgecolor': 'white', 'linewidth': 0.8})
    ax.set_title('A. M9 (control) — Mean Composition', fontweight='bold')

    # Panel B: Pie chart — Lignin
    ax = axes[0, 1]
    colors_lig = [STRAIN_COLORS.get(s, '#ccc') for s in lig_mean.index]
    ax.pie(lig_mean.values, labels=None, colors=colors_lig, autopct=autopct_func,
           pctdistance=0.75, startangle=90, counterclock=False,
           wedgeprops={'edgecolor': 'white', 'linewidth': 0.8})
    ax.set_title('B. M9 + Lignin — Mean Composition', fontweight='bold')

    # Panel C: Stacked bar chart — all samples
    ax = axes[1, 0]
    all_cols = m9_c + lig_c
    bottom = np.zeros(len(all_cols))
    for strain in strain_order:
        vals = em_rel.loc[strain, all_cols].values
        color = STRAIN_COLORS.get(strain, '#ccc')
        ax.bar(range(len(all_cols)), vals, bottom=bottom, color=color,
               label=strain, edgecolor='none', width=0.8)
        bottom += vals
    ax.set_xticks(range(len(all_cols)))
    col_labels = []
    for c in all_cols:
        if 'M9_lignin' in c:
            col_labels.append(c.split('_')[0] + '_Lig')
        else:
            col_labels.append(c.split('_')[0] + '_M9')
    ax.set_xticklabels(col_labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Relative Abundance (%)')
    ax.set_title('C. All Samples — Stacked Bar', fontweight='bold')
    ax.set_ylim(0, 105)

    # Panel D: Condition comparison (paired bar)
    ax = axes[1, 1]
    x = np.arange(len(strain_order))
    width = 0.35
    m9_vals = [m9_mean.get(s, 0) for s in strain_order]
    lig_vals = [lig_mean.get(s, 0) for s in strain_order]
    ax.bar(x - width/2, m9_vals, width, label='M9', color=M9_COLOR, alpha=0.8)
    ax.bar(x + width/2, lig_vals, width, label='M9+lignin', color=LIG_COLOR, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(strain_order, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Relative Abundance (%)')
    ax.set_title('D. M9 vs Lignin — Per Strain', fontweight='bold')
    ax.set_yscale('log')
    ax.set_ylim(0.01, 100)
    ax.legend(fontsize=9)

    # Shared legend for pie charts
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=STRAIN_COLORS.get(s, '#ccc'), label=s) for s in strain_order]
    fig.legend(handles=legend_elements, loc='lower center', ncol=6, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()


def page6_summary(pdf):
    """Page 6: Method summary table."""
    print("[Page 6] Method summary table...")
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.axis('off')
    fig.suptitle('Page 6: Analysis Pipeline Summary', fontsize=16, fontweight='bold', y=0.97)

    summary_text = """
┌─────┬──────────────────────────────┬─────────────────────────────────────┬───────────────────────────────────┐
│ Step│ Method                       │ Package / Tool                      │ Reference                         │
├─────┼──────────────────────────────┼─────────────────────────────────────┼───────────────────────────────────┤
│  0  │ DIA-NN search (library-free) │ DIA-NN 2.2.0                        │ Demichev et al. (2020) Nat Meth   │
│  1  │ Quality control & filtering  │ Python (pandas, numpy)              │ —                                 │
│  2  │ VSN normalization            │ R vsn package                       │ Huber et al. (2002) Bioinf        │
│  3  │ Perseus-style imputation     │ Python (numpy)                      │ Tyanova et al. (2016) Nat Meth    │
│  4  │ limma eBayes DE analysis     │ R limma (trend=T, robust=T)         │ Ritchie et al. (2015) NAR         │
│  5  │ BH FDR correction            │ R limma / Python statsmodels        │ Benjamini & Hochberg (1995) JRSS  │
│  6  │ GO enrichment (primary)      │ Fisher's exact + BH FDR             │ Ashburner et al. (2000) Nat Genet │
│  6b │ Keyword classification       │ Python (regex, supplementary)       │ COG-inspired (Galperin 2021 NAR)  │
│  7  │ EM strain deconvolution      │ Python (custom EM)                  │ Nesvizhskii et al. (2003) AC      │
│  8  │ Biomass estimation           │ Peptide intensity summation         │ Kleiner et al. (2017) Nat Commun  │
└─────┴──────────────────────────────┴─────────────────────────────────────┴───────────────────────────────────┘

Key Parameters:
  • VSN normalization: variance stabilizing transformation (approximately log2 scale)
  • Imputation: N(μ − 1.8σ, 0.3σ) per sample (MNAR assumption)
  • limma: eBayes(trend=TRUE, robust=TRUE), contrast M9_lignin − M9
  • Significance: |log2FC| > 1 and BH-adjusted p < 0.05
  • EM deconvolution: max_iter=100, tol=1e−6, pseudocount=1.0
  • Filter: ≥3/4 valid values in at least one condition

Data Flow:
  Raw .d files → DIA-NN → PG matrix (4,304 PGs × 8 samples)
  → Contaminant removal (175 CONT_) → VSN normalization
  → Perseus imputation (12,797 NaN filled)
  → limma DE (3,986 testable proteins)
  → Functional annotation + EM strain deconvolution
  → Publication figures
"""

    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
            fontsize=9.5, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#dee2e6'))

    pdf.savefig(fig, bbox_inches='tight')
    plt.close()


def main():
    set_pub_style()
    raw_data, vsn_data, diff_df, em_rel, sample_cols, m9_cols, lig_cols = load_data()

    outpath = os.path.join(FIG_DIR, "analysis_walkthrough.pdf")
    os.makedirs(FIG_DIR, exist_ok=True)

    print(f"\n[OUTPUT] Generating: {outpath}")
    with PdfPages(outpath) as pdf:
        page1_raw_data(pdf, raw_data, sample_cols, m9_cols, lig_cols)
        page2_vsn(pdf, raw_data, vsn_data, sample_cols, m9_cols, lig_cols)
        page3_imputation(pdf, vsn_data, diff_df, sample_cols, m9_cols, lig_cols)
        page4_de(pdf, diff_df)
        page5_community(pdf, em_rel)
        page6_summary(pdf)

    print(f"\n[DONE] Analysis walkthrough saved: {outpath}")
    print(f"  6 pages covering: raw data → VSN → imputation → DE → community → summary")


if __name__ == "__main__":
    main()
