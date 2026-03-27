#!/usr/bin/env python3
"""
Improved Heatmap Analysis v2.0
==============================
1) Perseus-style missing value imputation (downshifted normal distribution)
2) Tiered protein classification (both/condition-specific/sparse)
3) Strain-unique vs shared peptide annotation per protein group
4) Improved heatmap with imputed value marking + strain overlap annotation

References:
- Lazar et al. (2016) J Proteome Res - mixed MCAR/MNAR imputation
- Perseus workflow (Tyanova et al.) - downshifted normal distribution
- Goeminne et al. (2025) Briefings Bioinform - metaproteomics imputation evaluation

Author: Claude Code
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

NORD_CMAP = LinearSegmentedColormap.from_list('nord', ['#3F6FA0', '#d9d9d9', '#B36A6A'], N=100)

# ===== Configuration =====
DEFAULT_WORKDIR = os.path.dirname(os.path.abspath(__file__))
WORKDIR = os.environ.get("BLISG_WORKDIR", DEFAULT_WORKDIR)
DIANN_DIR = os.environ.get("BLISG_DIANN_DIR", os.path.join(WORKDIR, "diann_output"))
OUTDIR_TSV = os.environ.get("BLISG_RESULTS_DIR", os.path.join(WORKDIR, "results"))
OUTDIR = os.environ.get("BLISG_FIG_DIR", os.path.join(OUTDIR_TSV, "figures"))
PG_MATRIX = os.path.join(DIANN_DIR, "report.pg_matrix.tsv")
FUNC_ANNOT = os.path.join(OUTDIR_TSV, "functional_annotation.tsv")
DIFF_ANALYSIS = os.path.join(OUTDIR_TSV, "differential_analysis.tsv")
PEPTIDE_MAPPING = os.path.join(OUTDIR_TSV, "peptide_strain_mapping.tsv")
DIANN_REPORT = os.path.join(DIANN_DIR, "report.parquet")
FASTA_FILE = os.environ.get("BLISG_FASTA", os.path.join(WORKDIR, "combined_11strains.fasta"))
os.makedirs(OUTDIR, exist_ok=True)

# Sample mapping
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

STRAIN_FULL_NAMES = {
    "S01": "B.safensis_CEW-AP100",
    "S02": "B.paralicheniformis_CEW1W",
    "S03": "B.altitudinis_G6S2",
    "S04": "B.subtilis_KF24",
    "S05": "L.pakistanensis_LY92",
    "S06": "B.velezensis_MB7B11",
    "S07": "B.toyonensis_PueblaS2",
    "S08": "B.velezensis_MB7B13",
    "S09": "B.subtilis_D9B56",
    "S10": "B.licheniformis_D9B45",
    "S11": "Paenibacillus_sp_11B",
}

STRAIN_SHORT = {
    "B.safensis_CEW-AP100": "B.saf",
    "B.paralicheniformis_CEW1W": "B.para",
    "B.altitudinis_G6S2": "B.alt",
    "B.subtilis_KF24": "B.sub(K)",
    "L.pakistanensis_LY92": "L.pak",
    "B.velezensis_MB7B11": "B.vel(11)",
    "B.toyonensis_PueblaS2": "B.toy",
    "B.velezensis_MB7B13": "B.vel(13)",
    "B.subtilis_D9B56": "B.sub(D)",
    "B.licheniformis_D9B45": "B.lic",
    "Paenibacillus_sp_11B": "Paeni",
}

# Strain colors for annotation
STRAIN_COLORS = {
    "B.saf": "#1f77b4",
    "B.para": "#ff7f0e",
    "B.alt": "#2ca02c",
    "B.sub(K)": "#d62728",
    "L.pak": "#9467bd",
    "B.vel(11)": "#8c564b",
    "B.toy": "#e377c2",
    "B.vel(13)": "#7f7f7f",
    "B.sub(D)": "#bcbd22",
    "B.lic": "#17becf",
    "Paeni": "#ff1493",
}

# Perseus imputation parameters
PERSEUS_DOWNSHIFT = 1.8  # standard deviations to downshift
PERSEUS_WIDTH = 0.3  # width relative to sample SD

# Minimum valid values per condition for tier classification
MIN_VALID_PER_GROUP = 3  # out of 4 replicates


def match_sample_column(col_name):
    """Match sample column to sample ID."""
    for sample_id in SAMPLE_GROUPS:
        if sample_id in str(col_name):
            return sample_id
    return None


def get_sample_label(sample_id):
    """Get readable sample label."""
    parts = sample_id.split('_')
    q_id = parts[-1] if parts else sample_id
    condition = SAMPLE_GROUPS.get(sample_id, 'unknown')
    return f"{q_id}_{condition}"


def truncate_desc(desc, max_len=45):
    """Truncate description to max length."""
    desc = str(desc)
    for suffix in [' [Bacillus', ' [Bacillaceae', ' [Bacteria', ' [Paenibacillus',
                   ' [Lysinibacillus', ' [Firmicutes']:
        if suffix in desc:
            desc = desc.split(suffix)[0]
    if len(desc) > max_len:
        return desc[:max_len - 2] + '..'
    return desc


# =========================================================================
# Part 1: Load Data
# =========================================================================
def load_all_data():
    """Load all required data files."""
    print("=" * 70)
    print("IMPROVED HEATMAP ANALYSIS v2.0")
    print("Perseus-style imputation + Strain-resolved analysis")
    print("=" * 70)

    print("\n[1] Loading data...")

    # PG matrix
    pg = pd.read_csv(PG_MATRIX, sep='\t', index_col=0)
    sample_cols = [c for c in pg.columns if match_sample_column(c)]
    print(f"  PG matrix: {len(pg):,} protein groups × {len(sample_cols)} samples")

    # Functional annotation
    func_df = pd.read_csv(FUNC_ANNOT, sep='\t')
    print(f"  Functional annotation: {len(func_df):,} proteins")

    # Differential analysis
    diff_df = pd.read_csv(DIFF_ANALYSIS, sep='\t')
    print(f"  Differential analysis: {len(diff_df):,} entries")

    # Peptide-strain mapping
    pep_map = pd.read_csv(PEPTIDE_MAPPING, sep='\t')
    print(f"  Peptide-strain mapping: {len(pep_map):,} peptides")

    # Split sample columns by condition
    m9_cols = [c for c in sample_cols if SAMPLE_GROUPS.get(match_sample_column(c)) == 'M9']
    lignin_cols = [c for c in sample_cols if SAMPLE_GROUPS.get(match_sample_column(c)) == 'M9_lignin']
    print(f"  M9 samples: {len(m9_cols)}, M9+lignin samples: {len(lignin_cols)}")

    return pg, func_df, diff_df, pep_map, sample_cols, m9_cols, lignin_cols


# =========================================================================
# Part 2: Strain Overlap Annotation
# =========================================================================
def annotate_strain_overlap(pg, pep_map, diff_df):
    """
    For each protein group, calculate:
    - n_strains: number of strains in the group
    - n_unique_peptides: strain-unique peptides
    - n_shared_peptides: shared peptides
    - strain_uniqueness_score: % unique peptides
    """
    print("\n[2] Annotating strain overlap...")

    # Build protein group -> peptide mapping from peptide_strain_mapping
    # Each peptide has a list of proteins it maps to
    pg_peptide_info = {}

    for _, row in pep_map.iterrows():
        peptide = row['peptide']
        proteins_str = row['proteins']
        attribution = row['strain_attribution']

        # Find which protein groups contain these proteins
        proteins = proteins_str.split(';')
        for pg_id in pg.index:
            pg_members = set(pg_id.split(';'))
            if pg_members.intersection(set(proteins)):
                if pg_id not in pg_peptide_info:
                    pg_peptide_info[pg_id] = {'unique': 0, 'shared': 0}
                if attribution == 'strain_unique':
                    pg_peptide_info[pg_id]['unique'] += 1
                else:
                    pg_peptide_info[pg_id]['shared'] += 1

    # Create annotation dataframe
    overlap_data = []
    for pg_id in pg.index:
        members = pg_id.split(';')
        strains = set()
        for m in members:
            sid = m.split('|')[0] if '|' in m else ''
            if sid in STRAIN_FULL_NAMES:
                strains.add(sid)

        n_strains = len(strains)
        primary_strain = list(strains)[0] if strains else 'CONT'
        strain_name = STRAIN_FULL_NAMES.get(primary_strain, 'Contaminant')

        pep_info = pg_peptide_info.get(pg_id, {'unique': 0, 'shared': 0})
        total_pep = pep_info['unique'] + pep_info['shared']
        uniqueness_score = pep_info['unique'] / total_pep * 100 if total_pep > 0 else 0

        overlap_data.append({
            'protein_group': pg_id,
            'n_strains': n_strains,
            'primary_strain_id': primary_strain,
            'primary_strain_name': strain_name,
            'n_unique_peptides': pep_info['unique'],
            'n_shared_peptides': pep_info['shared'],
            'total_peptides': total_pep,
            'strain_uniqueness_pct': round(uniqueness_score, 1),
            'is_single_strain': n_strains == 1,
        })

    overlap_df = pd.DataFrame(overlap_data)
    print(f"  Annotated {len(overlap_df):,} protein groups")
    print(f"  Single-strain groups: {overlap_df['is_single_strain'].sum():,} "
          f"({overlap_df['is_single_strain'].mean()*100:.1f}%)")
    print(f"  Multi-strain groups: {(~overlap_df['is_single_strain']).sum():,} "
          f"({(~overlap_df['is_single_strain']).mean()*100:.1f}%)")
    print(f"  Mean strain uniqueness: {overlap_df['strain_uniqueness_pct'].mean():.1f}%")

    return overlap_df


# =========================================================================
# Part 3: Tiered Protein Classification + Perseus Imputation
# =========================================================================
def classify_and_impute(pg, sample_cols, m9_cols, lignin_cols):
    """
    Tier 1: Both conditions ≥3/4 valid → Perseus-style imputation
    Tier 2: One condition ≥3/4, other 0-1 → condition-specific (no imputation)
    Tier 3: Both ≤2/4 → sparse (exclude)

    Perseus-style imputation:
    - For each sample, fit a normal distribution to observed log2 intensities
    - Draw missing values from N(μ - 1.8σ, 0.3σ)
    """
    print("\n[3] Classifying proteins and applying Perseus-style imputation...")

    # Extract intensity data, replace 0 with NaN
    data = pg[sample_cols].copy()
    data = data.replace(0, np.nan)

    # Count valid values per condition
    n_valid_m9 = data[m9_cols].notna().sum(axis=1)
    n_valid_lignin = data[lignin_cols].notna().sum(axis=1)

    # Classify proteins into tiers
    tier = pd.Series('sparse', index=data.index, name='tier')

    # Tier 1: Both conditions have ≥MIN_VALID valid values
    both_ok = (n_valid_m9 >= MIN_VALID_PER_GROUP) & (n_valid_lignin >= MIN_VALID_PER_GROUP)
    tier[both_ok] = 'both'

    # Tier 2: Condition-specific
    m9_specific = (n_valid_m9 >= MIN_VALID_PER_GROUP) & (n_valid_lignin <= 1)
    lignin_specific = (n_valid_lignin >= MIN_VALID_PER_GROUP) & (n_valid_m9 <= 1)
    tier[m9_specific] = 'M9_specific'
    tier[lignin_specific] = 'lignin_specific'

    # Tier 2b: Moderate evidence in one condition
    m9_moderate = (n_valid_m9 >= MIN_VALID_PER_GROUP) & (~both_ok) & (~m9_specific)
    lignin_moderate = (n_valid_lignin >= MIN_VALID_PER_GROUP) & (~both_ok) & (~lignin_specific)
    tier[m9_moderate] = 'M9_enriched'
    tier[lignin_moderate] = 'lignin_enriched'

    tier_counts = tier.value_counts()
    print(f"  Tier classification:")
    for t, n in tier_counts.items():
        print(f"    {t}: {n:,}")

    # ---- Perseus-style imputation ----
    # Step 1: Log2 transform
    data_log2 = np.log2(data)

    # Step 2: Per-sample distribution parameters
    sample_params = {}
    for col in sample_cols:
        valid = data_log2[col].dropna()
        if len(valid) > 0:
            mu = valid.mean()
            sigma = valid.std()
            sample_params[col] = {
                'mu': mu, 'sigma': sigma,
                'imp_mu': mu - PERSEUS_DOWNSHIFT * sigma,
                'imp_sigma': PERSEUS_WIDTH * sigma,
            }

    print(f"\n  Per-sample imputation parameters:")
    print(f"  {'Sample':<25} {'μ_obs':>8} {'σ_obs':>8} {'μ_imp':>8} {'σ_imp':>8}")
    for col in sample_cols:
        p = sample_params[col]
        sid = match_sample_column(col)
        label = get_sample_label(sid)
        print(f"  {label:<25} {p['mu']:>8.2f} {p['sigma']:>8.2f} "
              f"{p['imp_mu']:>8.2f} {p['imp_sigma']:>8.2f}")

    # Step 3: Apply Perseus imputation to ALL missing values
    # All NaN treated as MNAR (below detection limit) — standard Perseus approach
    data_imputed = data_log2.copy()
    imputed_mask = pd.DataFrame(False, index=data.index, columns=sample_cols)

    np.random.seed(42)  # reproducibility
    for col in sample_cols:
        p = sample_params[col]
        for pg_id in data.index:
            if pd.isna(data_log2.loc[pg_id, col]):
                imputed_val = np.random.normal(p['imp_mu'], p['imp_sigma'])
                data_imputed.loc[pg_id, col] = imputed_val
                imputed_mask.loc[pg_id, col] = True

    n_imputed = imputed_mask.sum().sum()
    n_total_na = data_log2.isna().sum().sum()
    print(f"\n  Total NaN cells: {n_total_na:,}")
    print(f"  Imputed cells (ALL): {n_imputed:,} ({n_imputed/n_total_na*100:.1f}% of NaN)")
    print(f"  Remaining NaN: {n_total_na - n_imputed:,}")

    return data_log2, data_imputed, imputed_mask, tier, n_valid_m9, n_valid_lignin


# =========================================================================
# Part 4: Generate Improved Heatmaps
# =========================================================================
def select_balanced_proteins(func_df, top_n=50):
    """
    Select top DE proteins with balanced representation:
    1. Prioritize 'both' tier (real log2FC) — 60% of slots
    2. Add condition-specific — 40% of slots, balanced M9 vs lignin
    3. Ensure strain diversity (max 40% from any single strain)
    """
    # --- Part A: Significant DE with real log2FC (tier=both) ---
    sig_df = func_df[(func_df['significant'] == True) &
                      (func_df['category'] == 'both')].copy()
    sig_df['abs_fc'] = sig_df['log2FC'].abs()

    n_quant = int(top_n * 0.6)  # 60% quantitative DE
    n_cond = top_n - n_quant     # 40% condition-specific

    # Select top quantitative, balanced by direction
    sig_up = sig_df[sig_df['direction'] == 'up_in_lignin'].nlargest(n_quant, 'abs_fc')
    sig_down = sig_df[sig_df['direction'] == 'down_in_lignin'].nlargest(n_quant, 'abs_fc')
    # Interleave: take equal numbers from each direction
    n_each = n_quant // 2
    quant_selected = pd.concat([
        sig_up.head(n_each),
        sig_down.head(n_each),
        sig_up.iloc[n_each:n_each + (n_quant - 2 * n_each)]  # remainder
    ])

    # --- Part B: Condition-specific proteins ---
    m9_spec = func_df[func_df['direction'] == 'M9_specific'].copy()
    lig_spec = func_df[func_df['direction'] == 'lignin_specific'].copy()

    # For condition-specific, rank by mean intensity (most abundant = most reliable)
    for df in [m9_spec, lig_spec]:
        if 'mean_log2_M9' in df.columns and 'mean_log2_lignin' in df.columns:
            df['mean_intensity'] = df[['mean_log2_M9', 'mean_log2_lignin']].max(axis=1)
        else:
            df['mean_intensity'] = 0

    n_m9 = n_cond // 2
    n_lig = n_cond - n_m9
    cond_selected = pd.concat([
        m9_spec.nlargest(n_m9, 'mean_intensity'),
        lig_spec.nlargest(n_lig, 'mean_intensity'),
    ])

    # --- Combine and enforce strain diversity ---
    combined = pd.concat([quant_selected, cond_selected]).drop_duplicates(subset='protein_group')

    # Check strain distribution
    strain_counts = combined['strain_name'].value_counts()
    max_per_strain = int(top_n * 0.4)

    if strain_counts.max() > max_per_strain:
        # Trim overrepresented strains and backfill from other strains
        final_ids = []
        strain_quota = {}
        remaining_pool = func_df[
            (func_df['significant'] == True) |
            (func_df['direction'].isin(['M9_specific', 'lignin_specific']))
        ].copy()
        remaining_pool['abs_fc'] = remaining_pool['log2FC'].abs().fillna(0)
        remaining_pool.loc[remaining_pool['direction'].isin(
            ['M9_specific', 'lignin_specific']), 'abs_fc'] = \
            remaining_pool.loc[remaining_pool['direction'].isin(
                ['M9_specific', 'lignin_specific']), ['mean_log2_M9', 'mean_log2_lignin']].max(axis=1)

        for _, row in combined.iterrows():
            strain = row['strain_name']
            strain_quota[strain] = strain_quota.get(strain, 0) + 1
            if strain_quota[strain] <= max_per_strain:
                final_ids.append(row['protein_group'])

        # Backfill from underrepresented strains
        if len(final_ids) < top_n:
            used = set(final_ids)
            backfill = remaining_pool[~remaining_pool['protein_group'].isin(used)]
            backfill = backfill.sort_values('abs_fc', ascending=False)
            for _, row in backfill.iterrows():
                if len(final_ids) >= top_n:
                    break
                strain = row['strain_name']
                if strain_quota.get(strain, 0) < max_per_strain:
                    final_ids.append(row['protein_group'])
                    strain_quota[strain] = strain_quota.get(strain, 0) + 1

        combined = func_df[func_df['protein_group'].isin(final_ids)].drop_duplicates(
            subset='protein_group')

    return combined.head(top_n)


def generate_heatmap_v2(data_imputed, imputed_mask, tier, func_df, overlap_df,
                        sample_cols, m9_cols, lignin_cols, top_n=50):
    """
    Generate improved heatmap with:
    - Perseus-imputed values
    - Imputed cell marking (dots)
    - Strain uniqueness annotation
    - Tiered protein information
    """
    print(f"\n[4] Generating improved heatmap (top {top_n} DE proteins)...")

    # Balanced protein selection
    combined = select_balanced_proteins(func_df, top_n)
    print(f"  Selected {len(combined)} proteins for heatmap")
    print(f"  Strain distribution:")
    for strain, count in combined['strain_name'].value_counts().head(10).items():
        short = STRAIN_SHORT.get(strain, strain[:8])
        print(f"    {short}: {count}")
    print(f"  Direction distribution:")
    for d, count in combined['direction'].value_counts().items():
        print(f"    {d}: {count}")

    # Match to data
    available_ids = [pg for pg in combined['protein_group'] if pg in data_imputed.index]
    if len(available_ids) == 0:
        print("  [ERROR] No proteins matched!")
        return
    print(f"  Matched {len(available_ids)} in imputed matrix")

    # Extract heatmap data
    hm_data = data_imputed.loc[available_ids, sample_cols].copy()
    hm_mask = imputed_mask.loc[available_ids, sample_cols].copy()

    # Z-score normalize per row
    row_means = hm_data.mean(axis=1, skipna=True)
    row_stds = hm_data.std(axis=1, skipna=True)
    row_stds = row_stds.replace(0, 1)  # avoid division by zero
    hm_z = hm_data.subtract(row_means, axis=0).divide(row_stds, axis=0)
    hm_z = hm_z.fillna(0)

    # Build overlap lookup
    overlap_lookup = overlap_df.set_index('protein_group')

    # Build row annotations
    row_labels = []
    row_strain_colors = []
    row_direction_colors = []
    row_uniqueness = []
    row_nstrains = []

    for pg_id in available_ids:
        # Get functional info
        pg_row = combined[combined['protein_group'] == pg_id].iloc[0]
        strain_name = str(pg_row.get('strain_name', ''))
        desc = str(pg_row.get('description', 'Unknown'))
        direction = str(pg_row.get('direction', ''))
        fc = pg_row.get('log2FC', 0)

        short_strain = STRAIN_SHORT.get(strain_name, strain_name[:5] if strain_name else '?')
        short_desc = truncate_desc(desc, max_len=42)
        label = f"[{short_strain}] {short_desc}"
        row_labels.append(label)

        # Strain color
        row_strain_colors.append(STRAIN_COLORS.get(short_strain, '#cccccc'))

        # Direction color
        if direction == 'up_in_lignin' or direction == 'lignin_specific':
            row_direction_colors.append('#B36A6A')
        elif direction == 'down_in_lignin' or direction == 'M9_specific':
            row_direction_colors.append('#3F6FA0')
        else:
            row_direction_colors.append('#999999')

        # Overlap info
        if pg_id in overlap_lookup.index:
            ol = overlap_lookup.loc[pg_id]
            if isinstance(ol, pd.DataFrame):
                ol = ol.iloc[0]
            row_uniqueness.append(ol.get('strain_uniqueness_pct', 0))
            row_nstrains.append(ol.get('n_strains', 1))
        else:
            row_uniqueness.append(0)
            row_nstrains.append(1)

    # Rename rows and columns
    hm_z.index = row_labels
    hm_mask.index = row_labels

    col_labels = {}
    col_colors = []
    for c in sample_cols:
        sid = match_sample_column(c)
        col_labels[c] = get_sample_label(sid)
        condition = SAMPLE_GROUPS.get(sid, 'unknown')
        col_colors.append('#3F6FA0' if condition == 'M9' else '#B36A6A')

    hm_z = hm_z.rename(columns=col_labels)
    hm_mask = hm_mask.rename(columns=col_labels)

    # ---- Plot with matplotlib (more control than clustermap) ----
    n_proteins = len(available_ids)
    fig_height = max(12, n_proteins * 0.38)

    # Create figure with gridspec for annotations
    fig = plt.figure(figsize=(16, fig_height))

    # Layout: [strain_bar | direction_bar | uniqueness_bar | main_heatmap | colorbar]
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(2, 6, figure=fig,
                  width_ratios=[0.3, 0.3, 0.8, 10, 0.3, 0.6],
                  height_ratios=[0.3, 10],
                  hspace=0.02, wspace=0.08)

    # --- Column condition bar (top) ---
    ax_col_bar = fig.add_subplot(gs[0, 3])
    col_color_array = np.array([1 if c == '#B36A6A' else 0 for c in col_colors]).reshape(1, -1)
    cmap_cond = ListedColormap(['#3F6FA0', '#B36A6A'])
    ax_col_bar.imshow(col_color_array, aspect='auto', cmap=cmap_cond, vmin=0, vmax=1)
    ax_col_bar.set_xticks([])
    ax_col_bar.set_yticks([])
    ax_col_bar.set_title('Condition', fontsize=8, pad=2)

    # --- Row strain color bar ---
    ax_strain = fig.add_subplot(gs[1, 0])
    for i, color in enumerate(row_strain_colors):
        ax_strain.add_patch(plt.Rectangle((0, i), 1, 1, facecolor=color, edgecolor='white', linewidth=0.3))
    ax_strain.set_xlim(0, 1)
    ax_strain.set_ylim(0, n_proteins)
    ax_strain.invert_yaxis()
    ax_strain.set_xticks([])
    ax_strain.set_yticks([])
    ax_strain.set_xlabel('Strain', fontsize=7, rotation=0)

    # --- Row direction color bar ---
    ax_dir = fig.add_subplot(gs[1, 1])
    for i, color in enumerate(row_direction_colors):
        ax_dir.add_patch(plt.Rectangle((0, i), 1, 1, facecolor=color, edgecolor='white', linewidth=0.3))
    ax_dir.set_xlim(0, 1)
    ax_dir.set_ylim(0, n_proteins)
    ax_dir.invert_yaxis()
    ax_dir.set_xticks([])
    ax_dir.set_yticks([])
    ax_dir.set_xlabel('DE', fontsize=7, rotation=0)

    # --- Strain uniqueness bar ---
    ax_uniq = fig.add_subplot(gs[1, 2])
    uniq_colors = []
    for u, ns in zip(row_uniqueness, row_nstrains):
        if ns == 1:
            uniq_colors.append('#6A9F6A')  # green = single strain
        elif u >= 50:
            uniq_colors.append('#f39c12')  # yellow = multi-strain, mostly unique
        else:
            uniq_colors.append('#B36A6A')  # red = multi-strain, mostly shared
    for i, (color, u, ns) in enumerate(zip(uniq_colors, row_uniqueness, row_nstrains)):
        ax_uniq.add_patch(plt.Rectangle((0, i), 1, 1, facecolor=color, edgecolor='white', linewidth=0.3))
        if ns > 1:
            ax_uniq.text(0.5, i + 0.5, f"{ns}S", ha='center', va='center', fontsize=5,
                        fontweight='bold', color='white')
    ax_uniq.set_xlim(0, 1)
    ax_uniq.set_ylim(0, n_proteins)
    ax_uniq.invert_yaxis()
    ax_uniq.set_xticks([])
    ax_uniq.set_yticks([])
    ax_uniq.set_xlabel('Strains', fontsize=7, rotation=0)

    # --- Main heatmap ---
    ax_main = fig.add_subplot(gs[1, 3])
    vmax = min(2.5, hm_z.abs().max().max())
    im = ax_main.imshow(hm_z.values, aspect='auto', cmap=NORD_CMAP,
                         vmin=-vmax, vmax=vmax, interpolation='none')

    # Mark imputed cells with small dots
    for i in range(hm_mask.shape[0]):
        for j in range(hm_mask.shape[1]):
            if hm_mask.iloc[i, j]:
                ax_main.plot(j, i, 'k.', markersize=2, alpha=0.5)

    # Tick labels
    ax_main.set_xticks(range(len(hm_z.columns)))
    ax_main.set_xticklabels(hm_z.columns, fontsize=8, rotation=45, ha='right')
    ax_main.set_yticks(range(n_proteins))
    ax_main.set_yticklabels(row_labels, fontsize=6.5, ha='right')

    # Grid lines
    for i in range(n_proteins + 1):
        ax_main.axhline(i - 0.5, color='white', linewidth=0.3)
    for j in range(len(sample_cols) + 1):
        ax_main.axvline(j - 0.5, color='white', linewidth=0.3)

    # --- Colorbar ---
    ax_cb = fig.add_subplot(gs[1, 5])
    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_label('Z-score (log2 intensity)', fontsize=9)

    # --- Title ---
    fig.suptitle(f'Top {n_proteins} Differentially Expressed Proteins\n'
                 f'(All missing values imputed, Perseus N(μ-1.8σ, 0.3σ))',
                 fontsize=14, fontweight='bold', y=0.98)

    # --- Legend ---
    legend_elements = [
        mpatches.Patch(facecolor='#3F6FA0', label='M9 (control)'),
        mpatches.Patch(facecolor='#B36A6A', label='M9+lignin'),
        plt.Line2D([0], [0], marker='.', color='k', label='Imputed value',
                    markerfacecolor='k', markersize=5, linestyle='None'),
        mpatches.Patch(facecolor='#6A9F6A', label='Single-strain group'),
        mpatches.Patch(facecolor='#f39c12', label='Multi-strain (≥50% unique)'),
        mpatches.Patch(facecolor='#B36A6A', edgecolor='black', linewidth=0.5,
                       label='Multi-strain (<50% unique)'),
    ]
    fig.legend(handles=legend_elements, loc='upper right',
               bbox_to_anchor=(0.99, 0.95), fontsize=7, frameon=True,
               title='Legend', title_fontsize=8)

    # Save
    outpath = os.path.join(OUTDIR, "heatmap_top_DE_v2_imputed.pdf")
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")

    return hm_z, hm_mask


def generate_strain_resolved_heatmap(data_imputed, imputed_mask, tier,
                                      func_df, overlap_df,
                                      sample_cols, m9_cols, lignin_cols, top_n=50):
    """
    Heatmap showing ONLY single-strain protein groups for clean strain attribution.
    """
    print(f"\n[5] Generating strain-resolved heatmap (single-strain groups only)...")

    single_strain_pgs = set(overlap_df[overlap_df['is_single_strain']]['protein_group'])

    # Filter functional annotation to single-strain proteins
    func_single = func_df[func_df['protein_group'].isin(single_strain_pgs)].copy()
    print(f"  Single-strain proteins in DE results: {len(func_single):,}")

    # Use balanced selection on single-strain subset
    combined = select_balanced_proteins(func_single, top_n)
    print(f"  Selected {len(combined)} single-strain proteins")
    print(f"  Strain distribution (single-strain):")
    for strain, count in combined['strain_name'].value_counts().head(10).items():
        short = STRAIN_SHORT.get(strain, strain[:8])
        print(f"    {short}: {count}")

    available_ids = [pg for pg in combined['protein_group'] if pg in data_imputed.index]
    if len(available_ids) == 0:
        print("  [ERROR] No single-strain proteins matched!")
        return
    print(f"  Matched {len(available_ids)} in imputed matrix")

    # Extract data
    hm_data = data_imputed.loc[available_ids, sample_cols].copy()
    hm_mask = imputed_mask.loc[available_ids, sample_cols].copy()

    # Z-score normalize
    row_means = hm_data.mean(axis=1, skipna=True)
    row_stds = hm_data.std(axis=1, skipna=True).replace(0, 1)
    hm_z = hm_data.subtract(row_means, axis=0).divide(row_stds, axis=0)
    hm_z = hm_z.fillna(0)

    overlap_lookup = overlap_df.set_index('protein_group')

    # Build labels
    row_labels = []
    row_strain_colors = []
    row_direction_colors = []
    strain_names_list = []

    for pg_id in available_ids:
        pg_row = combined[combined['protein_group'] == pg_id].iloc[0]
        strain_name = str(pg_row.get('strain_name', ''))
        desc = str(pg_row.get('description', 'Unknown'))
        direction = str(pg_row.get('direction', ''))

        short_strain = STRAIN_SHORT.get(strain_name, strain_name[:5] if strain_name else '?')
        short_desc = truncate_desc(desc, max_len=42)
        label = f"[{short_strain}] {short_desc}"
        row_labels.append(label)
        strain_names_list.append(short_strain)
        row_strain_colors.append(STRAIN_COLORS.get(short_strain, '#cccccc'))

        if direction in ('up_in_lignin', 'lignin_specific'):
            row_direction_colors.append('#B36A6A')
        elif direction in ('down_in_lignin', 'M9_specific'):
            row_direction_colors.append('#3F6FA0')
        else:
            row_direction_colors.append('#999999')

    hm_z.index = row_labels
    hm_mask.index = row_labels
    col_labels = {c: get_sample_label(match_sample_column(c)) for c in sample_cols}
    col_colors = ['#3F6FA0' if SAMPLE_GROUPS.get(match_sample_column(c)) == 'M9' else '#B36A6A'
                  for c in sample_cols]
    hm_z = hm_z.rename(columns=col_labels)
    hm_mask = hm_mask.rename(columns=col_labels)

    n_proteins = len(available_ids)
    fig_height = max(12, n_proteins * 0.38)

    fig = plt.figure(figsize=(15, fig_height))
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(2, 5, figure=fig,
                  width_ratios=[0.3, 0.3, 10, 0.3, 0.6],
                  height_ratios=[0.3, 10],
                  hspace=0.02, wspace=0.08)

    # Column condition bar
    ax_col = fig.add_subplot(gs[0, 2])
    col_arr = np.array([1 if c == '#B36A6A' else 0 for c in col_colors]).reshape(1, -1)
    ax_col.imshow(col_arr, aspect='auto', cmap=ListedColormap(['#3F6FA0', '#B36A6A']),
                  vmin=0, vmax=1)
    ax_col.set_xticks([])
    ax_col.set_yticks([])
    ax_col.set_title('Condition', fontsize=8, pad=2)

    # Strain bar
    ax_strain = fig.add_subplot(gs[1, 0])
    for i, color in enumerate(row_strain_colors):
        ax_strain.add_patch(plt.Rectangle((0, i), 1, 1, facecolor=color, edgecolor='white', lw=0.3))
    ax_strain.set_xlim(0, 1)
    ax_strain.set_ylim(0, n_proteins)
    ax_strain.invert_yaxis()
    ax_strain.set_xticks([])
    ax_strain.set_yticks([])
    ax_strain.set_xlabel('Strain', fontsize=7)

    # Direction bar
    ax_dir = fig.add_subplot(gs[1, 1])
    for i, color in enumerate(row_direction_colors):
        ax_dir.add_patch(plt.Rectangle((0, i), 1, 1, facecolor=color, edgecolor='white', lw=0.3))
    ax_dir.set_xlim(0, 1)
    ax_dir.set_ylim(0, n_proteins)
    ax_dir.invert_yaxis()
    ax_dir.set_xticks([])
    ax_dir.set_yticks([])
    ax_dir.set_xlabel('DE', fontsize=7)

    # Main heatmap
    ax_main = fig.add_subplot(gs[1, 2])
    vmax = min(2.5, hm_z.abs().max().max())
    im = ax_main.imshow(hm_z.values, aspect='auto', cmap=NORD_CMAP,
                         vmin=-vmax, vmax=vmax, interpolation='none')

    for i in range(hm_mask.shape[0]):
        for j in range(hm_mask.shape[1]):
            if hm_mask.iloc[i, j]:
                ax_main.plot(j, i, 'k.', markersize=2, alpha=0.5)

    ax_main.set_xticks(range(len(hm_z.columns)))
    ax_main.set_xticklabels(hm_z.columns, fontsize=8, rotation=45, ha='right')
    ax_main.set_yticks(range(n_proteins))
    ax_main.set_yticklabels(row_labels, fontsize=6.5)

    for i in range(n_proteins + 1):
        ax_main.axhline(i - 0.5, color='white', linewidth=0.3)
    for j in range(len(sample_cols) + 1):
        ax_main.axvline(j - 0.5, color='white', linewidth=0.3)

    # Colorbar
    ax_cb = fig.add_subplot(gs[1, 4])
    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_label('Z-score (log2 intensity)', fontsize=9)

    fig.suptitle(f'Top {n_proteins} DE Proteins — Single-Strain Groups Only\n'
                 f'(Strain-unique peptide evidence, Perseus imputation)',
                 fontsize=14, fontweight='bold', y=0.98)

    # Strain legend
    unique_strains = list(dict.fromkeys(strain_names_list))
    strain_legend = [mpatches.Patch(facecolor=STRAIN_COLORS.get(s, '#ccc'), label=s)
                     for s in unique_strains]
    other_legend = [
        mpatches.Patch(facecolor='#3F6FA0', label='M9 (control)'),
        mpatches.Patch(facecolor='#B36A6A', label='M9+lignin'),
        plt.Line2D([0], [0], marker='.', color='k', label='Imputed',
                    markerfacecolor='k', markersize=5, linestyle='None'),
    ]
    leg1 = fig.legend(handles=strain_legend, loc='upper right',
                      bbox_to_anchor=(0.99, 0.92), fontsize=6.5, frameon=True,
                      title='Strains', title_fontsize=7, ncol=2)
    fig.legend(handles=other_legend, loc='upper right',
               bbox_to_anchor=(0.99, 0.92 - len(unique_strains) * 0.018),
               fontsize=6.5, frameon=True)
    fig.add_artist(leg1)

    outpath = os.path.join(OUTDIR, "heatmap_strain_resolved_v2.pdf")
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


# =========================================================================
# Part 5: Generate Comparison Summary (imputed vs non-imputed)
# =========================================================================
def generate_imputation_comparison(data_log2, data_imputed, imputed_mask, tier,
                                    sample_cols, m9_cols, lignin_cols):
    """
    Generate QC figure comparing distributions before and after imputation.
    """
    print("\n[6] Generating imputation QC comparison...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Distribution before imputation (per sample)
    ax = axes[0, 0]
    for i, col in enumerate(sample_cols):
        sid = match_sample_column(col)
        cond = SAMPLE_GROUPS[sid]
        color = '#3F6FA0' if cond == 'M9' else '#B36A6A'
        vals = data_log2[col].dropna()
        ax.hist(vals, bins=60, alpha=0.4, color=color, label=get_sample_label(sid) if i < 2 else '')
    ax.set_xlabel('log2(intensity)')
    ax.set_ylabel('Frequency')
    ax.set_title('A) Before Imputation (observed only)')
    ax.legend(fontsize=7)

    # Plot 2: Distribution after imputation
    ax = axes[0, 1]
    for i, col in enumerate(sample_cols):
        sid = match_sample_column(col)
        cond = SAMPLE_GROUPS[sid]
        color = '#3F6FA0' if cond == 'M9' else '#B36A6A'
        # Observed values
        obs_mask = ~imputed_mask[col]
        obs_vals = data_imputed.loc[obs_mask, col].dropna()
        ax.hist(obs_vals, bins=60, alpha=0.4, color=color)
        # Imputed values
        imp_vals = data_imputed.loc[imputed_mask[col], col].dropna()
        if len(imp_vals) > 0:
            ax.hist(imp_vals, bins=30, alpha=0.6, color=color, edgecolor='black',
                    linewidth=0.5, hatch='///')
    ax.set_xlabel('log2(intensity)')
    ax.set_ylabel('Frequency')
    ax.set_title('B) After Perseus Imputation (/// = imputed)')

    # Plot 3: Missing value pattern per tier
    ax = axes[1, 0]
    tier_counts = tier.value_counts()
    colors = {'both': '#6A9F6A', 'M9_specific': '#3F6FA0', 'lignin_specific': '#B36A6A',
              'M9_enriched': '#85C1E9', 'lignin_enriched': '#F1948A', 'sparse': '#bdc3c7'}
    bars = ax.bar(range(len(tier_counts)), tier_counts.values,
                  color=[colors.get(t, '#999') for t in tier_counts.index])
    ax.set_xticks(range(len(tier_counts)))
    ax.set_xticklabels(tier_counts.index, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Number of proteins')
    ax.set_title('C) Protein Tier Classification')
    for bar, count in zip(bars, tier_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                f'{count:,}', ha='center', va='bottom', fontsize=8)

    # Plot 4: Imputation effect on sample correlation
    ax = axes[1, 1]
    # Before imputation
    corr_before = data_log2[sample_cols].corr(method='pearson', min_periods=5)
    # After imputation (tier1+2b only)
    imputable = tier.isin({'both', 'M9_enriched', 'lignin_enriched'})
    corr_after = data_imputed.loc[imputable, sample_cols].corr(method='pearson', min_periods=5)

    labels_short = [get_sample_label(match_sample_column(c)).split('_')[0] for c in sample_cols]

    # Plot correlation matrix (after imputation)
    sns.heatmap(corr_after, annot=True, fmt='.3f', cmap='YlOrRd', vmin=0.85, vmax=1.0,
                ax=ax, xticklabels=labels_short, yticklabels=labels_short,
                linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})
    ax.set_title('D) Sample Correlation (after imputation, Tier 1+2b)')

    fig.suptitle('Missing Value Imputation QC', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    outpath = os.path.join(OUTDIR, "qc_imputation_comparison.pdf")
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


# =========================================================================
# Part 6: Export Updated Tables
# =========================================================================
def export_tables(data_imputed, imputed_mask, tier, overlap_df, func_df,
                  sample_cols, m9_cols, lignin_cols):
    """Export protein-level table with imputation flags and strain overlap info."""
    print("\n[7] Exporting updated analysis tables...")

    # Merge functional annotation with overlap info
    merged = func_df.copy()

    # Add overlap columns
    overlap_lookup = overlap_df.set_index('protein_group')
    for col in ['n_strains', 'n_unique_peptides', 'n_shared_peptides',
                'strain_uniqueness_pct', 'is_single_strain']:
        merged[col] = merged['protein_group'].map(
            lambda x: overlap_lookup.loc[x, col] if x in overlap_lookup.index else np.nan)

    # Add tier classification
    tier_lookup = tier.to_dict()
    merged['imputation_tier'] = merged['protein_group'].map(tier_lookup)

    # Add imputation summary per protein
    def imputation_summary(pg_id):
        if pg_id not in imputed_mask.index:
            return 0, 0
        row = imputed_mask.loc[pg_id]
        return int(row[m9_cols].sum()), int(row[lignin_cols].sum())

    imp_results = merged['protein_group'].apply(
        lambda x: pd.Series(imputation_summary(x), index=['n_imputed_M9', 'n_imputed_lignin']))
    merged = pd.concat([merged, imp_results], axis=1)

    # Save
    outpath = os.path.join(OUTDIR_TSV, "functional_annotation_v2_imputed.tsv")
    merged.to_csv(outpath, sep='\t', index=False)
    print(f"  Saved: {outpath} ({len(merged):,} proteins)")

    # Also save overlap summary
    outpath2 = os.path.join(OUTDIR_TSV, "protein_group_strain_overlap.tsv")
    overlap_df.to_csv(outpath2, sep='\t', index=False)
    print(f"  Saved: {outpath2} ({len(overlap_df):,} protein groups)")

    # Print summary statistics
    print(f"\n  === SUMMARY ===")
    print(f"  Total proteins annotated: {len(merged):,}")
    print(f"  Single-strain groups: {merged['is_single_strain'].sum():,}")
    print(f"  Multi-strain groups: {(~merged['is_single_strain'].astype(bool)).sum():,}")

    tier_sig = merged[merged['significant'] == True].groupby('imputation_tier').size()
    print(f"\n  Significant DE by tier:")
    for t, n in tier_sig.items():
        print(f"    {t}: {n}")

    return merged


# =========================================================================
# Main
# =========================================================================
def main():
    # Load data
    pg, func_df, diff_df, pep_map, sample_cols, m9_cols, lignin_cols = load_all_data()

    # Annotate strain overlap
    overlap_df = annotate_strain_overlap(pg, pep_map, diff_df)

    # Classify and impute
    data_log2, data_imputed, imputed_mask, tier, n_valid_m9, n_valid_lignin = \
        classify_and_impute(pg, sample_cols, m9_cols, lignin_cols)

    # Generate heatmaps
    generate_heatmap_v2(data_imputed, imputed_mask, tier, func_df, overlap_df,
                        sample_cols, m9_cols, lignin_cols, top_n=50)

    generate_strain_resolved_heatmap(data_imputed, imputed_mask, tier,
                                      func_df, overlap_df,
                                      sample_cols, m9_cols, lignin_cols, top_n=50)

    # QC comparison
    generate_imputation_comparison(data_log2, data_imputed, imputed_mask, tier,
                                   sample_cols, m9_cols, lignin_cols)

    # Export tables
    export_tables(data_imputed, imputed_mask, tier, overlap_df, func_df,
                  sample_cols, m9_cols, lignin_cols)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  Figures:")
    print(f"    - heatmap_top_DE_v2_imputed.pdf  (main heatmap with imputation)")
    print(f"    - heatmap_strain_resolved_v2.pdf  (single-strain groups only)")
    print(f"    - qc_imputation_comparison.pdf    (imputation QC)")
    print(f"  Tables:")
    print(f"    - functional_annotation_v2_imputed.tsv  (updated with overlap + imputation)")
    print(f"    - protein_group_strain_overlap.tsv       (strain overlap summary)")


if __name__ == "__main__":
    main()
