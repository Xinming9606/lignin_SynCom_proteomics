#!/usr/bin/env python3
"""
EM-Based Strain Deconvolution for Metaproteomics v1.0
=====================================================
Redistributes shared peptide intensities to individual strains using
an Expectation-Maximization algorithm.

Algorithm:
  For each sample:
    1. Initialize strain weights from unique peptide intensities
    2. E-step: Calculate posterior probability of each shared peptide
       belonging to each strain, based on current strain abundances
    3. M-step: Update strain abundances using unique + weighted shared
    4. Iterate until convergence

Output:
  - Strain × sample abundance matrix (all 11 strains)
  - Per-protein strain-resolved quantification
  - Heatmaps with all 11 strains represented

Method basis:
  This implementation adapts established approaches for our 11-strain consortium:
  - Shared peptide redistribution via EM follows the protein inference framework
    of ProteinProphet (Nesvizhskii et al., 2003 Anal Chem 75:4646).
  - Species biomass estimation via peptide intensity summation follows
    Kleiner et al. (2017) Nat Commun 8:1558.
  - EM applied to metaproteomics taxonomic deconvolution as in MiCId
    (Alves et al., 2018 J Am Soc Mass Spectrom 29:1721).
  - General EM algorithm: Dempster, Laird & Rubin (1977) J R Stat Soc B 39:1.
"""

import os
import sys
import numpy as np
import pandas as pd
from fdr_utils import multipletests_fdr_bh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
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
DIANN_REPORT = os.path.join(DIANN_DIR, "report.parquet")
DIANN_REPORT_TSV = os.path.join(DIANN_DIR, "report.tsv")
PG_MATRIX = os.path.join(DIANN_DIR, "report.pg_matrix.tsv")
PEPTIDE_MAPPING = os.path.join(OUTDIR_TSV, "peptide_strain_mapping.tsv")
FUNC_ANNOT = os.path.join(OUTDIR_TSV, "functional_annotation.tsv")
FASTA_FILE = os.environ.get("BLISG_FASTA", os.path.join(WORKDIR, "combined_11strains.fasta"))
os.makedirs(OUTDIR, exist_ok=True)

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

STRAIN_IDS = [f"S{i:02d}" for i in range(1, 12)]  # S01-S11

STRAIN_FULL = {
    "S01": "B.safensis", "S02": "B.paralicheniformis",
    "S03": "B.altitudinis", "S04": "B.subtilis_KF24",
    "S05": "L.pakistanensis", "S06": "B.velezensis_MB7B11",
    "S07": "B.toyonensis", "S08": "B.velezensis_MB7B13",
    "S09": "B.subtilis_D9B56", "S10": "B.licheniformis",
    "S11": "Paenibacillus",
}

STRAIN_SHORT = {
    "S01": "B.saf", "S02": "B.para", "S03": "B.alt",
    "S04": "B.sub(K)", "S05": "L.pak", "S06": "B.vel(11)",
    "S07": "B.toy", "S08": "B.vel(13)", "S09": "B.sub(D)",
    "S10": "B.lic", "S11": "Paeni",
}

STRAIN_COLORS = {
    "S01": "#1f77b4", "S02": "#ff7f0e", "S03": "#2ca02c",
    "S04": "#d62728", "S05": "#9467bd", "S06": "#8c564b",
    "S07": "#e377c2", "S08": "#7f7f7f", "S09": "#bcbd22",
    "S10": "#17becf", "S11": "#ff1493",
}

# EM parameters
EM_MAX_ITER = 100
EM_TOL = 1e-6  # convergence tolerance (relative change)
PSEUDOCOUNT = 1.0  # small pseudocount to avoid zero weights

# Perseus imputation parameters
PERSEUS_DOWNSHIFT = 1.8
PERSEUS_WIDTH = 0.3


# =========================================================================
# Part 1: Load and Prepare Peptide-Level Data
# =========================================================================
def load_peptide_data():
    """Load DIA-NN report and peptide-strain mapping."""
    print("=" * 70)
    print("EM-BASED STRAIN DECONVOLUTION v1.0")
    print("=" * 70)

    print("\n[1] Loading peptide-level data...")

    # Load DIA-NN report (parquet first, tsv fallback)
    if os.path.exists(DIANN_REPORT):
        try:
            report = pd.read_parquet(DIANN_REPORT)
        except Exception as e:
            print(f"  [WARNING] Failed to read parquet report: {e}")
            if os.path.exists(DIANN_REPORT_TSV):
                print(f"  [FALLBACK] Loading TSV report: {DIANN_REPORT_TSV}")
                report = pd.read_csv(DIANN_REPORT_TSV, sep='\t', low_memory=False)
            else:
                raise
    elif os.path.exists(DIANN_REPORT_TSV):
        print(f"  [FALLBACK] Loading TSV report: {DIANN_REPORT_TSV}")
        report = pd.read_csv(DIANN_REPORT_TSV, sep='\t', low_memory=False)
    else:
        raise FileNotFoundError(f"Neither report file found: {DIANN_REPORT} / {DIANN_REPORT_TSV}")

    if 'Run' not in report.columns and 'File.Name' in report.columns:
        report['Run'] = report['File.Name']

    print(f"  DIA-NN report: {len(report):,} precursor entries")

    # Aggregate precursors to peptide level per run
    pep_quant = report.groupby(['Run', 'Stripped.Sequence']).agg({
        'Precursor.Quantity': 'sum',
        'Protein.Group': 'first',
    }).reset_index()
    pep_quant.columns = ['run', 'peptide', 'intensity', 'protein_group']
    print(f"  Peptide × run entries: {len(pep_quant):,}")

    # Load peptide-strain mapping
    pep_map = pd.read_csv(PEPTIDE_MAPPING, sep='\t')
    print(f"  Peptide-strain mapping: {len(pep_map):,} peptides")

    # Build peptide → strain list lookup
    pep_to_strains = {}
    for _, row in pep_map.iterrows():
        peptide = row['peptide']
        attribution = row['strain_attribution']
        if attribution == 'contaminant':
            continue
        strains = row['strains'].split(';')
        pep_to_strains[peptide] = {
            'strains': strains,
            'is_unique': attribution == 'strain_unique',
        }

    n_unique = sum(1 for v in pep_to_strains.values() if v['is_unique'])
    n_shared = sum(1 for v in pep_to_strains.values() if not v['is_unique'])
    print(f"  Strain-unique peptides: {n_unique:,}")
    print(f"  Shared peptides: {n_shared:,}")

    runs = sorted(report['Run'].unique())
    print(f"  Runs: {len(runs)}")

    return pep_quant, pep_to_strains, runs


# =========================================================================
# Part 2: EM Algorithm for Strain Deconvolution
# =========================================================================
def em_deconvolve_single_sample(pep_intensities, pep_to_strains, strain_ids,
                                 max_iter=EM_MAX_ITER, tol=EM_TOL):
    """
    EM deconvolution for a single sample.

    Args:
        pep_intensities: dict {peptide: intensity}
        pep_to_strains: dict {peptide: {strains: [...], is_unique: bool}}
        strain_ids: list of strain IDs

    Returns:
        strain_abundances: dict {strain_id: total_abundance}
        peptide_assignments: dict {peptide: {strain_id: assigned_intensity}}
        convergence_history: list of total changes per iteration
    """
    n_strains = len(strain_ids)
    strain_idx = {s: i for i, s in enumerate(strain_ids)}

    # --- Initialization: sum unique peptide intensities per strain ---
    strain_abund = np.full(n_strains, PSEUDOCOUNT, dtype=np.float64)

    unique_peptides = {}
    shared_peptides = {}

    for pep, intensity in pep_intensities.items():
        if pep not in pep_to_strains:
            continue
        info = pep_to_strains[pep]
        if info['is_unique']:
            unique_peptides[pep] = (info['strains'], intensity)
            for s in info['strains']:
                if s in strain_idx:
                    strain_abund[strain_idx[s]] += intensity
        else:
            shared_peptides[pep] = (info['strains'], intensity)

    # Normalize to proportions for EM
    init_abund = strain_abund.copy()

    # --- EM iterations ---
    convergence = []
    for iteration in range(max_iter):
        new_abund = np.full(n_strains, PSEUDOCOUNT, dtype=np.float64)

        # Add unique peptide contributions (fixed)
        for pep, (strains, intensity) in unique_peptides.items():
            for s in strains:
                if s in strain_idx:
                    new_abund[strain_idx[s]] += intensity

        # E-step + M-step combined: redistribute shared peptides
        for pep, (strains, intensity) in shared_peptides.items():
            # Get current abundance weights for participating strains
            participating_idx = [strain_idx[s] for s in strains if s in strain_idx]
            if len(participating_idx) == 0:
                continue

            weights = strain_abund[participating_idx]
            total_weight = weights.sum()

            if total_weight > 0:
                proportions = weights / total_weight
            else:
                proportions = np.ones(len(participating_idx)) / len(participating_idx)

            # Assign intensity proportionally
            for idx, prop in zip(participating_idx, proportions):
                new_abund[idx] += intensity * prop

        # Check convergence (relative change)
        if strain_abund.sum() > 0:
            rel_change = np.abs(new_abund - strain_abund).sum() / strain_abund.sum()
        else:
            rel_change = float('inf')

        convergence.append(rel_change)
        strain_abund = new_abund

        if rel_change < tol:
            break

    # Build peptide assignment result
    peptide_assignments = {}

    # Unique peptides: 100% to their strain
    for pep, (strains, intensity) in unique_peptides.items():
        peptide_assignments[pep] = {}
        for s in strains:
            if s in strain_idx:
                peptide_assignments[pep][s] = intensity

    # Shared peptides: proportional assignment
    for pep, (strains, intensity) in shared_peptides.items():
        participating_idx = [strain_idx[s] for s in strains if s in strain_idx]
        if len(participating_idx) == 0:
            continue
        weights = strain_abund[participating_idx]
        total_weight = weights.sum()
        if total_weight > 0:
            proportions = weights / total_weight
        else:
            proportions = np.ones(len(participating_idx)) / len(participating_idx)

        peptide_assignments[pep] = {}
        for s, prop in zip([s for s in strains if s in strain_idx], proportions):
            peptide_assignments[pep][s] = intensity * prop

    strain_result = {strain_ids[i]: strain_abund[i] for i in range(n_strains)}
    return strain_result, peptide_assignments, convergence


def run_em_all_samples(pep_quant, pep_to_strains, runs):
    """Run EM deconvolution for all samples."""
    print("\n[2] Running EM deconvolution for all samples...")

    strain_matrix = pd.DataFrame(0.0, index=STRAIN_IDS, columns=runs)
    all_assignments = {}

    for run in runs:
        run_data = pep_quant[pep_quant['run'] == run]
        pep_intensities = dict(zip(run_data['peptide'], run_data['intensity']))

        abundances, assignments, convergence = em_deconvolve_single_sample(
            pep_intensities, pep_to_strains, STRAIN_IDS
        )

        for strain, abund in abundances.items():
            strain_matrix.loc[strain, run] = abund

        all_assignments[run] = assignments

        # Short run name
        short = run.split('_')[-1]
        cond = SAMPLE_GROUPS.get(run, '?')
        n_iter = len(convergence)
        final_change = convergence[-1] if convergence else 0
        print(f"  {short} ({cond}): converged in {n_iter} iterations "
              f"(Δ={final_change:.2e}), {len(pep_intensities):,} peptides")

    # Calculate relative abundances
    rel_matrix = strain_matrix.div(strain_matrix.sum(axis=0), axis=1) * 100

    print(f"\n  Strain abundance summary (% relative, mean across samples):")
    print(f"  {'Strain':<8} {'Full name':<25} {'M9 mean%':>10} {'Lignin mean%':>12}")
    print(f"  {'-'*58}")

    m9_runs = [r for r in runs if SAMPLE_GROUPS.get(r) == 'M9']
    lig_runs = [r for r in runs if SAMPLE_GROUPS.get(r) == 'M9_lignin']

    for sid in STRAIN_IDS:
        m9_mean = rel_matrix.loc[sid, m9_runs].mean()
        lig_mean = rel_matrix.loc[sid, lig_runs].mean()
        print(f"  {STRAIN_SHORT[sid]:<8} {STRAIN_FULL[sid]:<25} {m9_mean:>9.2f}% {lig_mean:>11.2f}%")

    return strain_matrix, rel_matrix, all_assignments


# =========================================================================
# Part 3: Protein-Level Strain-Resolved Quantification
# =========================================================================
def protein_strain_resolved(pep_quant, pep_to_strains, all_assignments, runs):
    """
    For each protein group, calculate strain-resolved intensity
    by summing EM-assigned peptide intensities per strain per sample.
    """
    print("\n[3] Computing protein-level strain-resolved quantification...")

    # Build peptide → protein group mapping
    pep_to_pg = {}
    for _, row in pep_quant.iterrows():
        pep_to_pg[row['peptide']] = row['protein_group']

    # For each run, for each protein group, sum EM-assigned peptide intensity per strain
    records = []
    for run in runs:
        assignments = all_assignments[run]
        run_pep_data = pep_quant[pep_quant['run'] == run]

        # Group by protein group
        for pg, group in run_pep_data.groupby('protein_group'):
            strain_intensities = {}
            for _, row in group.iterrows():
                pep = row['peptide']
                if pep in assignments:
                    for strain, intensity in assignments[pep].items():
                        strain_intensities[strain] = strain_intensities.get(strain, 0) + intensity

            for strain, intensity in strain_intensities.items():
                records.append({
                    'protein_group': pg,
                    'strain': strain,
                    'run': run,
                    'intensity': intensity,
                })

    prot_strain_df = pd.DataFrame(records)
    print(f"  Protein × strain × run entries: {len(prot_strain_df):,}")

    # Pivot to get protein_group × strain as rows, runs as columns
    # Create combined ID: protein_group__strain
    prot_strain_df['pg_strain'] = prot_strain_df['protein_group'] + '__' + prot_strain_df['strain']

    pivot = prot_strain_df.pivot_table(
        index='pg_strain', columns='run', values='intensity', aggfunc='sum'
    ).fillna(0)

    print(f"  Protein-strain combinations: {len(pivot):,}")

    return prot_strain_df, pivot


# =========================================================================
# Part 4: Generate All-11-Strain Heatmaps
# =========================================================================
def generate_community_heatmap(rel_matrix, runs):
    """Generate community composition heatmap showing all 11 strains."""
    print("\n[4] Generating community composition heatmap...")

    m9_runs = sorted([r for r in runs if SAMPLE_GROUPS.get(r) == 'M9'])
    lig_runs = sorted([r for r in runs if SAMPLE_GROUPS.get(r) == 'M9_lignin'])
    ordered_runs = m9_runs + lig_runs

    # Short labels
    col_labels = [r.split('_')[-1] + '_' + SAMPLE_GROUPS[r] for r in ordered_runs]

    # Reorder and rename
    plot_data = rel_matrix[ordered_runs].copy()
    plot_data.columns = col_labels
    plot_data.index = [STRAIN_SHORT[s] for s in plot_data.index]

    # Sort rows by mean lignin abundance (dominant strains on top)
    lig_labels = [r.split('_')[-1] + '_M9_lignin' for r in lig_runs]
    plot_data['mean_lig'] = plot_data[lig_labels].mean(axis=1)
    plot_data = plot_data.sort_values('mean_lig', ascending=False)
    plot_data = plot_data.drop('mean_lig', axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={'width_ratios': [1.2, 1]})

    # --- Left panel: Heatmap (log scale for visibility) ---
    ax = axes[0]
    # Use log10(% + 0.01) for visualization to show small values
    plot_log = np.log10(plot_data + 0.01)
    im = ax.imshow(plot_log.values, aspect='auto', cmap='YlOrRd',
                    vmin=-2, vmax=2, interpolation='none')

    # Annotate with actual % values
    for i in range(plot_data.shape[0]):
        for j in range(plot_data.shape[1]):
            val = plot_data.iloc[i, j]
            if val >= 1:
                text = f"{val:.1f}"
                color = 'white' if val > 20 else 'black'
            elif val >= 0.1:
                text = f"{val:.2f}"
                color = 'black'
            else:
                text = f"{val:.3f}"
                color = 'gray'
            ax.text(j, i, text, ha='center', va='center', fontsize=7, color=color)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(plot_data.index)))
    ax.set_yticklabels(plot_data.index, fontsize=10)

    # Condition separator line
    ax.axvline(len(m9_runs) - 0.5, color='white', linewidth=2)

    for i in range(len(plot_data.index) + 1):
        ax.axhline(i - 0.5, color='white', linewidth=0.5)
    for j in range(len(col_labels) + 1):
        ax.axvline(j - 0.5, color='white', linewidth=0.5)

    # Strain colors on left
    for i, sid in enumerate(plot_data.index):
        strain_id = [k for k, v in STRAIN_SHORT.items() if v == sid][0]
        ax.add_patch(plt.Rectangle((-1.5, i - 0.5), 0.8, 1,
                                    facecolor=STRAIN_COLORS[strain_id],
                                    edgecolor='none', clip_on=False))

    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label('log10(% abundance)', fontsize=9)

    ax.set_title('Community Composition (EM deconvolution)\n'
                 'All 11 Strains × 8 Samples', fontsize=12, fontweight='bold')

    # --- Right panel: Stacked bar chart ---
    ax2 = axes[1]
    bottom = np.zeros(len(col_labels))
    bars = {}

    for sid in reversed(list(plot_data.index)):
        strain_id = [k for k, v in STRAIN_SHORT.items() if v == sid][0]
        values = plot_data.loc[sid].values
        bar = ax2.bar(range(len(col_labels)), values, bottom=bottom,
                       color=STRAIN_COLORS[strain_id], label=sid, edgecolor='white', linewidth=0.3)
        bars[sid] = bar
        bottom += values

    ax2.set_xticks(range(len(col_labels)))
    ax2.set_xticklabels(col_labels, rotation=45, ha='right', fontsize=9)
    ax2.set_ylabel('Relative Abundance (%)', fontsize=10)
    ax2.set_title('Stacked Community Composition\n(EM-based strain deconvolution)',
                  fontsize=12, fontweight='bold')
    ax2.axvline(len(m9_runs) - 0.5, color='black', linewidth=1, linestyle='--', alpha=0.5)
    ax2.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8, title='Strain')
    ax2.set_ylim(0, 105)

    fig.tight_layout()
    outpath = os.path.join(OUTDIR, "community_composition_EM_all11.pdf")
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


def generate_protein_heatmap_all_strains(prot_strain_df, func_df, strain_matrix,
                                          runs, top_n=60):
    """
    Generate protein-level heatmap where each row is a protein assigned to a
    specific strain via EM, showing all 11 strains.
    """
    print("\n[5] Generating protein-level heatmap with all 11 strains...")

    m9_runs = sorted([r for r in runs if SAMPLE_GROUPS.get(r) == 'M9'])
    lig_runs = sorted([r for r in runs if SAMPLE_GROUPS.get(r) == 'M9_lignin'])
    ordered_runs = m9_runs + lig_runs

    # Get significant DE proteins from functional annotation
    sig_df = func_df[(func_df['significant'] == True) &
                      (func_df['category'] == 'both')].copy()
    sig_df['abs_fc'] = sig_df['log2FC'].abs()

    # For each significant protein, find its primary strain AND get EM-resolved
    # strain-specific intensities
    records = []
    for _, row in sig_df.iterrows():
        pg = row['protein_group']
        # Get all strain-resolved entries for this protein group
        pg_data = prot_strain_df[prot_strain_df['protein_group'] == pg]
        if len(pg_data) == 0:
            continue

        for strain in pg_data['strain'].unique():
            strain_data = pg_data[pg_data['strain'] == strain]
            # Build per-run intensity dict
            run_intensities = dict(zip(strain_data['run'], strain_data['intensity']))

            total_intensity = sum(run_intensities.values())
            if total_intensity < 100:  # Skip very low-signal entries
                continue

            records.append({
                'protein_group': pg,
                'strain': strain,
                'strain_short': STRAIN_SHORT.get(strain, strain),
                'description': row.get('description', 'Unknown'),
                'log2FC': row['log2FC'],
                'direction': row['direction'],
                'abs_fc': row['abs_fc'],
                'total_intensity': total_intensity,
                **{run: run_intensities.get(run, 0) for run in ordered_runs},
            })

    result_df = pd.DataFrame(records)
    print(f"  Protein-strain combinations with signal: {len(result_df):,}")
    print(f"  Strains represented: {result_df['strain'].nunique()}")

    if len(result_df) == 0:
        print("  [ERROR] No protein-strain data!")
        return

    # Select top proteins per strain to ensure all 11 strains appear
    # Allocate slots proportionally to strain abundance, min 2 per strain
    strain_abund = strain_matrix.sum(axis=1)
    strain_abund_pct = strain_abund / strain_abund.sum() * 100

    selected = []
    min_per_strain = 2
    remaining_slots = top_n - min_per_strain * 11

    for sid in STRAIN_IDS:
        strain_data = result_df[result_df['strain'] == sid].copy()
        if len(strain_data) == 0:
            continue

        # Base allocation
        n_base = min_per_strain

        # Proportional bonus
        n_bonus = max(0, int(remaining_slots * strain_abund_pct.loc[sid] / 100))

        n_select = min(n_base + n_bonus, len(strain_data))
        top_for_strain = strain_data.nlargest(n_select, 'abs_fc')
        selected.append(top_for_strain)

    combined = pd.concat(selected).drop_duplicates(subset=['protein_group', 'strain'])
    combined = combined.head(top_n)
    print(f"  Selected {len(combined)} protein-strain entries for heatmap")
    print(f"  Strain distribution:")
    for sid, count in combined['strain'].value_counts().sort_index().items():
        print(f"    {STRAIN_SHORT.get(sid, sid)}: {count}")

    # Build heatmap data — keep zeros as valid low-signal values
    intensity_cols = ordered_runs
    hm_data = combined[intensity_cols].copy()
    # Use small pseudocount so log2 gives valid values for zeros
    hm_data = np.log2(hm_data + 1)

    # Perseus-style imputation for any remaining NaN/zero entries
    for col in intensity_cols:
        valid = hm_data[col][hm_data[col] > 0]
        if len(valid) > 0:
            mu, sigma = valid.mean(), valid.std()
            imp_mu = mu - 1.8 * sigma
            imp_sigma = 0.3 * sigma
            zero_mask = hm_data[col] == 0
            n_zeros = zero_mask.sum()
            if n_zeros > 0:
                hm_data.loc[zero_mask, col] = np.random.normal(
                    imp_mu, max(imp_sigma, 0.1), n_zeros)

    # Z-score per row
    row_means = hm_data.mean(axis=1, skipna=True)
    row_stds = hm_data.std(axis=1, skipna=True).replace(0, 1)
    hm_z = hm_data.subtract(row_means, axis=0).divide(row_stds, axis=0)
    hm_z = hm_z.fillna(0)

    # Labels
    def truncate(s, n=40):
        s = str(s)
        for suf in [' [Bacillus', ' [Bacillaceae', ' [Bacteria', ' [Paenibacillus',
                     ' [Lysinibacillus', ' [Firmicutes']:
            if suf in s:
                s = s.split(suf)[0]
        return s[:n-2] + '..' if len(s) > n else s

    row_labels = [f"[{r['strain_short']}] {truncate(r['description'])}"
                  for _, r in combined.iterrows()]
    hm_z.index = row_labels

    col_labels = [r.split('_')[-1] + '_' + SAMPLE_GROUPS[r] for r in ordered_runs]
    hm_z.columns = col_labels

    # Annotation arrays
    row_strain_colors = [STRAIN_COLORS.get(r['strain'], '#ccc') for _, r in combined.iterrows()]
    row_dir_colors = ['#B36A6A' if r['direction'] == 'up_in_lignin' else '#3F6FA0'
                      for _, r in combined.iterrows()]
    col_colors = ['#3F6FA0' if 'M9_lignin' not in c else '#B36A6A' for c in col_labels]

    # --- Plot ---
    n_proteins = len(combined)
    fig_height = max(14, n_proteins * 0.32)

    fig = plt.figure(figsize=(16, fig_height))
    gs = GridSpec(2, 5, figure=fig,
                  width_ratios=[0.3, 0.3, 10, 0.3, 0.6],
                  height_ratios=[0.3, 10],
                  hspace=0.02, wspace=0.08)

    # Column condition bar
    ax_col = fig.add_subplot(gs[0, 2])
    col_arr = np.array([0 if 'M9_lignin' not in c else 1 for c in col_labels]).reshape(1, -1)
    ax_col.imshow(col_arr, aspect='auto', cmap=ListedColormap(['#3F6FA0', '#B36A6A']),
                  vmin=0, vmax=1)
    ax_col.set_xticks([])
    ax_col.set_yticks([])
    ax_col.set_title('Condition', fontsize=8, pad=2)

    # Strain bar
    ax_s = fig.add_subplot(gs[1, 0])
    for i, c in enumerate(row_strain_colors):
        ax_s.add_patch(plt.Rectangle((0, i), 1, 1, facecolor=c, edgecolor='white', lw=0.3))
    ax_s.set_xlim(0, 1)
    ax_s.set_ylim(0, n_proteins)
    ax_s.invert_yaxis()
    ax_s.set_xticks([])
    ax_s.set_yticks([])
    ax_s.set_xlabel('Strain', fontsize=7)

    # Direction bar
    ax_d = fig.add_subplot(gs[1, 1])
    for i, c in enumerate(row_dir_colors):
        ax_d.add_patch(plt.Rectangle((0, i), 1, 1, facecolor=c, edgecolor='white', lw=0.3))
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(0, n_proteins)
    ax_d.invert_yaxis()
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.set_xlabel('DE', fontsize=7)

    # Main heatmap
    ax_m = fig.add_subplot(gs[1, 2])
    vmax = min(2.5, hm_z.abs().max().max())
    im = ax_m.imshow(hm_z.values, aspect='auto', cmap=NORD_CMAP,
                      vmin=-vmax, vmax=vmax, interpolation='none')

    ax_m.set_xticks(range(len(col_labels)))
    ax_m.set_xticklabels(col_labels, fontsize=9, rotation=45, ha='right')
    ax_m.set_yticks(range(n_proteins))
    ax_m.set_yticklabels(row_labels, fontsize=6)

    for i in range(n_proteins + 1):
        ax_m.axhline(i - 0.5, color='white', linewidth=0.3)
    for j in range(len(col_labels) + 1):
        ax_m.axvline(j - 0.5, color='white', linewidth=0.3)

    # Condition separator
    ax_m.axvline(len(m9_runs) - 0.5, color='black', linewidth=1.5, alpha=0.3)

    # Colorbar
    ax_cb = fig.add_subplot(gs[1, 4])
    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_label('Z-score (log2 intensity)', fontsize=9)

    fig.suptitle(f'Top {n_proteins} DE Proteins — EM Strain-Resolved\n'
                 f'(All 11 strains, shared peptides redistributed by EM)',
                 fontsize=13, fontweight='bold', y=0.98)

    # Legend
    strain_legend = [mpatches.Patch(facecolor=STRAIN_COLORS[s],
                                     label=f"{STRAIN_SHORT[s]} ({STRAIN_FULL[s]})")
                     for s in STRAIN_IDS]
    cond_legend = [
        mpatches.Patch(facecolor='#3F6FA0', label='M9 (control)'),
        mpatches.Patch(facecolor='#B36A6A', label='M9+lignin'),
    ]

    leg1 = fig.legend(handles=strain_legend, loc='upper right',
                      bbox_to_anchor=(0.99, 0.93), fontsize=5.5, frameon=True,
                      title='Strains (EM-resolved)', title_fontsize=7, ncol=2)
    fig.legend(handles=cond_legend, loc='upper right',
               bbox_to_anchor=(0.99, 0.93 - 0.12), fontsize=6.5, frameon=True)
    fig.add_artist(leg1)

    outpath = os.path.join(OUTDIR, "heatmap_DE_EM_all11strains.pdf")
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


# =========================================================================
# Part 5: Strain-Level Differential Analysis
# =========================================================================
def strain_level_DE(strain_matrix, runs):
    """
    Perform differential analysis at the strain level
    (11 strains × 2 conditions).
    """
    print("\n[6] Strain-level differential analysis...")

    m9_runs = [r for r in runs if SAMPLE_GROUPS.get(r) == 'M9']
    lig_runs = [r for r in runs if SAMPLE_GROUPS.get(r) == 'M9_lignin']

    results = []
    for sid in STRAIN_IDS:
        m9_vals = np.log2(strain_matrix.loc[sid, m9_runs].values + 1)
        lig_vals = np.log2(strain_matrix.loc[sid, lig_runs].values + 1)

        log2fc = lig_vals.mean() - m9_vals.mean()
        t_stat, p_val = stats.ttest_ind(lig_vals, m9_vals)

        # Relative abundance change
        rel_m9 = strain_matrix.loc[sid, m9_runs].values
        rel_lig = strain_matrix.loc[sid, lig_runs].values
        total_m9 = strain_matrix[m9_runs].sum(axis=0).values
        total_lig = strain_matrix[lig_runs].sum(axis=0).values

        pct_m9 = (rel_m9 / total_m9 * 100).mean()
        pct_lig = (rel_lig / total_lig * 100).mean()

        results.append({
            'strain_id': sid,
            'strain_name': STRAIN_FULL[sid],
            'strain_short': STRAIN_SHORT[sid],
            'mean_log2_M9': m9_vals.mean(),
            'mean_log2_lignin': lig_vals.mean(),
            'log2FC': log2fc,
            'p_value': p_val,
            'pct_M9': pct_m9,
            'pct_lignin': pct_lig,
            'pct_change': pct_lig - pct_m9,
        })

    de_df = pd.DataFrame(results)
    # BH correction
    try:
        from statsmodels.stats.multitest import multipletests
        _, de_df['adj_p_value'], _, _ = multipletests(de_df['p_value'], method='fdr_bh')
    except ImportError:
        _, de_df['adj_p_value'], _, _ = multipletests_fdr_bh(de_df['p_value'].values, alpha=0.05)
    de_df['significant'] = de_df['adj_p_value'] < 0.05

    print(f"\n  Strain-level DE results:")
    print(f"  {'Strain':<10} {'log2FC':>8} {'p-adj':>10} {'%M9':>8} {'%Lig':>8} {'Sig':>5}")
    print(f"  {'-'*52}")
    for _, row in de_df.sort_values('log2FC', ascending=False).iterrows():
        sig = '*' if row['significant'] else ''
        print(f"  {row['strain_short']:<10} {row['log2FC']:>+8.2f} "
              f"{row['adj_p_value']:>10.4f} {row['pct_M9']:>7.2f}% "
              f"{row['pct_lignin']:>7.2f}% {sig:>5}")

    return de_df


# =========================================================================
# Part 6: EM vs Unique-Only Comparison
# =========================================================================
def compare_em_vs_unique(strain_matrix, pep_quant, pep_to_strains, runs):
    """Compare EM-based vs unique-peptide-only strain quantification."""
    print("\n[7] Comparing EM vs unique-peptide-only quantification...")

    # Unique-only quantification
    unique_matrix = pd.DataFrame(0.0, index=STRAIN_IDS, columns=runs)

    for run in runs:
        run_data = pep_quant[pep_quant['run'] == run]
        for _, row in run_data.iterrows():
            pep = row['peptide']
            if pep in pep_to_strains and pep_to_strains[pep]['is_unique']:
                for s in pep_to_strains[pep]['strains']:
                    if s in STRAIN_IDS:
                        unique_matrix.loc[s, run] += row['intensity']

    # Relative abundances
    em_rel = strain_matrix.div(strain_matrix.sum(axis=0), axis=1) * 100
    uniq_rel = unique_matrix.div(unique_matrix.sum(axis=0), axis=1) * 100

    m9_runs = [r for r in runs if SAMPLE_GROUPS.get(r) == 'M9']
    lig_runs = [r for r in runs if SAMPLE_GROUPS.get(r) == 'M9_lignin']

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # --- Left: M9 condition ---
    ax = axes[0]
    x = np.arange(11)
    width = 0.35
    em_vals = em_rel[m9_runs].mean(axis=1).values
    uniq_vals = uniq_rel[m9_runs].mean(axis=1).values

    ax.bar(x - width/2, em_vals, width, label='EM deconvolution', color='#3F6FA0', alpha=0.8)
    ax.bar(x + width/2, uniq_vals, width, label='Unique peptides only', color='#B36A6A', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([STRAIN_SHORT[s] for s in STRAIN_IDS], rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Relative Abundance (%)')
    ax.set_title('M9 (control)')
    ax.legend(fontsize=8)
    ax.set_yscale('log')
    ax.set_ylim(0.01, 100)

    # --- Right: Lignin condition ---
    ax = axes[1]
    em_vals = em_rel[lig_runs].mean(axis=1).values
    uniq_vals = uniq_rel[lig_runs].mean(axis=1).values

    ax.bar(x - width/2, em_vals, width, label='EM deconvolution', color='#3F6FA0', alpha=0.8)
    ax.bar(x + width/2, uniq_vals, width, label='Unique peptides only', color='#B36A6A', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([STRAIN_SHORT[s] for s in STRAIN_IDS], rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Relative Abundance (%)')
    ax.set_title('M9 + Lignin')
    ax.legend(fontsize=8)
    ax.set_yscale('log')
    ax.set_ylim(0.01, 100)

    fig.suptitle('EM Deconvolution vs Unique-Peptide-Only Quantification\n'
                 '(All 11 strains visible with EM)',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    outpath = os.path.join(OUTDIR, "em_vs_unique_comparison.pdf")
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")

    # Print comparison table
    print(f"\n  {'Strain':<10} {'EM M9%':>8} {'Uniq M9%':>10} {'EM Lig%':>8} {'Uniq Lig%':>10}")
    print(f"  {'-'*48}")
    for sid in STRAIN_IDS:
        em_m9 = em_rel.loc[sid, m9_runs].mean()
        un_m9 = uniq_rel.loc[sid, m9_runs].mean()
        em_lg = em_rel.loc[sid, lig_runs].mean()
        un_lg = uniq_rel.loc[sid, lig_runs].mean()
        print(f"  {STRAIN_SHORT[sid]:<10} {em_m9:>7.2f}% {un_m9:>9.2f}% "
              f"{em_lg:>7.2f}% {un_lg:>9.2f}%")

    return unique_matrix


# =========================================================================
# Part 7: Export Results
# =========================================================================
def export_results(strain_matrix, rel_matrix, strain_de, runs):
    """Export strain-level results."""
    print("\n[8] Exporting results...")

    # Strain abundance matrix
    out = strain_matrix.copy()
    out.index = [f"{STRAIN_SHORT[s]} ({STRAIN_FULL[s]})" for s in out.index]
    col_renames = {r: r.split('_')[-1] + '_' + SAMPLE_GROUPS[r] for r in runs}
    out = out.rename(columns=col_renames)
    outpath1 = os.path.join(OUTDIR_TSV, "strain_abundance_EM.tsv")
    out.to_csv(outpath1, sep='\t')
    print(f"  Saved: {outpath1}")

    # Relative abundance matrix
    out2 = rel_matrix.copy()
    out2.index = [f"{STRAIN_SHORT[s]} ({STRAIN_FULL[s]})" for s in out2.index]
    out2 = out2.rename(columns=col_renames)
    outpath2 = os.path.join(OUTDIR_TSV, "strain_relative_abundance_EM.tsv")
    out2.round(3).to_csv(outpath2, sep='\t')
    print(f"  Saved: {outpath2}")

    # Strain-level DE
    outpath3 = os.path.join(OUTDIR_TSV, "strain_level_DE_EM.tsv")
    strain_de.to_csv(outpath3, sep='\t', index=False)
    print(f"  Saved: {outpath3}")


# =========================================================================
# Main
# =========================================================================
def main():
    # Load peptide-level data
    pep_quant, pep_to_strains, runs = load_peptide_data()

    # Load functional annotation for protein heatmap
    func_df = pd.read_csv(FUNC_ANNOT, sep='\t')

    # Run EM deconvolution
    strain_matrix, rel_matrix, all_assignments = run_em_all_samples(
        pep_quant, pep_to_strains, runs)

    # Protein-level strain-resolved quantification
    prot_strain_df, prot_pivot = protein_strain_resolved(
        pep_quant, pep_to_strains, all_assignments, runs)

    # Generate heatmaps
    generate_community_heatmap(rel_matrix, runs)

    generate_protein_heatmap_all_strains(
        prot_strain_df, func_df, strain_matrix, runs, top_n=60)

    # Strain-level DE
    strain_de = strain_level_DE(strain_matrix, runs)

    # EM vs unique comparison
    compare_em_vs_unique(strain_matrix, pep_quant, pep_to_strains, runs)

    # Export
    export_results(strain_matrix, rel_matrix, strain_de, runs)

    print("\n" + "=" * 70)
    print("EM DECONVOLUTION COMPLETE")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  Figures:")
    print(f"    - community_composition_EM_all11.pdf   (heatmap + stacked bar)")
    print(f"    - heatmap_DE_EM_all11strains.pdf       (protein DE heatmap)")
    print(f"    - em_vs_unique_comparison.pdf           (method comparison)")
    print(f"  Tables:")
    print(f"    - strain_abundance_EM.tsv              (raw abundances)")
    print(f"    - strain_relative_abundance_EM.tsv     (% relative)")
    print(f"    - strain_level_DE_EM.tsv               (strain-level DE)")


if __name__ == "__main__":
    main()
