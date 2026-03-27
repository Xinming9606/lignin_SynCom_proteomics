#!/usr/bin/env python3
"""
Downstream Analysis Script v4.0: DIA-NN Results -> QC -> VSN + limma DE -> Strain Attribution -> Visualization
v4.0: Replaced custom t-test with limma (Ritchie et al., 2015) + vsn normalization (Huber et al., 2002)
===============================================================

Usage:
  python3 downstream_analysis.py

Input: diann_output/report.tsv, diann_output/report.pg_matrix.tsv
Output:
  results/
  ├── qc_summary.tsv                QC metrics summary (per sample)
  ├── peptide_strain_mapping.tsv    Peptide-to-strain mapping table
  ├── strain_contribution.tsv       Strain protein contribution estimate (per sample)
  ├── differential_analysis.tsv     +/- lignin differential analysis results (all proteins)
  ├── differential_significant.tsv  Significantly differentially expressed proteins
  ├── analysis_summary.txt          Text summary report
  └── figures/
      ├── qc_ids_per_run.pdf        QC: Identifications per sample
      ├── qc_missing_values.pdf     QC: Missing value distribution
      ├── qc_intensity_dist.pdf     QC: Intensity distribution
      ├── volcano_plot.pdf          Volcano plot
      ├── strain_contribution.pdf   Strain contribution bar chart
      ├── peptide_sharing.pdf       Peptide sharing distribution
      ├── pca_samples.pdf           PCA principal component analysis
      ├── heatmap_top_DE.pdf        Top DE proteins heatmap
      └── strain_DE_summary.pdf     DE protein statistics by strain
"""

import os
import sys
import json
import re
import numpy as np
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')
from fdr_utils import multipletests_fdr_bh

# Check dependencies
try:
    import scipy
    from scipy import stats
    from scipy.cluster.hierarchy import linkage
    import matplotlib
    matplotlib.use('Agg')  # Headless mode
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import seaborn as sns
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    # Nord-style diverging colormap (matches R publication figures)
    NORD_CMAP = LinearSegmentedColormap.from_list(
        'nord', ['#3F6FA0', '#d9d9d9', '#B36A6A'], N=100)
    HAS_VIZ = True
except ImportError as e:
    print(f"[WARNING] Missing packages: {e}")
    print("[INFO] Install: scipy matplotlib seaborn scikit-learn")
    HAS_VIZ = False

try:
    import statsmodels.stats.multitest as smm
except ImportError:
    smm = None

# R interface for limma + vsn (established packages for proteomics DE analysis)
try:
    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri, numpy2ri
    from rpy2.robjects.conversion import localconverter
    from rpy2.robjects.packages import importr
    # Converter for pandas <-> R data frame and numpy <-> R matrix
    _r_converter = ro.default_converter + pandas2ri.converter + numpy2ri.converter
    _limma = importr('limma')
    _vsn = importr('vsn')
    HAS_LIMMA = True
except ImportError:
    HAS_LIMMA = False
    print("[WARNING] rpy2/limma/vsn not available. Install:")
    print("  pip install rpy2")
    print('  Rscript -e \'BiocManager::install(c("limma", "vsn"))\'')
except Exception as e:
    HAS_LIMMA = False
    print(f"[WARNING] R/limma/vsn initialization failed: {e}")

# ===== Configuration =====
DEFAULT_WORKDIR = os.path.dirname(os.path.abspath(__file__))
WORKDIR = os.environ.get("BLISG_WORKDIR", DEFAULT_WORKDIR)
DIANN_DIR = os.environ.get("BLISG_DIANN_DIR", os.path.join(WORKDIR, "diann_output"))
RESULTS_DIR = os.environ.get("BLISG_RESULTS_DIR", os.path.join(WORKDIR, "results"))
FIG_DIR = os.environ.get("BLISG_FIG_DIR", os.path.join(RESULTS_DIR, "figures"))
DIANN_REPORT_PARQUET = os.path.join(DIANN_DIR, "report.parquet")
DIANN_REPORT_TSV = os.path.join(DIANN_DIR, "report.tsv")
DIANN_PG_MATRIX = os.path.join(DIANN_DIR, "report.pg_matrix.tsv")
DIANN_PR_MATRIX = os.path.join(DIANN_DIR, "report.pr_matrix.tsv")
DIANN_STATS = os.path.join(DIANN_DIR, "report.stats.tsv")

# Sample grouping information (sample basename -> condition)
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

# Strain information
STRAIN_MAP = {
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

# Same-species merging map
SPECIES_LEVEL_MAP = {
    "S04": "B.subtilis",
    "S09": "B.subtilis",
    "S06": "B.velezensis",
    "S08": "B.velezensis",
}

# Short names for plotting
STRAIN_SHORT = {
    "S01": "B.saf", "S02": "B.para", "S03": "B.alt",
    "S04": "B.sub(K)", "S05": "L.pak", "S06": "B.vel(11)",
    "S07": "B.toy", "S08": "B.vel(13)", "S09": "B.sub(D)",
    "S10": "B.lic", "S11": "Paeni",
}


def create_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    print(f"[INFO] Output directory: {RESULTS_DIR}")


def match_sample_column(col_name):
    """Match sample ID from DIA-NN output column names or file paths"""
    col_base = os.path.basename(str(col_name)).replace('.d', '')
    for sample_id in SAMPLE_GROUPS:
        if sample_id in col_base:
            return sample_id
    return None


def get_sample_label(sample_id):
    """Return short sample label for plotting"""
    if sample_id is None:
        return "unknown"
    # Extract Q number from sample id
    m = re.search(r'_Q(\d+)$', sample_id)
    condition = SAMPLE_GROUPS.get(sample_id, 'unknown')
    if m:
        return f"Q{m.group(1)}_{condition}"
    return sample_id


def extract_strain(protein_id):
    """Extract strain prefix from protein ID (S01-S11 or contaminant)"""
    pid = str(protein_id)
    if pid.startswith("CONT_") or pid.startswith("CON|"):
        return "contaminant"
    parts = pid.split("|")
    if len(parts) >= 2 and parts[0] in STRAIN_MAP:
        return parts[0]
    return "unknown"


def extract_strains_from_protein_group(pg_id):
    """Extract all strains involved from a protein group ID"""
    strains = set()
    for single_id in str(pg_id).split(';'):
        s = extract_strain(single_id.strip())
        if s not in ('contaminant', 'unknown'):
            strains.add(s)
    return strains


# ==========================================================================
# Step 0: Data Loading and Validation
# ==========================================================================
def load_diann_report(parquet_path, tsv_path):
    """Load DIA-NN report (parquet preferred, TSV as fallback)"""
    if os.path.exists(parquet_path):
        print(f"\n[LOAD] DIA-NN report (parquet): {parquet_path}")
        try:
            df = pd.read_parquet(parquet_path)
        except Exception as e:
            print(f"  [WARNING] Failed to read parquet: {e}")
            if os.path.exists(tsv_path):
                print(f"  [FALLBACK] Loading TSV report instead: {tsv_path}")
                df = pd.read_csv(tsv_path, sep='\t', low_memory=False)
            else:
                print(f"[ERROR] TSV fallback not found: {tsv_path}")
                sys.exit(1)
    elif os.path.exists(tsv_path):
        print(f"\n[LOAD] DIA-NN report (TSV): {tsv_path}")
        df = pd.read_csv(tsv_path, sep='\t', low_memory=False)
    else:
        print(f"[ERROR] DIA-NN report not found at:")
        print(f"  {parquet_path}")
        print(f"  {tsv_path}")
        print("[INFO] Please run DIA-NN first: bash run_diann.sh")
        sys.exit(1)

    print(f"  Total rows: {len(df):,}, Columns: {len(df.columns)}")

    # DIA-NN 2.2.0 uses 'Run' column, older versions use 'File.Name'
    # Normalize to 'File.Name' for consistency
    if 'Run' in df.columns and 'File.Name' not in df.columns:
        df['File.Name'] = df['Run']
        print("  [INFO] Using 'Run' column as 'File.Name' (DIA-NN 2.2.0 format)")

    # Column validation
    required_cols = ['Stripped.Sequence', 'Protein.Ids']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"[ERROR] Missing required columns: {missing}")
        print(f"[INFO] Available columns: {list(df.columns)}")
        sys.exit(1)

    # Basic statistics
    print(f"  Unique peptides: {df['Stripped.Sequence'].nunique():,}")
    if 'Protein.Group' in df.columns:
        print(f"  Unique protein groups: {df['Protein.Group'].nunique():,}")
    if 'Precursor.Id' in df.columns:
        print(f"  Unique precursors: {df['Precursor.Id'].nunique():,}")

    # FDR filtering
    if 'PG.Q.Value' in df.columns:
        before = len(df)
        df = df[df['PG.Q.Value'] <= 0.01]
        print(f"  After 1% PG FDR filter: {len(df):,} (removed {before - len(df):,})")
    if 'Q.Value' in df.columns:
        before = len(df)
        df = df[df['Q.Value'] <= 0.01]
        print(f"  After 1% precursor FDR filter: {len(df):,} (removed {before - len(df):,})")

    return df


def load_pg_matrix(filepath):
    """Load DIA-NN protein group quantification matrix"""
    if not os.path.exists(filepath):
        print(f"[WARNING] PG matrix not found: {filepath}")
        return None
    print(f"\n[LOAD] PG matrix: {filepath}")
    df = pd.read_csv(filepath, sep='\t', index_col=0)
    print(f"  Protein groups: {len(df):,}, Sample columns: {len(df.columns)}")

    # Validate sample columns
    matched = 0
    for col in df.columns:
        if match_sample_column(col):
            matched += 1
    print(f"  Matched sample columns: {matched}/{len(df.columns)}")
    if matched < 4:
        print("[WARNING] Very few sample columns matched! Check column names.")
        print(f"  Columns: {list(df.columns)[:5]}...")

    return df


# ==========================================================================
# Step 1: QC Checks
# ==========================================================================
def qc_check(report_df, pg_matrix_df):
    """QC checks on DIA-NN results"""
    print("\n" + "=" * 60)
    print("[STEP 1] Quality Control Checks")
    print("=" * 60)

    file_col = 'File.Name' if 'File.Name' in report_df.columns else 'Run'
    qc_records = []

    for sample_file in sorted(report_df[file_col].unique()):
        sample_data = report_df[report_df[file_col] == sample_file]
        sample_base = os.path.basename(str(sample_file)).replace('.d', '')
        matched_id = match_sample_column(sample_base)
        condition = SAMPLE_GROUPS.get(matched_id, 'unknown')

        n_precursors = sample_data['Precursor.Id'].nunique() if 'Precursor.Id' in sample_data.columns else 0
        n_peptides = sample_data['Stripped.Sequence'].nunique()
        n_pg = sample_data['Protein.Group'].nunique() if 'Protein.Group' in sample_data.columns else 0

        intensity_col = None
        for col_name in ['Precursor.Quantity', 'Ms1.Area', 'Fragment.Quant.Raw']:
            if col_name in sample_data.columns:
                intensity_col = col_name
                break
        median_intensity = float(sample_data[intensity_col].median()) if intensity_col else 0

        qc_records.append({
            'sample': sample_base,
            'sample_id': matched_id or sample_base,
            'condition': condition,
            'n_precursors': n_precursors,
            'n_peptides': n_peptides,
            'n_protein_groups': n_pg,
            'median_intensity': median_intensity,
        })

    qc_df = pd.DataFrame(qc_records)

    print("\n  Per-sample identification summary:")
    print(f"  {'Sample':<30} {'Condition':<12} {'Precursors':>10} {'Peptides':>10} {'PG':>8}")
    print("  " + "-" * 75)
    for _, row in qc_df.iterrows():
        print(f"  {row['sample']:<30} {row['condition']:<12} "
              f"{row['n_precursors']:>10,} {row['n_peptides']:>10,} {row['n_protein_groups']:>8,}")

    # Consistency check
    cv_precursors = qc_df['n_precursors'].std() / qc_df['n_precursors'].mean() * 100 if qc_df['n_precursors'].mean() > 0 else 0
    cv_pg = qc_df['n_protein_groups'].std() / qc_df['n_protein_groups'].mean() * 100 if qc_df['n_protein_groups'].mean() > 0 else 0

    print(f"\n  Identification consistency:")
    print(f"    Precursors: mean={qc_df['n_precursors'].mean():,.0f}, CV={cv_precursors:.1f}%")
    print(f"    Protein groups: mean={qc_df['n_protein_groups'].mean():,.0f}, CV={cv_pg:.1f}%")

    if cv_precursors > 30:
        print(f"  [WARNING] High CV in precursor IDs ({cv_precursors:.1f}%) - check sample quality")
    if cv_pg > 30:
        print(f"  [WARNING] High CV in protein group IDs ({cv_pg:.1f}%) - check sample quality")

    # PG matrix missing value analysis
    if pg_matrix_df is not None:
        sample_cols = [c for c in pg_matrix_df.columns if match_sample_column(c)]
        if sample_cols:
            data = pg_matrix_df[sample_cols]
            n_total = len(data) * len(sample_cols)
            n_missing = (data == 0).sum().sum() + data.isna().sum().sum()
            pct_missing = 100 * n_missing / n_total if n_total > 0 else 0
            print(f"\n  PG matrix completeness:")
            print(f"    Total cells: {n_total:,}")
            print(f"    Missing/zero: {n_missing:,} ({pct_missing:.1f}%)")
            print(f"    Complete: {n_total - n_missing:,} ({100 - pct_missing:.1f}%)")

            # Per-protein completeness
            n_valid_per_protein = ((data > 0) & data.notna()).sum(axis=1)
            print(f"    Proteins detected in all {len(sample_cols)} samples: "
                  f"{(n_valid_per_protein == len(sample_cols)).sum():,}")
            print(f"    Proteins detected in >= 6 samples: "
                  f"{(n_valid_per_protein >= 6).sum():,}")

    qc_df.to_csv(os.path.join(RESULTS_DIR, "qc_summary.tsv"), sep='\t', index=False)

    # QC visualization
    if HAS_VIZ:
        _plot_qc(qc_df, pg_matrix_df)

    return qc_df


def _plot_qc(qc_df, pg_matrix_df):
    """QC visualization (3 figures)"""
    colors = {'M9': '#3F6FA0', 'M9_lignin': '#B36A6A', 'unknown': '#95a5a6'}

    # Figure 1: IDs per run
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for metric, ax, title in [
        ('n_precursors', axes[0], 'Precursors'),
        ('n_peptides', axes[1], 'Peptides'),
        ('n_protein_groups', axes[2], 'Protein Groups'),
    ]:
        bar_colors = [colors.get(row['condition'], '#95a5a6') for _, row in qc_df.iterrows()]
        bars = ax.bar(range(len(qc_df)), qc_df[metric], color=bar_colors, edgecolor='grey', linewidth=0.5)
        ax.set_xticks(range(len(qc_df)))
        ax.set_xticklabels([get_sample_label(r['sample_id']) for _, r in qc_df.iterrows()],
                           rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Count')
        ax.set_title(title)
        # Add value labels
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=7)
        sns.despine(ax=ax)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#3F6FA0', label='M9'),
                       Patch(facecolor='#B36A6A', label='M9+Lignin')]
    axes[0].legend(handles=legend_elements, fontsize=9)

    plt.suptitle('DIA-NN Identification Summary per Sample', fontsize=13)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "qc_ids_per_run.pdf"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(FIG_DIR, 'qc_ids_per_run.pdf')}")

    # Figure 2: Missing value heatmap
    if pg_matrix_df is not None:
        sample_cols = [c for c in pg_matrix_df.columns if match_sample_column(c)]
        if sample_cols:
            data = pg_matrix_df[sample_cols]
            valid_mask = (data > 0) & data.notna()

            fig, ax = plt.subplots(figsize=(8, 5))
            per_sample_valid = valid_mask.sum()
            per_sample_missing = len(data) - per_sample_valid
            labels = [get_sample_label(match_sample_column(c)) for c in sample_cols]

            x = range(len(sample_cols))
            ax.bar(x, per_sample_valid, label='Quantified', color='#3F6FA0', edgecolor='grey', linewidth=0.3)
            ax.bar(x, per_sample_missing, bottom=per_sample_valid, label='Missing', color='#B36A6A',
                   edgecolor='grey', linewidth=0.3, alpha=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
            ax.set_ylabel('Number of Protein Groups')
            ax.set_title('Protein Group Quantification Completeness')
            ax.legend()
            sns.despine(ax=ax)
            plt.tight_layout()
            fig.savefig(os.path.join(FIG_DIR, "qc_missing_values.pdf"), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Saved: {os.path.join(FIG_DIR, 'qc_missing_values.pdf')}")

    # Figure 3: Intensity distribution
    if pg_matrix_df is not None:
        sample_cols = [c for c in pg_matrix_df.columns if match_sample_column(c)]
        if sample_cols:
            fig, ax = plt.subplots(figsize=(10, 5))
            data = pg_matrix_df[sample_cols].replace(0, np.nan)
            data_log2 = np.log2(data)
            labels = [get_sample_label(match_sample_column(c)) for c in sample_cols]
            conds = [SAMPLE_GROUPS.get(match_sample_column(c), 'unknown') for c in sample_cols]
            box_colors = [colors.get(c, '#95a5a6') for c in conds]

            bp = ax.boxplot([data_log2[c].dropna().values for c in sample_cols],
                            labels=labels, patch_artist=True, widths=0.6,
                            medianprops=dict(color='black', linewidth=1.5))
            for patch, color in zip(bp['boxes'], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax.set_ylabel('log2(Intensity)')
            ax.set_title('Protein Group Intensity Distribution')
            ax.tick_params(axis='x', rotation=45)
            sns.despine(ax=ax)
            plt.tight_layout()
            fig.savefig(os.path.join(FIG_DIR, "qc_intensity_dist.pdf"), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Saved: {os.path.join(FIG_DIR, 'qc_intensity_dist.pdf')}")


# ==========================================================================
# Step 2: Peptide-Strain Mapping (vectorized)
# ==========================================================================
def build_peptide_strain_mapping(report_df):
    """
    Build peptide-to-strain mapping table (vectorized version, 10-100x faster than iterrows)

    Logic:
    - For each peptide, extract strains from all Protein.Ids
    - Classify as: strain_unique / shared / contaminant
    - Species-level attribution (re-evaluate after merging same-species strain pairs)
    """
    print("\n" + "=" * 60)
    print("[STEP 2] Building peptide-to-strain mapping")
    print("=" * 60)

    # Aggregate all protein IDs per peptide using groupby (much faster than iterrows)
    pep_proteins = (
        report_df.groupby('Stripped.Sequence')['Protein.Ids']
        .apply(lambda x: ';'.join(set(';'.join(x.astype(str)).split(';'))))
        .reset_index()
    )
    pep_proteins.columns = ['peptide', 'all_proteins']

    mapping_records = []
    for _, row in pep_proteins.iterrows():
        proteins = set(p.strip() for p in row['all_proteins'].split(';') if p.strip())
        strains = set()
        has_contaminant = False
        for pid in proteins:
            s = extract_strain(pid)
            if s == 'contaminant':
                has_contaminant = True
            elif s != 'unknown':
                strains.add(s)

        n_strains = len(strains)
        if n_strains == 1:
            attribution = "strain_unique"
        elif n_strains > 1:
            attribution = "shared"
        elif has_contaminant:
            attribution = "contaminant"
        else:
            attribution = "unknown"

        # Species-level attribution
        species = set()
        for s in strains:
            sp = SPECIES_LEVEL_MAP.get(s, STRAIN_MAP.get(s, s))
            species.add(sp)
        n_species = len(species)
        if n_species == 1:
            species_attribution = "species_unique"
        elif n_species > 1:
            species_attribution = "species_shared"
        elif has_contaminant:
            species_attribution = "contaminant"
        else:
            species_attribution = "unknown"

        mapping_records.append({
            'peptide': row['peptide'],
            'n_proteins': len(proteins),
            'proteins': ';'.join(sorted(proteins)),
            'n_strains': n_strains,
            'strains': ';'.join(sorted(strains)),
            'strain_attribution': attribution,
            'n_species': n_species,
            'species': ';'.join(sorted(species)),
            'species_attribution': species_attribution,
        })

    mapping_df = pd.DataFrame(mapping_records)

    total = len(mapping_df)
    unique = (mapping_df['strain_attribution'] == 'strain_unique').sum()
    shared = (mapping_df['strain_attribution'] == 'shared').sum()
    contam = (mapping_df['strain_attribution'] == 'contaminant').sum()
    sp_unique = (mapping_df['species_attribution'] == 'species_unique').sum()
    sp_shared = (mapping_df['species_attribution'] == 'species_shared').sum()

    print(f"  Total identified peptides: {total:,}")
    print(f"  Strain-unique: {unique:,} ({100*unique/total:.1f}%)")
    print(f"  Shared across strains: {shared:,} ({100*shared/total:.1f}%)")
    print(f"  Contaminant: {contam:,} ({100*contam/total:.1f}%)")
    print(f"  Species-unique: {sp_unique:,} ({100*sp_unique/total:.1f}%)")
    print(f"  Shared across species: {sp_shared:,} ({100*sp_shared/total:.1f}%)")

    # Unique peptide count per strain
    print("\n  Strain-unique peptide counts:")
    strain_unique_mask = mapping_df['strain_attribution'] == 'strain_unique'
    if strain_unique_mask.any():
        strain_pep_counts = mapping_df[strain_unique_mask]['strains'].value_counts()
        for strain_id in sorted(STRAIN_MAP.keys()):
            count = strain_pep_counts.get(strain_id, 0)
            name = STRAIN_SHORT.get(strain_id, strain_id)
            bar = '#' * min(int(count / max(strain_pep_counts.max(), 1) * 30), 30)
            print(f"    {name:15s}: {count:>6,} {bar}")

    return mapping_df


# ==========================================================================
# Step 3: Strain Contribution Analysis
# ==========================================================================
def strain_contribution_analysis(report_df, mapping_df):
    """
    Estimate each strain's proteome contribution using strain-unique peptides

    Method:
    - For each sample, count unique peptides and total intensity per strain
    - Calculate relative abundance = strain intensity / total intensity across all strains
    """
    print("\n" + "=" * 60)
    print("[STEP 3] Strain contribution analysis (unique peptides only)")
    print("=" * 60)

    # Build peptide -> strain mapping (unique only)
    unique_mask = mapping_df['strain_attribution'] == 'strain_unique'
    unique_pep_strain = dict(zip(
        mapping_df.loc[unique_mask, 'peptide'],
        mapping_df.loc[unique_mask, 'strains']
    ))

    file_col = 'File.Name' if 'File.Name' in report_df.columns else 'Run'
    intensity_col = None
    for col_name in ['Precursor.Quantity', 'Ms1.Area', 'Fragment.Quant.Raw']:
        if col_name in report_df.columns:
            intensity_col = col_name
            break

    # Add strain label to report_df (vectorized)
    report_df = report_df.copy()
    report_df['_unique_strain'] = report_df['Stripped.Sequence'].map(unique_pep_strain)

    results = []
    for sample_file in sorted(report_df[file_col].unique()):
        sample_data = report_df[report_df[file_col] == sample_file]
        sample_name = os.path.basename(str(sample_file)).replace('.d', '')
        matched_id = match_sample_column(sample_name)
        condition = SAMPLE_GROUPS.get(matched_id, 'unknown')

        # Only use rows with unique strain labels
        unique_data = sample_data[sample_data['_unique_strain'].notna()]

        for strain_id, strain_name in STRAIN_MAP.items():
            strain_mask = unique_data['_unique_strain'] == strain_id
            strain_peps = unique_data[strain_mask]

            n_unique_peps = strain_peps['Stripped.Sequence'].nunique() if len(strain_peps) > 0 else 0
            total_intensity = float(strain_peps[intensity_col].sum()) if intensity_col and len(strain_peps) > 0 else 0.0

            results.append({
                'sample': sample_name,
                'sample_id': matched_id or sample_name,
                'condition': condition,
                'strain_id': strain_id,
                'strain_name': strain_name,
                'strain_short': STRAIN_SHORT.get(strain_id, strain_id),
                'n_unique_peptides': n_unique_peps,
                'total_intensity': total_intensity,
            })

    contrib_df = pd.DataFrame(results)

    # Calculate relative abundance
    for sample in contrib_df['sample'].unique():
        mask = contrib_df['sample'] == sample
        total = contrib_df.loc[mask, 'total_intensity'].sum()
        if total > 0:
            contrib_df.loc[mask, 'relative_abundance'] = contrib_df.loc[mask, 'total_intensity'] / total
        else:
            contrib_df.loc[mask, 'relative_abundance'] = 0.0

    print("\n  Strain contribution summary (mean unique peptides | mean relative abundance):")
    summary = contrib_df.groupby('strain_short').agg(
        mean_peps=('n_unique_peptides', 'mean'),
        mean_rel=('relative_abundance', 'mean')
    ).sort_values('mean_rel', ascending=False)
    for strain, row in summary.iterrows():
        bar = '#' * int(row['mean_rel'] * 50)
        print(f"    {strain:15s}: {row['mean_peps']:5.0f} peps | {row['mean_rel']:5.1%} {bar}")

    # Cross-condition comparison
    print("\n  M9 vs M9+lignin strain contribution comparison:")
    for condition in ['M9', 'M9_lignin']:
        cond_data = contrib_df[contrib_df['condition'] == condition]
        cond_summary = cond_data.groupby('strain_short')['relative_abundance'].mean().sort_values(ascending=False)
        top3 = ', '.join([f"{s}: {v:.1%}" for s, v in cond_summary.head(3).items()])
        print(f"    {condition:12s} top 3: {top3}")

    return contrib_df


# ==========================================================================
# Step 4: VSN Normalization + Differential Analysis (limma)
# ==========================================================================
def vsn_normalize(intensity_df):
    """
    Variance Stabilizing Normalization using R's vsn package.

    Input: raw intensity DataFrame (proteins x samples), zeros treated as NaN.
    Output: vsn-normalized DataFrame (approximately log2 scale, variance-stabilized).

    Reference: Huber et al. (2002) Bioinformatics 18(suppl_1):S96-S104.
    """
    if not HAS_LIMMA:
        print("  [FALLBACK] vsn not available, using log2 transform")
        data = intensity_df.replace(0, np.nan)
        return np.log2(data)

    data = intensity_df.copy().replace(0, np.nan)
    # Write temp file for R (avoids NaN vs NA conversion issues in rpy2)
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix='.tsv', delete=False, mode='w')
    data.to_csv(tmp.name, sep='\t', na_rep='NA')
    tmp.close()
    tmp_out = tmp.name + '.vsn.tsv'
    ro.r(f"""
        library(vsn)
        dat <- as.matrix(read.csv("{tmp.name}", sep="\\t", row.names=1, check.names=FALSE))
        dat[dat == 0] <- NA
        vsn_result <- justvsn(dat)
        write.table(vsn_result, file="{tmp_out}", sep="\\t", col.names=NA)
    """)
    vsn_df = pd.read_csv(tmp_out, sep='\t', index_col=0)
    vsn_df.index = data.index
    vsn_df.columns = data.columns
    os.remove(tmp.name)
    os.remove(tmp_out)
    # Restore NaN positions from original (vsn may impute some values)
    vsn_df[data.isna()] = np.nan
    print(f"  VSN normalization complete: {vsn_df.shape[0]} proteins x {vsn_df.shape[1]} samples")
    return vsn_df


def differential_analysis(pg_matrix_df):
    """
    Differential protein group analysis using limma + vsn + Perseus imputation.

    Pipeline:
    1. Exclude contaminant proteins
    2. VSN normalize raw intensities (Huber et al., 2002)
    3. Perseus-style imputation: N(mu-1.8*sigma, 0.3*sigma) per sample
       (Tyanova et al., 2016 Nat Methods)
    4. Filter: require >=3/4 valid values in at least one condition
    5. limma DE on ALL testable proteins (imputed matrix):
       lmFit + eBayes(trend=TRUE, robust=TRUE) (Ritchie et al., 2015)

    References:
    - Ritchie et al. (2015) Nucleic Acids Res 43(7):e47 (limma)
    - Huber et al. (2002) Bioinformatics 18(suppl_1):S96 (vsn)
    - Tyanova et al. (2016) Nat Methods 13:731 (Perseus imputation)
    - Phipson et al. (2016) Ann Appl Stat 10(2):946 (robust eBayes)
    """
    print("\n" + "=" * 60)
    print("[STEP 4] Differential analysis: M9 vs M9+lignin (limma + vsn)")
    print("=" * 60)

    if pg_matrix_df is None:
        print("[WARNING] PG matrix not available.")
        return None, None

    # Exclude contaminant proteins
    is_contam = pg_matrix_df.index.to_series().str.contains('CONT_', na=False)
    n_contam = is_contam.sum()
    if n_contam > 0:
        print(f"  Excluding {n_contam} contaminant protein groups")
        pg_matrix_df = pg_matrix_df[~is_contam]

    # Identify M9 and M9+lignin sample columns
    m9_cols, lignin_cols = [], []
    for col in pg_matrix_df.columns:
        matched = match_sample_column(col)
        if matched:
            if SAMPLE_GROUPS[matched] == "M9":
                m9_cols.append(col)
            else:
                lignin_cols.append(col)

    sample_cols = m9_cols + lignin_cols
    print(f"  M9 samples ({len(m9_cols)}): {[get_sample_label(match_sample_column(c)) for c in m9_cols]}")
    print(f"  Lignin samples ({len(lignin_cols)}): {[get_sample_label(match_sample_column(c)) for c in lignin_cols]}")

    if len(m9_cols) < 2 or len(lignin_cols) < 2:
        print("[ERROR] Need at least 2 samples per group")
        return None, None

    # VSN normalization on raw intensities
    raw_data = pg_matrix_df[sample_cols].copy()
    print("  Applying VSN normalization...")
    vsn_data = vsn_normalize(raw_data)

    # Save VSN-normalized matrix
    vsn_path = os.path.join(RESULTS_DIR, "vsn_normalized.tsv")
    vsn_data.to_csv(vsn_path, sep='\t')
    print(f"  Saved: {vsn_path}")

    # ---- Perseus-style imputation on VSN-normalized data ----
    # Missing values assumed MNAR (below detection limit)
    # Imputed from N(mu - 1.8*sigma, 0.3*sigma) per sample
    DOWNSHIFT = 1.8
    WIDTH = 0.3

    print(f"\n  Perseus-style imputation (downshift={DOWNSHIFT}, width={WIDTH}):")
    imputed_data = vsn_data.copy()
    imp_mask = pd.DataFrame(False, index=vsn_data.index, columns=sample_cols)

    np.random.seed(42)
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
            label = get_sample_label(match_sample_column(col))
            print(f"    {label:20s}: mu_obs={mu:.1f}, sigma={sigma:.1f}, "
                  f"imp_mu={imp_mu:.1f}, imp_sigma={imp_sigma:.2f}, "
                  f"n_imputed={n_miss}")

    n_imputed = imp_mask.sum().sum()
    n_total = vsn_data.isna().sum().sum()
    print(f"  Total imputed: {n_imputed:,} / {n_total:,} missing values")

    # ---- Filter: require >=3/4 valid (observed) values in at least one condition ----
    min_valid = int(np.ceil(min(len(m9_cols), len(lignin_cols)) * 0.75))
    n_valid_m9 = vsn_data[m9_cols].notna().sum(axis=1)
    n_valid_lig = vsn_data[lignin_cols].notna().sum(axis=1)

    has_m9 = n_valid_m9 >= min_valid
    has_lig = n_valid_lig >= min_valid
    both_mask = has_m9 & has_lig
    m9_only_mask = has_m9 & ~has_lig
    lig_only_mask = ~has_m9 & has_lig
    testable_mask = has_m9 | has_lig

    print(f"\n  Protein classification (>={min_valid}/{min(len(m9_cols), len(lignin_cols))} "
          f"observed values in at least one group):")
    print(f"    Testable total: {testable_mask.sum():,} / {len(vsn_data):,}")
    print(f"      Observed in both: {both_mask.sum():,}")
    print(f"      M9-specific (imputed in lignin): {m9_only_mask.sum():,}")
    print(f"      Lignin-specific (imputed in M9): {lig_only_mask.sum():,}")

    # ---- limma DE analysis on ALL testable proteins (with imputed values) ----
    testable_proteins = imputed_data[testable_mask].copy()

    if HAS_LIMMA and testable_mask.sum() > 0:
        print(f"\n  Running limma on {testable_mask.sum():,} proteins (including imputed)...")
        limma_results = _run_limma(testable_proteins, m9_cols, lignin_cols)
    else:
        print("  [FALLBACK] limma not available, using Welch's t-test")
        limma_results = _run_ttest_fallback(testable_proteins, m9_cols, lignin_cols)

    # ---- Build results DataFrame ----
    results = []
    for idx in vsn_data[testable_mask].index:
        strains = extract_strains_from_protein_group(str(idx))
        primary_strain = sorted(strains)[0] if strains else "unknown"

        # Observed (non-imputed) means
        m9_vals = vsn_data.loc[idx, m9_cols].dropna().values.astype(float)
        lig_vals = vsn_data.loc[idx, lignin_cols].dropna().values.astype(float)
        mean_m9 = np.mean(m9_vals) if len(m9_vals) > 0 else np.nan
        mean_lig = np.mean(lig_vals) if len(lig_vals) > 0 else np.nan

        # Category based on observed data pattern
        if both_mask.loc[idx]:
            category = 'both'
        elif m9_only_mask.loc[idx]:
            category = 'M9_specific'
        elif lig_only_mask.loc[idx]:
            category = 'lignin_specific'
        else:
            continue

        # limma results (all proteins have real statistics now)
        row_limma = limma_results.get(idx, {})
        log2fc = row_limma.get('logFC', np.nan)
        adj_p = row_limma.get('adj.P.Val', np.nan)
        t_stat = row_limma.get('t', np.nan)
        b_stat = row_limma.get('B', np.nan)
        p_val = row_limma.get('P.Value', np.nan)

        # Count imputed values
        n_imp_m9 = imp_mask.loc[idx, m9_cols].sum()
        n_imp_lig = imp_mask.loc[idx, lignin_cols].sum()

        results.append({
            'protein_group': idx,
            'strain_id': primary_strain,
            'strain_name': STRAIN_MAP.get(primary_strain, primary_strain),
            'n_strains_in_group': len(strains),
            'all_strains': ';'.join(sorted(strains)) if strains else 'unknown',
            'category': category,
            'mean_log2_M9': mean_m9,
            'mean_log2_lignin': mean_lig,
            'log2FC': log2fc,
            'p_value': p_val,
            'adj_p_value': adj_p,
            'limma_t': t_stat,
            'limma_B': b_stat,
            'n_valid_M9': len(m9_vals),
            'n_valid_lignin': len(lig_vals),
            'n_imputed_M9': int(n_imp_m9),
            'n_imputed_lignin': int(n_imp_lig),
        })

    diff_df = pd.DataFrame(results)

    # Significance labeling (all proteins now have real p-values)
    diff_df['significant'] = (
        diff_df['adj_p_value'].notna() &
        (diff_df['adj_p_value'] < 0.05) &
        (diff_df['log2FC'].abs() > 1)
    )

    diff_df['direction'] = 'ns'
    diff_df.loc[diff_df['significant'] & (diff_df['log2FC'] > 0), 'direction'] = 'up_in_lignin'
    diff_df.loc[diff_df['significant'] & (diff_df['log2FC'] < 0), 'direction'] = 'down_in_lignin'

    n_tested = len(diff_df)
    n_sig = diff_df['significant'].sum()
    n_up = (diff_df['direction'] == 'up_in_lignin').sum()
    n_down = (diff_df['direction'] == 'down_in_lignin').sum()
    n_both = (diff_df['category'] == 'both').sum()
    n_m9_spec = (diff_df['category'] == 'M9_specific').sum()
    n_lig_spec = (diff_df['category'] == 'lignin_specific').sum()

    print(f"\n  Results:")
    print(f"    Total proteins tested: {n_tested:,}")
    print(f"      Observed in both: {n_both:,}")
    print(f"      M9-specific (imputed in lignin): {n_m9_spec:,}")
    print(f"      Lignin-specific (imputed in M9): {n_lig_spec:,}")
    print(f"    Significant (|log2FC|>1, adj.p<0.05): {n_sig:,}")
    print(f"      Up in lignin: {n_up}")
    print(f"      Down in lignin: {n_down}")
    print(f"      Not significant: {n_tested - n_sig:,}")

    # Top significant proteins
    if n_sig > 0:
        sig_sorted = diff_df[diff_df['significant']].sort_values('log2FC', key=abs, ascending=False)
        print(f"\n  Top 10 significant proteins by |log2FC|:")
        for _, row in sig_sorted.head(10).iterrows():
            direction = "UP" if row['log2FC'] > 0 else "DN"
            cat = row['category']
            pg = str(row['protein_group'])[:55]
            print(f"    [{direction}] FC={row['log2FC']:+.2f} p={row['adj_p_value']:.2e} ({cat}) | {pg}")

    return diff_df, vsn_data


def _run_limma(both_proteins, m9_cols, lignin_cols):
    """
    Run limma DE analysis via rpy2.
    Returns dict of {protein_group: {logFC, t, P.Value, adj.P.Val, B}}.
    """
    sample_cols = m9_cols + lignin_cols
    conditions = ['M9'] * len(m9_cols) + ['M9_lignin'] * len(lignin_cols)

    # Prepare expression matrix for R (proteins x samples)
    expr_df = both_proteins[sample_cols].copy()
    # Clean column names for R compatibility
    clean_cols = [f"S{i}" for i in range(len(sample_cols))]
    expr_df.columns = clean_cols

    # Transfer data to R
    with localconverter(_r_converter):
        ro.globalenv['expr_mat'] = ro.r['as.matrix'](expr_df)
    ro.globalenv['conditions'] = ro.StrVector(conditions)

    # Run limma in R
    ro.r("""
        library(limma)
        # Design matrix
        condition_factor <- factor(conditions, levels=c("M9", "M9_lignin"))
        design <- model.matrix(~0 + condition_factor)
        colnames(design) <- c("M9", "M9_lignin")

        # Fit linear model
        fit <- lmFit(expr_mat, design)

        # Contrast: M9_lignin - M9
        contrast.matrix <- makeContrasts(M9_lignin - M9, levels=design)
        fit2 <- contrasts.fit(fit, contrast.matrix)

        # Empirical Bayes moderation with intensity-dependent prior variance
        fit2 <- eBayes(fit2, trend=TRUE, robust=TRUE)

        # Extract all results
        limma_results <- topTable(fit2, number=Inf, sort.by="none")
    """)

    # Get results back to Python
    r_results = ro.r['limma_results']
    result_df = pd.DataFrame({
        'logFC': np.array(r_results.rx2('logFC')),
        't': np.array(r_results.rx2('t')),
        'P.Value': np.array(r_results.rx2('P.Value')),
        'adj.P.Val': np.array(r_results.rx2('adj.P.Val')),
        'B': np.array(r_results.rx2('B')),
    }, index=expr_df.index)

    # Get eBayes trend info for diagnostics
    s2_post = np.array(ro.r('fit2$s2.post'))
    amean = np.array(ro.r('fit2$Amean'))
    ro.globalenv['_limma_s2_post'] = ro.FloatVector(s2_post)
    ro.globalenv['_limma_Amean'] = ro.FloatVector(amean)

    print(f"  limma: eBayes(trend=TRUE, robust=TRUE)")
    print(f"    Prior df: {float(ro.r('fit2$df.prior')[0]):.1f}")
    print(f"    Residual df: {float(ro.r('fit2$df.residual')[0]):.0f}")

    # Convert to dict for lookup
    return result_df.to_dict('index')


def _run_ttest_fallback(both_proteins, m9_cols, lignin_cols):
    """Fallback: Welch's t-test + BH FDR when limma is not available."""
    results = {}
    p_values = []
    indices = []

    for idx in both_proteins.index:
        m9_vals = both_proteins.loc[idx, m9_cols].dropna().values.astype(float)
        lig_vals = both_proteins.loc[idx, lignin_cols].dropna().values.astype(float)
        if len(m9_vals) >= 2 and len(lig_vals) >= 2:
            t_stat, p_val = stats.ttest_ind(lig_vals, m9_vals, equal_var=False)
            log2fc = np.mean(lig_vals) - np.mean(m9_vals)
            results[idx] = {'logFC': log2fc, 't': t_stat, 'P.Value': p_val, 'B': np.nan}
            p_values.append(p_val)
            indices.append(idx)
        else:
            results[idx] = {'logFC': np.nan, 't': np.nan, 'P.Value': np.nan, 'adj.P.Val': np.nan, 'B': np.nan}

    # BH FDR correction
    if p_values:
        if smm is not None:
            _, adj_p, _, _ = smm.multipletests(p_values, alpha=0.05, method='fdr_bh')
        else:
            _, adj_p, _, _ = multipletests_fdr_bh(p_values, alpha=0.05)
        for i, idx in enumerate(indices):
            results[idx]['adj.P.Val'] = adj_p[i]

    return results


# ==========================================================================
# Step 5: Visualization
# ==========================================================================
def plot_normalization_diagnostics(raw_data, vsn_data, diff_df, output_path):
    """
    6-panel diagnostic figure showing data distribution at each processing step:
    1. Raw log2 density curves per sample
    2. VSN density curves per sample
    3. QQ plot (VSN vs normal distribution)
    4. Mean-variance trend (limma's SA plot equivalent)
    5. MA plot (mean vs log2FC with significance)
    6. Raw vs VSN boxplot comparison
    """
    if not HAS_VIZ:
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    colors_map = {'M9': '#3F6FA0', 'M9_lignin': '#B36A6A'}

    sample_cols = [c for c in raw_data.columns if match_sample_column(c)]
    sample_labels = [get_sample_label(match_sample_column(c)) for c in sample_cols]
    sample_colors = [colors_map.get(SAMPLE_GROUPS.get(match_sample_column(c), ''), '#999')
                     for c in sample_cols]

    # Panel 1: Raw log2 intensity density curves
    ax1 = axes[0, 0]
    raw_log2 = np.log2(raw_data[sample_cols].replace(0, np.nan))
    for i, col in enumerate(sample_cols):
        vals = raw_log2[col].dropna()
        if len(vals) > 10:
            vals.plot.kde(ax=ax1, color=sample_colors[i], alpha=0.7,
                         label=sample_labels[i], linewidth=1.2)
    ax1.set_title('A. Raw log2 Intensity (density)', fontweight='bold')
    ax1.set_xlabel('log2(intensity)')
    ax1.set_ylabel('Density')
    ax1.legend(fontsize=6, loc='upper left')
    ax1.set_xlim(10, 35)

    # Panel 2: VSN-normalized density curves
    ax2 = axes[0, 1]
    for i, col in enumerate(sample_cols):
        vals = vsn_data[col].dropna()
        if len(vals) > 10:
            vals.plot.kde(ax=ax2, color=sample_colors[i], alpha=0.7,
                         label=sample_labels[i], linewidth=1.2)
    ax2.set_title('B. VSN-Normalized (density)', fontweight='bold')
    ax2.set_xlabel('VSN-transformed intensity')
    ax2.set_ylabel('Density')
    ax2.legend(fontsize=6, loc='upper left')

    # Panel 3: QQ plot — VSN vs normal distribution
    ax3 = axes[0, 2]
    all_vsn = vsn_data[sample_cols].values.flatten()
    all_vsn = all_vsn[~np.isnan(all_vsn)]
    theoretical_q = np.random.RandomState(42).normal(np.mean(all_vsn), np.std(all_vsn), len(all_vsn))
    theoretical_q.sort()
    all_vsn_sorted = np.sort(all_vsn)
    n = len(all_vsn_sorted)
    idx = np.linspace(0, n-1, min(2000, n), dtype=int)
    ax3.scatter(theoretical_q[idx], all_vsn_sorted[idx], s=3, alpha=0.4,
                c='#3F6FA0', edgecolors='none')
    lims = [min(theoretical_q[idx].min(), all_vsn_sorted[idx].min()),
            max(theoretical_q[idx].max(), all_vsn_sorted[idx].max())]
    ax3.plot(lims, lims, 'r--', linewidth=1, alpha=0.8, label='y=x')
    ax3.set_xlabel('Theoretical Normal Quantiles')
    ax3.set_ylabel('VSN-Normalized Quantiles')
    ax3.set_title('C. QQ Plot — VSN vs Normal', fontweight='bold')
    ax3.legend(fontsize=8)

    # Panel 4: Mean-variance trend (limma SA plot)
    ax4 = axes[1, 0]
    if diff_df is not None and 'mean_log2_M9' in diff_df.columns:
        try:
            s2_post = np.array(ro.r('_limma_s2_post'))
            amean = np.array(ro.r('_limma_Amean'))
            ax4.scatter(amean, np.sqrt(s2_post), s=3, alpha=0.3, c='grey', edgecolors='none')
            from scipy.signal import savgol_filter
            sort_idx = np.argsort(amean)
            if len(amean) > 50:
                window = min(51, len(amean) // 2 * 2 + 1)
                smoothed = savgol_filter(np.sqrt(s2_post[sort_idx]), window, 3)
                ax4.plot(amean[sort_idx], smoothed, 'r-', linewidth=2, label='Trend')
                ax4.legend()
        except Exception:
            both_df = diff_df[diff_df['category'] == 'both'].copy()
            mean_intensity = (both_df['mean_log2_M9'] + both_df['mean_log2_lignin']) / 2
            if len(both_df) > 0:
                var_vals = both_df.apply(
                    lambda row: np.nanvar(vsn_data.loc[row['protein_group'], sample_cols].values)
                    if row['protein_group'] in vsn_data.index else np.nan, axis=1)
                valid = var_vals.notna() & mean_intensity.notna()
                ax4.scatter(mean_intensity[valid], np.sqrt(var_vals[valid]),
                            s=3, alpha=0.3, c='grey', edgecolors='none')
        ax4.set_xlabel('Average log2 intensity')
        ax4.set_ylabel('sqrt(residual variance)')
    ax4.set_title('D. Mean-Variance Trend', fontweight='bold')

    # Panel 5: MA plot
    ax5 = axes[1, 1]
    if diff_df is not None:
        plot_df = diff_df.dropna(subset=['log2FC', 'adj_p_value'])
        A = (plot_df['mean_log2_M9'].fillna(0) + plot_df['mean_log2_lignin'].fillna(0)) / 2
        M = plot_df['log2FC']
        sig = plot_df['significant']
        ax5.scatter(A[~sig], M[~sig], s=3, alpha=0.3, c='grey', edgecolors='none', label='NS')
        ax5.scatter(A[sig & (M > 0)], M[sig & (M > 0)], s=8, alpha=0.6,
                    c='#B36A6A', edgecolors='none', label='Up in lignin')
        ax5.scatter(A[sig & (M < 0)], M[sig & (M < 0)], s=8, alpha=0.6,
                    c='#3F6FA0', edgecolors='none', label='Down in lignin')
        ax5.axhline(0, color='black', linewidth=0.5)
        ax5.axhline(1, color='grey', linestyle='--', linewidth=0.5, alpha=0.5)
        ax5.axhline(-1, color='grey', linestyle='--', linewidth=0.5, alpha=0.5)
        ax5.set_xlabel('Average log2 intensity (A)')
        ax5.set_ylabel('log2 fold change (M)')
        ax5.legend(fontsize=8, markerscale=2)
    ax5.set_title('E. MA Plot', fontweight='bold')

    # Panel 6: Boxplot comparison — raw vs VSN
    ax6 = axes[1, 2]
    bp_raw = ax6.boxplot([raw_log2[c].dropna().values for c in sample_cols],
                         positions=np.arange(len(sample_cols)) * 2.5,
                         widths=0.8, patch_artist=True, showfliers=False)
    bp_vsn = ax6.boxplot([vsn_data[c].dropna().values for c in sample_cols],
                         positions=np.arange(len(sample_cols)) * 2.5 + 1,
                         widths=0.8, patch_artist=True, showfliers=False)
    for patch, color in zip(bp_raw['boxes'], sample_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.4)
    for patch, color in zip(bp_vsn['boxes'], sample_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax6.set_xticks(np.arange(len(sample_cols)) * 2.5 + 0.5)
    ax6.set_xticklabels(sample_labels, rotation=45, ha='right', fontsize=7)
    ax6.set_ylabel('Intensity (log2 scale)')
    ax6.set_title('F. Raw (light) vs VSN (dark)', fontweight='bold')

    plt.suptitle('Normalization & Differential Expression Diagnostics', fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_volcano(diff_df, output_path):
    """Standard volcano plot — all proteins tested with imputation."""
    if not HAS_VIZ or diff_df is None:
        return
    fig, ax = plt.subplots(figsize=(10, 8))

    # All proteins with valid adjusted p-values
    df_plot = diff_df[diff_df['adj_p_value'].notna()].copy()
    df_plot['neg_log10_p'] = -np.log10(df_plot['adj_p_value'].clip(lower=1e-300))

    sig_up = df_plot['direction'] == 'up_in_lignin'
    sig_down = df_plot['direction'] == 'down_in_lignin'
    ns = df_plot['direction'] == 'ns'

    # Not significant (background), then significant on top
    ax.scatter(df_plot.loc[ns, 'log2FC'], df_plot.loc[ns, 'neg_log10_p'],
               c='#bdc3c7', s=8, alpha=0.4, label=f'Not significant ({ns.sum()})',
               edgecolors='none', zorder=1)
    ax.scatter(df_plot.loc[sig_down, 'log2FC'], df_plot.loc[sig_down, 'neg_log10_p'],
               c='#3F6FA0', s=12, alpha=0.6, label=f'Down in lignin ({sig_down.sum()})',
               edgecolors='none', zorder=2)
    ax.scatter(df_plot.loc[sig_up, 'log2FC'], df_plot.loc[sig_up, 'neg_log10_p'],
               c='#B36A6A', s=12, alpha=0.6, label=f'Up in lignin ({sig_up.sum()})',
               edgecolors='none', zorder=2)

    # Significance threshold lines
    ax.axhline(-np.log10(0.05), color='grey', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.axvline(-1, color='grey', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.axvline(1, color='grey', linestyle='--', linewidth=0.8, alpha=0.5)

    # Label top significant hits
    try:
        from adjustText import adjust_text
        sig_top = df_plot[df_plot['direction'] != 'ns'].nlargest(10, 'neg_log10_p')
        texts = []
        for _, row in sig_top.iterrows():
            pg = str(row['protein_group'])
            label_parts = pg.split(' ')
            short_label = label_parts[1] if len(label_parts) > 1 else pg[:30]
            texts.append(ax.annotate(short_label, (row['log2FC'], row['neg_log10_p']),
                                     fontsize=6, alpha=0.8))
        adjust_text(texts, ax=ax, arrowprops={'arrowstyle': '-', 'color': 'grey',
                                               'lw': 0.5, 'alpha': 0.5})
    except ImportError:
        pass

    ax.set_xlabel('log$_2$ Fold Change (Lignin / M9)', fontsize=12)
    ax.set_ylabel('$-$log$_{10}$(adjusted p-value)', fontsize=12)
    ax.set_title(f'Differential Protein Expression (n = {len(df_plot):,} proteins)',
                 fontsize=12)
    ax.legend(fontsize=9, loc='upper left')
    sns.despine()

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_strain_contribution(contrib_df, output_path):
    """Strain contribution bar chart (grouped by condition)"""
    if not HAS_VIZ or contrib_df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for i, condition in enumerate(['M9', 'M9_lignin']):
        ax = axes[i]
        cond_data = contrib_df[contrib_df['condition'] == condition]
        summary = cond_data.groupby('strain_short')['relative_abundance'].agg(['mean', 'std']).sort_values('mean', ascending=True)
        colors = sns.color_palette("Set3", n_colors=len(summary))
        ax.barh(summary.index, summary['mean'], xerr=summary['std'],
                color=colors, edgecolor='grey', linewidth=0.5, capsize=3)
        ax.set_xlabel('Relative Abundance (unique peptide intensity)', fontsize=11)
        ax.set_title(f'{condition.replace("_", " + ")}', fontsize=13)
        ax.set_xlim(0, max(summary['mean'].max() * 1.3, 0.01))
        sns.despine(ax=ax)

    plt.suptitle('Strain Contributions (based on unique peptides)', fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_peptide_sharing(mapping_df, output_path):
    """Peptide sharing distribution"""
    if not HAS_VIZ or mapping_df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Strain level
    strain_counts = mapping_df['strain_attribution'].value_counts()
    colors_strain = {'strain_unique': '#3F6FA0', 'shared': '#B36A6A',
                     'contaminant': '#f39c12', 'unknown': '#95a5a6'}
    ax = axes[0]
    labels = [f"{k}\n({v:,}, {100*v/len(mapping_df):.1f}%)" for k, v in strain_counts.items()]
    ax.pie(strain_counts.values, labels=labels,
           colors=[colors_strain.get(k, '#ccc') for k in strain_counts.index],
           autopct='', startangle=90)
    ax.set_title('Strain-level peptide attribution', fontsize=12)

    # Species level
    sp_counts = mapping_df['species_attribution'].value_counts()
    colors_sp = {'species_unique': '#3F6FA0', 'species_shared': '#B36A6A',
                 'contaminant': '#f39c12', 'unknown': '#95a5a6'}
    ax = axes[1]
    labels = [f"{k}\n({v:,}, {100*v/len(mapping_df):.1f}%)" for k, v in sp_counts.items()]
    ax.pie(sp_counts.values, labels=labels,
           colors=[colors_sp.get(k, '#ccc') for k in sp_counts.index],
           autopct='', startangle=90)
    ax.set_title('Species-level peptide attribution', fontsize=12)

    plt.suptitle('Peptide Sharing Distribution', fontsize=14)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_pca(pg_matrix_df, output_path, is_vsn=False):
    """PCA principal component analysis (uses VSN-normalized data when available)."""
    if not HAS_VIZ or pg_matrix_df is None:
        return

    sample_cols = [c for c in pg_matrix_df.columns if match_sample_column(c)]
    if len(sample_cols) < 3:
        return

    if is_vsn:
        # Data is already VSN-normalized (approximately log2 scale)
        data_ready = pg_matrix_df[sample_cols].copy()
    else:
        data_ready = pg_matrix_df[sample_cols].copy().replace(0, np.nan)
        data_ready = np.log2(data_ready)

    data_ready = data_ready.dropna(thresh=int(len(sample_cols) * 0.5))
    data_ready = data_ready.fillna(data_ready.median())

    if len(data_ready) < 3:
        print("  [INFO] Too few proteins after filtering for PCA, skipping")
        return

    X = data_ready.T.values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=min(2, len(sample_cols)))
    pcs = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(8, 7))
    colors_map = {'M9': '#3F6FA0', 'M9_lignin': '#B36A6A'}
    for i, col in enumerate(sample_cols):
        sample_id = match_sample_column(col)
        condition = SAMPLE_GROUPS.get(sample_id, 'unknown')
        color = colors_map.get(condition, '#95a5a6')
        label = get_sample_label(sample_id)
        ax.scatter(pcs[i, 0], pcs[i, 1], c=color, s=100, edgecolors='black', linewidths=0.5, zorder=5)
        ax.annotate(label, (pcs[i, 0], pcs[i, 1]), fontsize=8, ha='center', va='bottom',
                    xytext=(0, 8), textcoords='offset points')

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#3F6FA0', label='M9'),
                       Patch(facecolor='#B36A6A', label='M9 + Lignin')]
    ax.legend(handles=legend_elements, fontsize=11)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
    title = 'PCA of Protein Group Intensities (VSN-normalized)' if is_vsn else 'PCA of Protein Group Intensities'
    ax.set_title(title, fontsize=14)
    sns.despine()

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_heatmap_top_DE(diff_df, pg_matrix_df, output_path, top_n=50, is_vsn=False):
    """Heatmap of top differentially expressed proteins (uses VSN-normalized data when available)."""
    if not HAS_VIZ or diff_df is None or pg_matrix_df is None:
        return

    sig_df = diff_df[diff_df['significant']].copy()
    if len(sig_df) == 0:
        print("  [INFO] No significant proteins for heatmap, skipping")
        return

    sig_df['abs_fc'] = sig_df['log2FC'].abs()
    top = sig_df.nlargest(min(top_n, len(sig_df)), 'abs_fc')

    sample_cols = [c for c in pg_matrix_df.columns if match_sample_column(c)]
    top_ids = [idx for idx in top['protein_group'] if idx in pg_matrix_df.index]
    if len(top_ids) == 0:
        return

    if is_vsn:
        data_log2 = pg_matrix_df.loc[top_ids, sample_cols].copy()
    else:
        data = pg_matrix_df.loc[top_ids, sample_cols].copy().replace(0, np.nan)
        data_log2 = np.log2(data)
    # Z-score
    data_z = data_log2.subtract(data_log2.mean(axis=1), axis=0).divide(data_log2.std(axis=1), axis=0)
    data_z = data_z.fillna(0)

    # Rename columns to readable labels
    col_labels = {c: get_sample_label(match_sample_column(c)) for c in sample_cols}
    data_z = data_z.rename(columns=col_labels)

    col_colors = []
    for col in sample_cols:
        sample_id = match_sample_column(col)
        condition = SAMPLE_GROUPS.get(sample_id, 'unknown')
        col_colors.append('#3F6FA0' if condition == 'M9' else '#B36A6A')

    fig_height = max(6, len(top_ids) * 0.3)
    g = sns.clustermap(data_z, cmap=NORD_CMAP, center=0,
                       figsize=(10, fig_height),
                       col_colors=col_colors,
                       row_cluster=True, col_cluster=True,
                       yticklabels=True, xticklabels=True,
                       linewidths=0.3, linecolor='white',
                       cbar_kws={'label': 'Z-score'})
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), fontsize=8, rotation=45, ha='right')
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=5)
    g.fig.suptitle(f'Top {len(top_ids)} Differentially Expressed Proteins', fontsize=14, y=1.02)

    g.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_strain_DE_summary(diff_df, output_path):
    """DE protein statistics by strain (including condition-specific proteins)"""
    if not HAS_VIZ or diff_df is None:
        return

    # All significant DE proteins
    de_df = diff_df[diff_df['direction'].isin(['up_in_lignin', 'down_in_lignin'])].copy()
    if len(de_df) == 0:
        print("  [INFO] No DE proteins for strain DE summary, skipping")
        return

    strain_summary = de_df.groupby(['strain_name', 'direction']).size().unstack(fill_value=0)
    for col in ['up_in_lignin', 'down_in_lignin']:
        if col not in strain_summary.columns:
            strain_summary[col] = 0

    strain_summary = strain_summary.sort_values('up_in_lignin', ascending=True)

    fig, ax = plt.subplots(figsize=(11, 7))
    y = np.arange(len(strain_summary))
    bar_h = 0.65

    ax.barh(y, strain_summary['up_in_lignin'], color='#B36A6A', label='Up in lignin', height=bar_h)
    ax.barh(y, -strain_summary['down_in_lignin'], color='#3F6FA0', label='Down in lignin', height=bar_h)

    ax.set_yticks(y)
    ax.set_yticklabels(strain_summary.index, fontsize=10)
    ax.set_xlabel('Number of DE proteins', fontsize=12)
    ax.set_title('Differentially Expressed Proteins by Strain', fontsize=13)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.legend(fontsize=9, loc='lower right')
    sns.despine()

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


# ==========================================================================
# Step 6: Summary Report
# ==========================================================================
def generate_summary_report(qc_df, mapping_df, contrib_df, diff_df):
    print("\n" + "=" * 60)
    print("[STEP 6] Generating summary report")
    print("=" * 60)

    lines = [
        "=" * 70,
        "DIA Metaproteomics Analysis Summary Report",
        "11-Strain Lignin Degradation Consortium",
        f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 70,
        "",
    ]

    if qc_df is not None:
        lines.extend([
            "1. Quality Control",
            "-" * 40,
            f"   Samples analyzed: {len(qc_df)}",
            f"   Mean precursors/sample: {qc_df['n_precursors'].mean():,.0f}",
            f"   Mean peptides/sample: {qc_df['n_peptides'].mean():,.0f}",
            f"   Mean protein groups/sample: {qc_df['n_protein_groups'].mean():,.0f}",
            f"   Precursor ID CV: {qc_df['n_precursors'].std()/qc_df['n_precursors'].mean()*100:.1f}%"
            if qc_df['n_precursors'].mean() > 0 else "   Precursor ID CV: N/A",
            "",
        ])

    if mapping_df is not None:
        total = len(mapping_df)
        unique = (mapping_df['strain_attribution'] == 'strain_unique').sum()
        shared = (mapping_df['strain_attribution'] == 'shared').sum()
        contam = (mapping_df['strain_attribution'] == 'contaminant').sum()
        sp_unique = (mapping_df['species_attribution'] == 'species_unique').sum()
        lines.extend([
            "2. Peptide Identification & Strain Attribution",
            "-" * 40,
            f"   Total identified peptides: {total:,}",
            f"   Strain-unique: {unique:,} ({100*unique/total:.1f}%)",
            f"   Shared across strains: {shared:,} ({100*shared/total:.1f}%)",
            f"   Contaminant: {contam:,} ({100*contam/total:.1f}%)",
            f"   Species-unique: {sp_unique:,} ({100*sp_unique/total:.1f}%)",
            "",
        ])

    if diff_df is not None:
        n_total = len(diff_df)
        n_both = (diff_df['category'] == 'both').sum()
        n_m9_spec = (diff_df['category'] == 'M9_specific').sum()
        n_lig_spec = (diff_df['category'] == 'lignin_specific').sum()
        n_sig = diff_df['significant'].sum()
        n_up = (diff_df['direction'] == 'up_in_lignin').sum()
        n_down = (diff_df['direction'] == 'down_in_lignin').sum()
        lines.extend([
            "3. Differential Analysis (M9 vs M9+lignin)",
            "-" * 40,
            f"   Total protein groups tested: {n_total:,}",
            f"     Observed in both conditions: {n_both:,}",
            f"     M9-specific (imputed in lignin): {n_m9_spec:,}",
            f"     Lignin-specific (imputed in M9): {n_lig_spec:,}",
            f"   Missing values: Perseus-style imputation N(mu-1.8*sigma, 0.3*sigma)",
            f"   Significant (|log2FC|>1, adj.p<0.05): {n_sig:,}",
            f"     Up in lignin: {n_up}",
            f"     Down in lignin: {n_down}",
            f"     Not significant: {n_total - n_sig:,}",
            "",
        ])

    lines.extend([
        "4. Analysis Parameters",
        "-" * 40,
        "   Search engine: DIA-NN 2.2.0 (library-free mode)",
        "   FDR: 1% (precursor and protein level)",
        "   MBR: Enabled (--reanalyse)",
        f"   Database: 11-strain combined + 175 contaminants (49,563 entries)",
        "   Fixed mod: Carbamidomethyl (C, --unimod4)",
        "   Enzyme: Trypsin/P, max 1 missed cleavage",
        "   Peptide length: 7-30 aa",
        "   Precursor charge: 2-4",
        "   Precursor m/z: 300-1800",
        "   Fragment m/z: 200-1800",
        "   Normalization: VSN (Huber et al., 2002 Bioinformatics)",
        "   Statistics: limma eBayes(trend=TRUE, robust=TRUE) + BH FDR",
        "   Reference: Ritchie et al. (2015) Nucleic Acids Res 43(7):e47",
        "",
        "5. Strain Attribution Strategy",
        "-" * 40,
        "   Primary results: Protein group level (robust, all peptides)",
        "   Strain attribution: Unique peptides only (conservative)",
        "   Same-species strains grouped at species level:",
        "     B.subtilis KF24 + D9B56 -> B.subtilis",
        "     B.velezensis MB7B11 + MB7B13 -> B.velezensis",
        "   Shared peptides: NOT assigned to specific strains",
        "",
        "6. Key Caveats",
        "-" * 40,
        "   - Same-species strain pairs share ~80% peptides, limiting strain-level resolution",
        "   - Paenibacillus, Lysinibacillus, B.toyonensis: excellent resolution (>96% unique)",
        "   - Contaminant filtering: 175 common contaminant proteins excluded",
        "   - DIA-NN protein groups may merge proteins from different strains",
        "   - Strain contribution uses only unique peptides (conservative estimate)",
        "",
    ])

    report_text = '\n'.join(lines)
    report_path = os.path.join(RESULTS_DIR, "analysis_summary.txt")
    with open(report_path, 'w') as f:
        f.write(report_text)
    print(report_text)
    print(f"  Report saved to: {report_path}")


# ==========================================================================
# Main
# ==========================================================================
def main():
    print("=" * 70)
    print("DIA Metaproteomics Downstream Analysis v4.0 (limma + vsn)")
    print("11-Strain Lignin Degradation Consortium")
    print(f"Python: {sys.executable}")
    print(f"Working directory: {WORKDIR}")
    print("=" * 70)

    create_dirs()

    # Save analysis configuration
    config = {
        'version': '4.0',
        'sample_groups': SAMPLE_GROUPS,
        'strain_map': STRAIN_MAP,
        'species_level_map': SPECIES_LEVEL_MAP,
        'workdir': WORKDIR,
        'python_env': sys.executable,
        'diann_report_parquet': DIANN_REPORT_PARQUET,
        'diann_report_tsv': DIANN_REPORT_TSV,
        'diann_pg_matrix': DIANN_PG_MATRIX,
    }
    config_path = os.path.join(RESULTS_DIR, "analysis_config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    # Check if DIA-NN has been run
    if not os.path.exists(DIANN_REPORT_PARQUET) and not os.path.exists(DIANN_REPORT_TSV):
        print(f"\n[INFO] DIA-NN report not found:")
        print(f"  {DIANN_REPORT_PARQUET}")
        print(f"  {DIANN_REPORT_TSV}")
        print("[INFO] Please run DIA-NN first: bash run_diann.sh")
        return

    # Load data
    report_df = load_diann_report(DIANN_REPORT_PARQUET, DIANN_REPORT_TSV)
    pg_matrix = load_pg_matrix(DIANN_PG_MATRIX)

    # Step 1: QC Checks
    qc_df = qc_check(report_df, pg_matrix)

    # Step 2: Peptide-to-strain mapping
    mapping_df = build_peptide_strain_mapping(report_df)
    mapping_df.to_csv(os.path.join(RESULTS_DIR, "peptide_strain_mapping.tsv"), sep='\t', index=False)

    # Step 3: Strain Contribution Analysis
    contrib_df = strain_contribution_analysis(report_df, mapping_df)
    contrib_df.to_csv(os.path.join(RESULTS_DIR, "strain_contribution.tsv"), sep='\t', index=False)

    # Step 4: VSN Normalization + Differential Analysis (limma)
    diff_df, vsn_matrix = differential_analysis(pg_matrix)
    if diff_df is not None:
        diff_df.to_csv(os.path.join(RESULTS_DIR, "differential_analysis.tsv"), sep='\t', index=False)
        # Save all DE proteins: significant (both groups) + condition-specific
        de_df = diff_df[diff_df['significant']].sort_values(
            ['direction', 'log2FC'], ascending=[True, False], na_position='last'
        )
        de_df.to_csv(os.path.join(RESULTS_DIR, "differential_significant.tsv"), sep='\t', index=False)
        print(f"  DE proteins saved: {len(de_df)} "
              f"(up: {(de_df['direction']=='up_in_lignin').sum()}, "
              f"down: {(de_df['direction']=='down_in_lignin').sum()})")

    # Step 5: Visualization
    print("\n" + "=" * 60)
    print("[STEP 5] Generating figures")
    print("=" * 60)
    if HAS_VIZ:
        # Normalization diagnostics (distribution at each processing step)
        if pg_matrix is not None and vsn_matrix is not None:
            plot_normalization_diagnostics(
                pg_matrix, vsn_matrix, diff_df,
                os.path.join(FIG_DIR, "normalization_diagnostics.pdf"))
        plot_volcano(diff_df, os.path.join(FIG_DIR, "volcano_plot.pdf"))
        plot_strain_contribution(contrib_df, os.path.join(FIG_DIR, "strain_contribution.pdf"))
        plot_peptide_sharing(mapping_df, os.path.join(FIG_DIR, "peptide_sharing.pdf"))
        # Use VSN-normalized data for PCA and heatmap
        viz_matrix = vsn_matrix if vsn_matrix is not None else pg_matrix
        plot_pca(viz_matrix, os.path.join(FIG_DIR, "pca_samples.pdf"), is_vsn=True)
        plot_heatmap_top_DE(diff_df, viz_matrix, os.path.join(FIG_DIR, "heatmap_top_DE.pdf"), is_vsn=True)
        plot_strain_DE_summary(diff_df, os.path.join(FIG_DIR, "strain_DE_summary.pdf"))
    else:
        print("  [SKIP] Visualization packages not available")

    # Step 6: Summary Report
    generate_summary_report(qc_df, mapping_df, contrib_df, diff_df)

    print("\n" + "=" * 70)
    print("Analysis complete!")
    print(f"Results: {RESULTS_DIR}")
    print(f"Figures: {FIG_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
