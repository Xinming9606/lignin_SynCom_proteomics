#!/usr/bin/env python3
"""
Publication Figures & Source Data v1.0
======================================
Generates ALL publication-ready figures with:
  - Full Perseus imputation (ALL 12,797 missing values filled)
  - Nord-style colormap (#3F6FA0 → grey85 → #B36A6A)
  - EM strain deconvolution (all 11 strains)
  - Excel source data (.xlsx) for every figure

Output: results/publication/
  Fig1_volcano.pdf + .xlsx
  Fig2_PCA.pdf + .xlsx
  Fig3_heatmap_top50_DE.pdf + .xlsx
  Fig4_lignin_enzymes.pdf + .xlsx
  Fig5_community_composition.pdf + .xlsx
  Fig6_strain_contribution.pdf + .xlsx
  SFig1_imputation_QC.pdf + .xlsx
  SFig2_heatmap_strain_resolved.pdf + .xlsx
  SFig3_EM_vs_unique.pdf + .xlsx
  SFig4_GO_enrichment.pdf + .xlsx
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# ===== Configuration =====
DEFAULT_WORKDIR = os.path.dirname(os.path.abspath(__file__))
WORKDIR = os.environ.get("BLISG_WORKDIR", DEFAULT_WORKDIR)
DIANN_DIR = os.environ.get("BLISG_DIANN_DIR", os.path.join(WORKDIR, "diann_output"))
RESULTS_DIR = os.environ.get("BLISG_RESULTS_DIR", os.path.join(WORKDIR, "results"))
PG_MATRIX = os.path.join(DIANN_DIR, "report.pg_matrix.tsv")
DIANN_REPORT = os.path.join(DIANN_DIR, "report.parquet")
DIFF_ANALYSIS = os.path.join(RESULTS_DIR, "differential_analysis.tsv")
FUNC_ANNOT = os.path.join(RESULTS_DIR, "functional_annotation.tsv")
LIGNIN_PFAM = os.path.join(RESULTS_DIR, "lignin_enzymes_pfam_validated.tsv")
PEPTIDE_MAP = os.path.join(RESULTS_DIR, "peptide_strain_mapping.tsv")
STRAIN_EM_REL = os.path.join(RESULTS_DIR, "strain_relative_abundance_EM.tsv")
STRAIN_EM_ABS = os.path.join(RESULTS_DIR, "strain_abundance_EM.tsv")
STRAIN_DE_EM = os.path.join(RESULTS_DIR, "strain_level_DE_EM.tsv")
GO_ENRICHMENT = os.path.join(RESULTS_DIR, "go_enrichment.tsv")
VSN_MATRIX = os.path.join(RESULTS_DIR, "vsn_normalized.tsv")
FASTA_FILE = os.environ.get("BLISG_FASTA", os.path.join(WORKDIR, "combined_11strains.fasta"))

PUBDIR = os.environ.get("BLISG_PUBDIR", os.path.join(RESULTS_DIR, "publication"))
os.makedirs(PUBDIR, exist_ok=True)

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

STRAIN_FULL = {
    "S01": "B.safensis", "S02": "B.paralicheniformis",
    "S03": "B.altitudinis", "S04": "B.subtilis_KF24",
    "S05": "L.pakistanensis", "S06": "B.velezensis_MB7B11",
    "S07": "B.toyonensis", "S08": "B.velezensis_MB7B13",
    "S09": "B.subtilis_D9B56", "S10": "B.licheniformis",
    "S11": "Paenibacillus",
}

STRAIN_SHORT_FROM_FULL = {
    "B.safensis_CEW-AP100": "B.saf", "B.paralicheniformis_CEW1W": "B.para",
    "B.altitudinis_G6S2": "B.alt", "B.subtilis_KF24": "B.sub(K)",
    "L.pakistanensis_LY92": "L.pak", "B.velezensis_MB7B11": "B.vel(11)",
    "B.toyonensis_PueblaS2": "B.toy", "B.velezensis_MB7B13": "B.vel(13)",
    "B.subtilis_D9B56": "B.sub(D)", "B.licheniformis_D9B45": "B.lic",
    "Paenibacillus_sp_11B": "Paeni",
}

STRAIN_COLORS = {
    "B.saf": "#1f77b4", "B.para": "#ff7f0e", "B.alt": "#2ca02c",
    "B.sub(K)": "#d62728", "L.pak": "#9467bd", "B.vel(11)": "#8c564b",
    "B.toy": "#e377c2", "B.vel(13)": "#7f7f7f", "B.sub(D)": "#bcbd22",
    "B.lic": "#17becf", "Paeni": "#ff1493",
}

PERSEUS_DOWNSHIFT = 1.8
PERSEUS_WIDTH = 0.3
MIN_VALID = 3

# ===== mhq/PcpA family label overrides =====
# Verified by: NCBI CDD domain architecture + pairwise sequence alignment (BLOSUM62)
#              + genomic synteny (NCBI IPG + feature table)
# All 5 ring-cleaving dioxygenases: VOC/PcpA superfamily (domain arch 10327061)
# Two subfamilies: MhqO (Paenibacillus, Fanitsios 2025) / MhqA (Bacillus, Toewe 2007)
MHQ_LABEL_OVERRIDES = {
    # S11 mhqDO cluster (NZ_JAUKNS010000005.1): mhqD → mhqO, syntenic
    "S11|WP_079344057.1": "MhqO ring-cleaving dioxygenase",       # 60% to B2 MhqO
    "S11|WP_301880910.1": "MhqD C-C hydrolase",                   # 57.7% to B2 MhqD
    # S04 mhqA (NCBI PGAP gene name, ref: NP_389170.1)
    "S04|WP_015252261.1": "MhqA ring-cleaving dioxygenase",       # NCBI gene=mhqA
    # S01/S02: MhqA-type (64-70% to S04 MhqA, different genomic context)
    "S01|WP_056766242.1": "MhqA-type ring-cleaving dioxygenase",  # 63.6% to S04 MhqA
    "S02|WP_128822293.1": "MhqA-type ring-cleaving dioxygenase",  # 69.6% to S04 MhqA
}

# ===== Publication Style (matching R ggplot2 theme) =====
# Colors from R code: #B36A6A (muted red), #3F6FA0 (muted blue), grey70
UP_COLOR = '#B36A6A'      # Up in lignin / M9+lignin condition
DN_COLOR = '#3F6FA0'      # Down in lignin / M9 condition
NS_COLOR = '#b3b3b3'      # Not significant (grey70)
COND_M9 = '#3F6FA0'       # M9 condition
COND_LIG = '#B36A6A'      # M9+lignin condition
# Nord-style heatmap palette: #3F6FA0 -> grey85 -> #B36A6A
from matplotlib.colors import LinearSegmentedColormap
NORD_CMAP = LinearSegmentedColormap.from_list(
    'nord', ['#3F6FA0', '#d9d9d9', '#B36A6A'], N=100)

def set_pub_style():
    """Set matplotlib rcParams to match R publication theme."""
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
        'figure.titleweight': 'bold',
        'axes.linewidth': 1.0,
        'axes.edgecolor': 'black',
        'axes.facecolor': 'none',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'axes.grid': False,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,      # TrueType fonts in PDF
        'ps.fonttype': 42,
    })

set_pub_style()

LOG_LINES = []
def log(msg):
    print(msg)
    LOG_LINES.append(msg)


# =========================================================================
# Helper Functions
# =========================================================================
def match_sample(col):
    for sid in SAMPLE_GROUPS:
        if sid in str(col):
            return sid
    return None

def sample_label(sid):
    q = sid.split('_')[-1]
    return f"{q}_{SAMPLE_GROUPS.get(sid, '?')}"

def truncate(desc, n=45):
    desc = str(desc)
    for suf in [' [Bacillus', ' [Bacillaceae', ' [Bacillales', ' [Bacteria',
                ' [Paenibacillus', ' [Lysinibacillus', ' [Firmicutes']:
        if suf in desc:
            desc = desc.split(suf)[0]
    # Clean trailing incomplete bracket tags
    if desc.endswith(' [') or desc.endswith('['):
        desc = desc.rstrip('[ ')
    return desc[:n-2] + '..' if len(desc) > n else desc

def parse_protein_group(pg):
    """Parse protein_group ID into individual members.

    E.g. 'S01|WP_003211078.1;S02|WP_003181247.1' →
    [('S01', 'WP_003211078.1'), ('S02', 'WP_003181247.1')]
    """
    members = []
    for member in str(pg).split(';'):
        member = member.strip()
        if '|' in member:
            parts = member.split('|', 1)
            members.append((parts[0], parts[1]))
        elif member:
            members.append(('', member))
    return members


def build_full_annotation(protein_groups, func_df, uniprot_annot=None):
    """Build comprehensive annotation table for a list of protein groups.

    Returns a DataFrame with parsed strain/accession info plus all available
    functional metadata (description, UniProt ID, GO, EC, Pfam, KEGG).
    """
    if uniprot_annot is None:
        uniprot_annot = {}

    rows = []
    for pg in protein_groups:
        # Get functional annotation row
        frow = func_df[func_df['protein_group'] == pg]
        if len(frow) == 0:
            continue
        frow = frow.iloc[0]

        # Parse members
        members = parse_protein_group(pg)
        strain_ids = [m[0] for m in members]
        wp_accessions = [m[1] for m in members]
        strain_names = [STRAIN_FULL.get(sid, sid) for sid in strain_ids]

        row = {
            'protein_group': pg,
            'wp_accessions': '; '.join(wp_accessions),
            'strain_ids': '; '.join(strain_ids),
            'strain_names': '; '.join(strain_names),
            'n_strains': len(set(strain_ids)),
            'representative_strain': str(frow.get('strain_name', '')),
            'gene_names': str(frow.get('gene_names', '')),
            'description': truncate(str(frow.get('description', '')), 200),
            'log2FC': frow.get('log2FC', np.nan),
            'adj_p_value': frow.get('adj_p_value', np.nan),
            'mean_log2_M9': frow.get('mean_log2_M9', np.nan),
            'mean_log2_lignin': frow.get('mean_log2_lignin', np.nan),
            'direction': str(frow.get('direction', '')),
            'category': str(frow.get('category', '')),
            'uniprot_id': str(frow.get('uniprot_id', '')),
            'ec_number': str(frow.get('ec_number', '')),
            'go_ids': str(frow.get('go_ids', '')),
            'pfam': str(frow.get('pfam', '')),
            'kegg': str(frow.get('kegg', '')),
            'functional_category': str(frow.get('functional_category', '')),
        }

        # Build per-member gene names and protein names from UniProt
        member_genes = []
        member_names = []
        for sid, wp in members:
            fasta_id = f"{sid}|{wp}"
            ua = uniprot_annot.get(fasta_id, {})
            gene = ua.get('gene_names', '')
            name = ua.get('protein_name', '')
            if gene:
                member_genes.append(f"{sid}: {gene}")
            if name:
                member_names.append(f"{sid}: {name}")
        row['member_gene_names'] = '; '.join(member_genes) if member_genes else ''
        row['uniprot_protein_names'] = '; '.join(member_names) if member_names else ''

        rows.append(row)

    return pd.DataFrame(rows)


def load_uniprot_annot_dict():
    """Load uniprot_annotations.tsv into a dict keyed by fasta_id."""
    annot_file = os.path.join(RESULTS_DIR, "uniprot_annotations.tsv")
    if not os.path.exists(annot_file):
        return {}
    df = pd.read_csv(annot_file, sep='\t', dtype=str).fillna('')
    result = {}
    for _, row in df.iterrows():
        fid = row.get('fasta_id', '')
        if fid:
            result[fid] = {
                'uniprot_id': row.get('uniprot_id', ''),
                'gene_names': row.get('gene_names', ''),
                'protein_name': row.get('protein_name', ''),
                'organism': row.get('organism', ''),
                'go_ids': row.get('go_ids', ''),
                'ec_number': row.get('ec_number', ''),
                'pfam': row.get('pfam', ''),
                'kegg': row.get('kegg', ''),
            }
    return result


def save_xlsx(filepath, sheets_dict):
    """Save dict of DataFrames as multi-sheet Excel."""
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        for name, df in sheets_dict.items():
            sheet = name[:31]  # Excel 31-char limit
            df.to_excel(writer, sheet_name=sheet)
    log(f"  Excel: {os.path.basename(filepath)} ({len(sheets_dict)} sheets)")


def build_id_columns(pgs, labels, uniprot_annot):
    """Build identifier columns (protein_group, WP, strain, gene, label) for data sheets."""
    rows = []
    for pg in pgs:
        members = parse_protein_group(pg)
        wp_list = [m[1] for m in members]
        sid_list = [m[0] for m in members]
        snames = [STRAIN_FULL.get(s, s) for s in sid_list]
        gnames = []
        for s, w in members:
            ua = uniprot_annot.get(f"{s}|{w}", {})
            g = ua.get('gene_names', '')
            if g:
                gnames.append(g.split()[0])
        rows.append({
            'protein_group': pg,
            'wp_accession': '; '.join(wp_list),
            'strain': '; '.join(snames),
            'gene_name': '; '.join(gnames) if gnames else '',
            'display_label': labels.get(pg, pg),
        })
    return pd.DataFrame(rows, index=pgs)


def prepend_ids(data_df, pgs, labels, uniprot_annot):
    """Prepend identifier columns to a data matrix for Excel export."""
    id_df = build_id_columns(pgs, labels, uniprot_annot)
    return pd.concat([id_df, data_df.set_index(pd.Index(pgs))], axis=1)


# =========================================================================
# Data Loading & Full Perseus Imputation
# =========================================================================
def load_and_impute():
    """Load VSN-normalized matrix and apply Perseus imputation.

    Uses vsn_normalized.tsv from downstream_analysis.py (VSN normalization
    by Huber et al. 2002), ensuring figures use the same normalized data
    as the limma differential expression analysis.
    Falls back to log2(raw) if VSN matrix is not available.
    """
    log("=" * 70)
    log("PUBLICATION FIGURES v1.0 — VSN + Full Imputation + Excel Source Data")
    log("=" * 70)

    log("\n[LOAD] Reading data files...")
    pg = pd.read_csv(PG_MATRIX, sep='\t', index_col=0)
    diff_df = pd.read_csv(DIFF_ANALYSIS, sep='\t')
    func_df = pd.read_csv(FUNC_ANNOT, sep='\t')

    sample_cols = [c for c in pg.columns if match_sample(c)]
    m9_cols = [c for c in sample_cols if SAMPLE_GROUPS.get(match_sample(c)) == 'M9']
    lig_cols = [c for c in sample_cols if SAMPLE_GROUPS.get(match_sample(c)) == 'M9_lignin']

    # Load UniProt annotations for full traceability
    uniprot_annot = load_uniprot_annot_dict()

    log(f"  PG matrix: {len(pg):,} protein groups x {len(sample_cols)} samples")
    log(f"  DE analysis: {len(diff_df):,} entries")
    log(f"  UniProt annotations: {len(uniprot_annot):,} entries")

    # ---- Load VSN-normalized data (same as used for limma DE) ----
    if os.path.exists(VSN_MATRIX):
        vsn_df = pd.read_csv(VSN_MATRIX, sep='\t', index_col=0)
        # Match VSN columns to PG matrix columns
        vsn_sample_cols = [c for c in vsn_df.columns if match_sample(c)]
        # Ensure same column order as pg
        col_map = {}
        for sc in sample_cols:
            sid = match_sample(sc)
            for vc in vsn_sample_cols:
                if match_sample(vc) == sid:
                    col_map[sc] = vc
                    break
        data_vsn = vsn_df[[col_map[c] for c in sample_cols]].copy()
        data_vsn.columns = sample_cols  # Use same column names as PG matrix
        log(f"  VSN-normalized matrix loaded: {len(data_vsn):,} proteins")
        log("  [OK] Using VSN-normalized data (consistent with limma DE analysis)")
    else:
        log("  [WARNING] VSN matrix not found, falling back to log2(raw)")
        log("           Run downstream_analysis.py first for proper normalization!")
        data_raw = pg[sample_cols].copy().replace(0, np.nan)
        data_vsn = np.log2(data_raw)

    n_total_na = data_vsn.isna().sum().sum()

    # Tier classification (based on observed values, not imputed)
    nv_m9 = data_vsn[m9_cols].notna().sum(axis=1)
    nv_lig = data_vsn[lig_cols].notna().sum(axis=1)
    tier = pd.Series('sparse', index=data_vsn.index)
    tier[(nv_m9 >= MIN_VALID) & (nv_lig >= MIN_VALID)] = 'both'
    tier[(nv_m9 >= MIN_VALID) & (nv_lig <= 1)] = 'M9_specific'
    tier[(nv_lig >= MIN_VALID) & (nv_m9 <= 1)] = 'lignin_specific'
    both_m = tier == 'both'; m9s_m = tier == 'M9_specific'; ligs_m = tier == 'lignin_specific'
    tier[(nv_m9 >= MIN_VALID) & ~both_m & ~m9s_m] = 'M9_enriched'
    tier[(nv_lig >= MIN_VALID) & ~both_m & ~ligs_m & (tier != 'M9_enriched')] = 'lignin_enriched'

    # Full Perseus imputation on VSN-normalized data — ALL NaN
    data_imp = data_vsn.copy()
    imp_mask = pd.DataFrame(False, index=data_vsn.index, columns=sample_cols)
    np.random.seed(42)

    for col in sample_cols:
        valid = data_vsn[col].dropna()
        mu, sigma = valid.mean(), valid.std()
        imp_mu = mu - PERSEUS_DOWNSHIFT * sigma
        imp_sigma = PERSEUS_WIDTH * sigma
        na_idx = data_vsn[col].isna()
        n_na = na_idx.sum()
        if n_na > 0:
            data_imp.loc[na_idx, col] = np.random.normal(imp_mu, imp_sigma, n_na)
            imp_mask.loc[na_idx, col] = True

    n_imp = imp_mask.sum().sum()
    log(f"\n  [IMPUTATION] {n_imp:,}/{n_total_na:,} NaN imputed (100%)")
    log(f"  Tier: both={int((tier=='both').sum())}, M9_spec={int((tier=='M9_specific').sum())}, "
        f"lig_spec={int((tier=='lignin_specific').sum())}, enriched={int((tier.isin(['M9_enriched','lignin_enriched'])).sum())}, "
        f"sparse={int((tier=='sparse').sum())}")

    # Verification: confirm VSN values are used (not log2 raw)
    _test_pg = 'S01|WP_056766242.1'
    _q5 = [c for c in sample_cols if 'Q5' in c]
    if _test_pg in data_imp.index and _q5:
        log(f"  [VERIFY] {_test_pg} Q5 = {data_imp.loc[_test_pg, _q5[0]]:.6f} (VSN expected: ~14.031)")

    # Rename columns to readable labels
    col_rename = {c: sample_label(match_sample(c)) for c in sample_cols}

    return (pg, diff_df, func_df, data_imp, imp_mask, tier,
            sample_cols, m9_cols, lig_cols, col_rename, uniprot_annot)


# =========================================================================
# Fig 1: Volcano Plot
# =========================================================================
def fig1_volcano(diff_df, data_imp, imp_mask, tier, func_df, uniprot_annot, PUBDIR):
    log("\n[Fig1] Volcano Plot...")

    fig, ax = plt.subplots(figsize=(10, 8))

    # All proteins with valid adjusted p-values (imputation enables testing all)
    df_plot = diff_df[diff_df['adj_p_value'].notna()].copy()
    df_plot['neg_log10_p'] = -np.log10(df_plot['adj_p_value'].clip(lower=1e-300))

    # Classify points
    sig_up = df_plot['direction'] == 'up_in_lignin'
    sig_down = df_plot['direction'] == 'down_in_lignin'
    ns = df_plot['direction'] == 'ns'

    # Not significant (background), then significant on top
    ax.scatter(df_plot.loc[ns, 'log2FC'], df_plot.loc[ns, 'neg_log10_p'],
               c=NS_COLOR, s=6, alpha=0.85, label=f'Not significant ({ns.sum()})',
               edgecolors='none', zorder=1)
    ax.scatter(df_plot.loc[sig_down, 'log2FC'], df_plot.loc[sig_down, 'neg_log10_p'],
               c=DN_COLOR, s=10, alpha=0.85, label=f'Downregulated in lignin ({sig_down.sum()})',
               edgecolors='none', zorder=2)
    ax.scatter(df_plot.loc[sig_up, 'log2FC'], df_plot.loc[sig_up, 'neg_log10_p'],
               c=UP_COLOR, s=10, alpha=0.85, label=f'Upregulated in lignin ({sig_up.sum()})',
               edgecolors='none', zorder=2)

    # Significance threshold lines
    ax.axhline(-np.log10(0.05), color='black', ls='--', lw=1.0)
    ax.axvline(-1, color='black', ls='--', lw=1.0)
    ax.axvline(1, color='black', ls='--', lw=1.0)

    # Label top significant hits (by gene name from func_df if available)
    try:
        from adjustText import adjust_text
        top = df_plot[df_plot['direction'] != 'ns'].nlargest(15, 'neg_log10_p')
        if func_df is not None and 'description' in func_df.columns:
            desc_map = func_df.set_index('protein_group')['description'].to_dict()
        else:
            desc_map = {}
        texts = []
        for _, r in top.iterrows():
            pg = str(r['protein_group'])
            desc = desc_map.get(pg, '')
            if desc and desc != 'Unknown' and len(desc) < 40:
                short = desc.split(' OS=')[0][:25]
            elif '|' in pg:
                short = pg.split('|')[1].split(';')[0]
            else:
                short = pg[:20]
            texts.append(ax.annotate(short, (r['log2FC'], r['neg_log10_p']),
                                     fontsize=5.5, alpha=0.85))
        adjust_text(texts, ax=ax, arrowprops={'arrowstyle': '-', 'color': 'grey',
                                                   'lw': 0.5, 'alpha': 0.5})
    except ImportError:
        pass

    n_tested = len(df_plot)
    n_sig = (sig_up | sig_down).sum()

    ax.set_xlabel('log$_2$(Fold Change): M9+lignin / M9')
    ax.set_ylabel('$-$log$_{10}$(adjusted p-value)')
    ax.set_title(f'Differential Protein Expression\n'
                 f'({n_tested:,} tested, {n_sig:,} significant '
                 f'at |log$_2$FC| > 1, adj. p < 0.05)')
    ax.legend(fontsize=12, loc='upper left', framealpha=0.9,
              edgecolor='none', fancybox=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    fig.savefig(os.path.join(PUBDIR, "Fig1_volcano.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data — full annotation with traceability
    full_annot = build_full_annotation(diff_df['protein_group'].tolist(),
                                        func_df, uniprot_annot)
    full_annot['imputation_tier'] = full_annot['protein_group'].map(tier)
    save_xlsx(os.path.join(PUBDIR, "Fig1_volcano_source.xlsx"),
              {"DE_all_proteins": full_annot})
    log(f"  Fig1 saved: {len(full_annot):,} proteins")


# =========================================================================
# Fig 2: PCA
# =========================================================================
def fig2_pca(data_imp, tier, sample_cols, m9_cols, lig_cols, col_rename, PUBDIR):
    log("\n[Fig2] PCA...")

    # Use Tier 1 + 2b (complete after imputation)
    imputable = tier.isin({'both', 'M9_enriched', 'lignin_enriched'})
    pca_data = data_imp.loc[imputable, sample_cols].dropna()
    log(f"  Proteins for PCA: {len(pca_data):,}")

    X = pca_data.T.values
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(9, 8))
    cm = {'M9': COND_M9, 'M9_lignin': COND_LIG}
    mk = {'M9': 'o', 'M9_lignin': 's'}

    for i, col in enumerate(sample_cols):
        sid = match_sample(col)
        cond = SAMPLE_GROUPS.get(sid, '?')
        ax.scatter(pcs[i,0], pcs[i,1], c=cm.get(cond), s=150, marker=mk.get(cond, 'o'),
                   edgecolors='black', lw=0.8, zorder=5)
        ax.annotate(sample_label(sid), (pcs[i,0], pcs[i,1]), fontsize=9, ha='center',
                    va='bottom', xytext=(0,10), textcoords='offset points', fontweight='bold')

    # 95% CI ellipses
    from matplotlib.patches import Ellipse
    for cond, color in cm.items():
        idx = [i for i, c in enumerate(sample_cols) if SAMPLE_GROUPS.get(match_sample(c)) == cond]
        if len(idx) >= 3:
            pts = pcs[idx]
            center = pts.mean(axis=0)
            cov = np.cov(pts.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            angle = np.degrees(np.arctan2(eigvecs[1,1], eigvecs[0,1]))
            w = 2 * np.sqrt(eigvals[1] * 5.991)
            h = 2 * np.sqrt(eigvals[0] * 5.991)
            ax.add_patch(Ellipse(center, w, h, angle=angle,
                                 fc=color, alpha=0.1, ec=color, ls='--', lw=1.5))

    ax.legend(handles=[mpatches.Patch(fc=COND_M9, alpha=0.5, label='M9 (control)'),
                        mpatches.Patch(fc=COND_LIG, alpha=0.5, label='M9+lignin')],
              fontsize=12, loc='best', edgecolor='none')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title(f'PCA — {len(pca_data):,} Proteins (Perseus-imputed)')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    fig.savefig(os.path.join(PUBDIR, "Fig2_PCA.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data
    pc_df = pd.DataFrame({
        'Sample': [sample_label(match_sample(c)) for c in sample_cols],
        'Condition': [SAMPLE_GROUPS.get(match_sample(c)) for c in sample_cols],
        'PC1': pcs[:,0], 'PC2': pcs[:,1],
    })
    var_df = pd.DataFrame({
        'Component': ['PC1', 'PC2'],
        'Variance_explained_pct': pca.explained_variance_ratio_[:2] * 100,
    })
    save_xlsx(os.path.join(PUBDIR, "Fig2_PCA_source.xlsx"),
              {"PC_coordinates": pc_df, "Variance_explained": var_df,
               "Imputed_matrix": pca_data.rename(columns=col_rename)})
    log(f"  Fig2 saved")


# =========================================================================
# Fig 3: Top 50 DE Heatmap (clustermap with dendrograms)
# =========================================================================
def fig3_heatmap_top_de(data_imp, imp_mask, tier, func_df, diff_df,
                         sample_cols, m9_cols, lig_cols, col_rename, uniprot_annot, PUBDIR):
    log("\n[Fig3] Top 50 DE Heatmap...")

    # Select top 50 balanced proteins
    # 60% quantitative DE (from 'both' tier), 40% condition-specific
    sig = func_df[(func_df['significant'] == True) & (func_df['category'] == 'both')].copy()
    sig['abs_fc'] = sig['log2FC'].abs()

    n_quant = 30  # 60% of 50
    n_cond = 20   # 40% of 50

    sig_up = sig[sig['direction'] == 'up_in_lignin'].nlargest(n_quant, 'abs_fc')
    sig_dn = sig[sig['direction'] == 'down_in_lignin'].nlargest(n_quant, 'abs_fc')
    quant = pd.concat([sig_up.head(15), sig_dn.head(15)])

    m9_spec = func_df[func_df['direction'] == 'M9_specific'].copy()
    lig_spec = func_df[func_df['direction'] == 'lignin_specific'].copy()
    for df in [m9_spec, lig_spec]:
        df['mean_int'] = df[['mean_log2_M9', 'mean_log2_lignin']].max(axis=1)
    cond = pd.concat([m9_spec.nlargest(10, 'mean_int'), lig_spec.nlargest(10, 'mean_int')])

    selected = pd.concat([quant, cond]).drop_duplicates(subset='protein_group').head(50)

    # Enforce strain diversity (max 40% from one strain)
    max_per = 20
    strain_cnt = selected['strain_name'].value_counts()
    if strain_cnt.max() > max_per:
        keep = []
        cnt = {}
        for _, r in selected.iterrows():
            s = r['strain_name']
            cnt[s] = cnt.get(s, 0) + 1
            if cnt[s] <= max_per:
                keep.append(r['protein_group'])
        # Backfill
        pool = func_df[
            (func_df['significant'] == True) | func_df['direction'].isin(['M9_specific', 'lignin_specific'])
        ]
        pool = pool[~pool['protein_group'].isin(keep)]
        pool['abs_fc'] = pool['log2FC'].abs().fillna(0)
        for _, r in pool.sort_values('abs_fc', ascending=False).iterrows():
            if len(keep) >= 50: break
            s = r['strain_name']
            if cnt.get(s, 0) < max_per:
                keep.append(r['protein_group'])
                cnt[s] = cnt.get(s, 0) + 1
        selected = func_df[func_df['protein_group'].isin(keep)].drop_duplicates(subset='protein_group').head(50)

    pgs = [pg for pg in selected['protein_group'] if pg in data_imp.index]
    log(f"  Selected {len(pgs)} proteins")

    # Build Z-score matrix
    hm = data_imp.loc[pgs, sample_cols].copy()
    row_means = hm.mean(axis=1)
    row_stds = hm.std(axis=1).replace(0, 1)
    hm_z = hm.subtract(row_means, axis=0).divide(row_stds, axis=0)

    # Row labels
    labels = {}
    for pg in pgs:
        row = selected[selected['protein_group'] == pg].iloc[0]
        sn = STRAIN_SHORT_FROM_FULL.get(str(row.get('strain_name', '')), '?')
        desc = truncate(str(row.get('description', '')), 40)
        labels[pg] = f"[{sn}] {desc}"

    hm_z.index = [labels[pg] for pg in pgs]
    hm_z.columns = [col_rename[c] for c in sample_cols]

    # Row colors: strain + direction
    strain_colors = []
    dir_colors = []
    for pg in pgs:
        row = selected[selected['protein_group'] == pg].iloc[0]
        sn = STRAIN_SHORT_FROM_FULL.get(str(row.get('strain_name', '')), '?')
        d = str(row.get('direction', ''))
        strain_colors.append(STRAIN_COLORS.get(sn, '#ccc'))
        dir_colors.append(UP_COLOR if 'up' in d or 'lignin' in d else DN_COLOR)

    row_colors_df = pd.DataFrame({
        'Strain': strain_colors,
        'DE': dir_colors,
    }, index=hm_z.index)

    # Column colors: condition
    col_colors = pd.Series(
        [COND_M9 if 'M9_lignin' not in c else COND_LIG for c in hm_z.columns],
        index=hm_z.columns, name='Condition')

    # Clustermap
    vmax = min(2.5, hm_z.abs().max().max())
    g = sns.clustermap(
        hm_z, cmap=NORD_CMAP, center=0, vmin=-vmax, vmax=vmax,
        figsize=(14, max(12, len(pgs) * 0.35)),
        row_colors=row_colors_df, col_colors=col_colors,
        linewidths=0.5, linecolor='white',
        dendrogram_ratio=(0.08, 0.08),
        cbar_kws={'label': 'Z-score (log2 intensity)'},
        yticklabels=True, xticklabels=True,
        col_cluster=True, row_cluster=True,
    )
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=7)
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), fontsize=9, rotation=45, ha='right')
    g.fig.suptitle('Top 50 Differentially Expressed Proteins\n'
                   '(All missing values imputed — Perseus N(μ-1.8σ, 0.3σ))',
                   fontsize=14, fontweight='bold', y=1.02)

    # Strain legend
    unique_strains = list(dict.fromkeys([STRAIN_SHORT_FROM_FULL.get(str(r.get('strain_name','')), '?')
                                          for _, r in selected.iterrows()]))
    handles = [mpatches.Patch(fc=STRAIN_COLORS.get(s, '#ccc'), label=s) for s in unique_strains]
    handles += [mpatches.Patch(fc=DN_COLOR, label='M9 / Down'),
                mpatches.Patch(fc=UP_COLOR, label='Lignin / Up')]
    g.fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 0.98),
                 fontsize=7, frameon=True, ncol=2, title='Annotation', title_fontsize=8)

    g.savefig(os.path.join(PUBDIR, "Fig3_heatmap_top50_DE.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data with full identifiers for traceability
    renamed_cols = [col_rename[c] for c in sample_cols]
    raw_log2 = pd.DataFrame(data_imp.loc[pgs, sample_cols].values,
                            index=pgs, columns=renamed_cols)
    imp_sub = pd.DataFrame(imp_mask.loc[pgs, sample_cols].values.astype(int),
                           index=pgs, columns=renamed_cols)
    hm_z_raw = pd.DataFrame(hm_z.values, index=pgs, columns=hm_z.columns)

    hm_z_out = prepend_ids(hm_z_raw, pgs, labels, uniprot_annot)
    raw_log2_out = prepend_ids(raw_log2, pgs, labels, uniprot_annot)
    imp_sub_out = prepend_ids(imp_sub, pgs, labels, uniprot_annot)

    # Full annotation with gene names, strain IDs, WP accessions
    full_annot = build_full_annotation(pgs, func_df, uniprot_annot)
    full_annot['imputation_tier'] = full_annot['protein_group'].map(tier)

    save_xlsx(os.path.join(PUBDIR, "Fig3_heatmap_top50_DE_source.xlsx"), {
        "Zscore_matrix": hm_z_out,
        "Log2_intensity_imputed": raw_log2_out,
        "Imputation_mask": imp_sub_out,
        "Full_annotations": full_annot,
    })
    log(f"  Fig3 saved: {len(pgs)} proteins, strains: {selected['strain_name'].nunique()}")


# =========================================================================
# Fig 4: Lignin Enzyme Heatmap
# =========================================================================
def fig4_lignin(data_imp, imp_mask, tier, func_df, sample_cols, col_rename, uniprot_annot, PUBDIR):
    log("\n[Fig4] Lignin Enzyme Heatmap...")

    LIGNIN_BASIC = os.path.join(RESULTS_DIR, "lignin_enzymes.tsv")
    use_pfam = os.path.exists(LIGNIN_PFAM)
    use_basic = os.path.exists(LIGNIN_BASIC)

    if use_pfam:
        lig_df = pd.read_csv(LIGNIN_PFAM, sep='\t')
        log("  Source: Pfam-validated lignin enzymes")
    elif use_basic:
        lig_df = pd.read_csv(LIGNIN_BASIC, sep='\t')
        log("  Source: keyword/EC-annotated lignin enzymes (no Pfam)")
    else:
        log("  [SKIP] No lignin enzyme file found")
        return

    pgs = [pg for pg in lig_df['protein_group'] if pg in data_imp.index]
    log(f"  Lignin enzymes matched to matrix: {len(pgs)}")

    hm = data_imp.loc[pgs, sample_cols].copy()
    row_means = hm.mean(axis=1)
    row_stds = hm.std(axis=1).replace(0, 1)
    hm_z = hm.subtract(row_means, axis=0).divide(row_stds, axis=0)

    # Labels
    labels = {}
    strain_c = []
    dir_c = []
    pfam_c = []
    for pg in pgs:
        r = lig_df[lig_df['protein_group'] == pg].iloc[0]
        sn = STRAIN_SHORT_FROM_FULL.get(str(r.get('strain_name', '')), '?')
        if pg in MHQ_LABEL_OVERRIDES:
            desc = MHQ_LABEL_OVERRIDES[pg]
        else:
            desc = truncate(str(r.get('description', '')), 38)
        labels[pg] = f"[{sn}] {desc}"
        strain_c.append(STRAIN_COLORS.get(sn, '#ccc'))
        d = str(r.get('direction', ''))
        dir_c.append(UP_COLOR if 'up' in d or 'lignin' in d else DN_COLOR)
        if use_pfam:
            conf = str(r.get('validation_confidence', ''))
            pfam_c.append('#27ae60' if conf == 'High' else '#f39c12' if conf == 'Medium' else '#bdc3c7')
        else:
            src = str(r.get('annotation_source', 'keyword'))
            pfam_c.append('#27ae60' if 'EC' in src else '#f39c12' if src == 'keyword' else '#bdc3c7')

    hm_z.index = [labels[pg] for pg in pgs]
    hm_z.columns = [col_rename[c] for c in sample_cols]

    row_colors_df = pd.DataFrame({
        'Strain': strain_c, 'DE': dir_c, 'Pfam': pfam_c,
    }, index=hm_z.index)
    col_colors = pd.Series(
        [COND_M9 if 'M9_lignin' not in c else COND_LIG for c in hm_z.columns],
        index=hm_z.columns, name='Condition')

    vmax = min(2.5, hm_z.abs().max().max())
    g = sns.clustermap(
        hm_z, cmap=NORD_CMAP, center=0, vmin=-vmax, vmax=vmax,
        figsize=(14, max(10, len(pgs) * 0.38)),
        row_colors=row_colors_df, col_colors=col_colors,
        linewidths=0.5, linecolor='white',
        dendrogram_ratio=(0.08, 0.08),
        cbar_kws={'label': 'Z-score (log2 intensity)'},
        yticklabels=True, xticklabels=True,
        col_cluster=True, row_cluster=True,
    )
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=7.5)
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), fontsize=9, rotation=45, ha='right')
    if use_pfam:
        title_str = f'Lignin-Related Enzymes ({len(pgs)} Pfam-validated)'
    else:
        title_str = f'Lignin-Related Enzymes ({len(pgs)} keyword/EC-annotated)'
    g.fig.suptitle(f'{title_str}\nAll missing values imputed',
                   fontsize=14, fontweight='bold', y=1.02)

    handles = [mpatches.Patch(fc=DN_COLOR, label='M9 / Down'),
               mpatches.Patch(fc=UP_COLOR, label='Lignin / Up')]
    if use_pfam:
        handles += [mpatches.Patch(fc='#27ae60', label='Pfam: High'),
                    mpatches.Patch(fc='#f39c12', label='Pfam: Medium')]
    else:
        handles += [mpatches.Patch(fc='#27ae60', label='EC-confirmed'),
                    mpatches.Patch(fc='#f39c12', label='Keyword only')]
    g.fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 0.97),
                 fontsize=7, frameon=True, title='Annotation', title_fontsize=8)

    g.savefig(os.path.join(PUBDIR, "Fig4_lignin_enzymes.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data — include full identifiers for traceability
    renamed_cols = [col_rename[c] for c in sample_cols]
    raw_log2 = pd.DataFrame(data_imp.loc[pgs, sample_cols].values,
                            index=pgs, columns=renamed_cols)
    imp_sub = pd.DataFrame(imp_mask.loc[pgs, sample_cols].values.astype(int),
                           index=pgs, columns=renamed_cols)
    hm_z_raw = pd.DataFrame(hm_z.values, index=pgs, columns=hm_z.columns)

    hm_z_out = prepend_ids(hm_z_raw, pgs, labels, uniprot_annot)
    raw_log2_out = prepend_ids(raw_log2, pgs, labels, uniprot_annot)
    imp_sub_out = prepend_ids(imp_sub, pgs, labels, uniprot_annot)

    # Full annotation with traceability
    full_annot = build_full_annotation(pgs, func_df, uniprot_annot)
    # Merge lignin-specific columns from lig_df
    lig_extra_cols = []
    if use_pfam:
        lig_extra_cols = ['pfam_domains', 'validation_confidence']
    else:
        for col in ['lignin_enzyme_class', 'annotation_source']:
            if col in lig_df.columns:
                lig_extra_cols.append(col)
    if lig_extra_cols:
        lig_extra = lig_df[lig_df['protein_group'].isin(pgs)][
            ['protein_group'] + [c for c in lig_extra_cols if c in lig_df.columns]
        ].drop_duplicates(subset='protein_group')
        full_annot = full_annot.merge(lig_extra, on='protein_group', how='left')

    save_xlsx(os.path.join(PUBDIR, "Fig4_lignin_enzymes_source.xlsx"), {
        "Zscore_matrix": hm_z_out,
        "Log2_intensity_imputed": raw_log2_out,
        "Imputation_mask": imp_sub_out,
        "Full_annotations": full_annot,
    })
    log(f"  Fig4 saved: {len(pgs)} enzymes")


# =========================================================================
# Fig 5: Community Composition (EM)
# =========================================================================
def fig5_community(PUBDIR):
    log("\n[Fig5] Community Composition (EM)...")

    em_rel = pd.read_csv(STRAIN_EM_REL, sep='\t', index_col=0)
    em_rel.index = [idx.split(' (')[0] for idx in em_rel.index]

    m9_c = [c for c in em_rel.columns if 'M9_lignin' not in c and 'M9' in c]
    lig_c = [c for c in em_rel.columns if 'M9_lignin' in c]
    ordered = m9_c + lig_c

    plot_data = em_rel[ordered].copy()
    # Sort by lignin dominance
    plot_data['mean_lig'] = plot_data[lig_c].mean(axis=1)
    plot_data = plot_data.sort_values('mean_lig', ascending=False).drop('mean_lig', axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={'width_ratios': [1.2, 1]})

    # Left: Heatmap
    ax = axes[0]
    plot_log = np.log10(plot_data + 0.01)
    im = ax.imshow(plot_log.values, aspect='auto', cmap='YlOrRd', vmin=-2, vmax=2, interpolation='none')
    for i in range(plot_data.shape[0]):
        for j in range(plot_data.shape[1]):
            val = plot_data.iloc[i, j]
            if val >= 1:
                txt, color = f"{val:.1f}", 'white' if val > 20 else 'black'
            elif val >= 0.1:
                txt, color = f"{val:.2f}", 'black'
            else:
                txt, color = f"{val:.3f}", 'gray'
            ax.text(j, i, txt, ha='center', va='center', fontsize=7, color=color)

    ax.set_xticks(range(len(ordered)))
    ax.set_xticklabels(ordered, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(plot_data)))
    ax.set_yticklabels(plot_data.index, fontsize=10)
    ax.axvline(len(m9_c) - 0.5, color='white', lw=2)
    for i in range(len(plot_data) + 1): ax.axhline(i - 0.5, color='white', lw=0.5)
    for j in range(len(ordered) + 1): ax.axvline(j - 0.5, color='white', lw=0.5)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label('log10(% abundance)', fontsize=9)
    ax.set_title('Community Composition\n(EM deconvolution, all 11 strains)', fontsize=12, fontweight='bold')

    # Right: Stacked bar
    ax2 = axes[1]
    bottom = np.zeros(len(ordered))
    for sid in reversed(list(plot_data.index)):
        vals = plot_data.loc[sid].values
        c = STRAIN_COLORS.get(sid, '#ccc')
        ax2.bar(range(len(ordered)), vals, bottom=bottom, color=c, label=sid, edgecolor='white', lw=0.3)
        bottom += vals
    ax2.set_xticks(range(len(ordered)))
    ax2.set_xticklabels(ordered, rotation=45, ha='right', fontsize=9)
    ax2.set_ylabel('Relative Abundance (%)', fontsize=10)
    ax2.set_title('Stacked Community Composition', fontsize=12, fontweight='bold')
    ax2.axvline(len(m9_c) - 0.5, color='black', lw=1, ls='--', alpha=0.5)
    ax2.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8, title='Strain')
    ax2.set_ylim(0, 105)

    fig.tight_layout()
    fig.savefig(os.path.join(PUBDIR, "Fig5_community_composition.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data
    save_xlsx(os.path.join(PUBDIR, "Fig5_community_composition_source.xlsx"), {
        "Relative_abundance_pct": em_rel,
        "Absolute_abundance": pd.read_csv(STRAIN_EM_ABS, sep='\t', index_col=0),
    })
    log(f"  Fig5 saved: {len(em_rel)} strains x {len(em_rel.columns)} samples")


# =========================================================================
# Fig 6: Strain Contribution (EM)
# =========================================================================
def fig6_strain_contribution(PUBDIR):
    log("\n[Fig6] Strain Contribution (EM)...")

    em_rel = pd.read_csv(STRAIN_EM_REL, sep='\t', index_col=0)
    em_de = pd.read_csv(STRAIN_DE_EM, sep='\t')
    em_rel.index = [idx.split(' (')[0] for idx in em_rel.index]

    m9_c = [c for c in em_rel.columns if 'M9_lignin' not in c and 'M9' in c]
    lig_c = [c for c in em_rel.columns if 'M9_lignin' in c]
    m9_mean = em_rel[m9_c].mean(axis=1)
    lig_mean = em_rel[lig_c].mean(axis=1)
    sort_idx = lig_mean.sort_values(ascending=True).index

    fig, axes = plt.subplots(1, 3, figsize=(18, 8), gridspec_kw={'width_ratios': [1, 1, 0.8]})
    y = np.arange(len(sort_idx))

    for ax_i, (ax, means, title, title_color) in enumerate([
        (axes[0], m9_mean[sort_idx], 'M9 (control)', COND_M9),
        (axes[1], lig_mean[sort_idx], 'M9 + Lignin', COND_LIG),
    ]):
        colors = [STRAIN_COLORS.get(s, '#ccc') for s in means.index]
        bars = ax.barh(y, means.values, height=0.7, color=colors, edgecolor='white', lw=0.3)
        ax.set_yticks(y)
        ax.set_yticklabels(means.index, fontsize=10)
        ax.set_xlabel('Relative Abundance (%)', fontsize=11)
        ax.set_title(title, fontsize=13, fontweight='bold', color=title_color)
        ax.set_xscale('log')
        ax.set_xlim(0.01, 100)
        for bar, val in zip(bars, means.values):
            ax.text(bar.get_width()*1.1, bar.get_y()+bar.get_height()/2,
                    f'{val:.1f}%', va='center', fontsize=8)

    # Fold change
    ax = axes[2]
    fc_vals = em_de.set_index('strain_short')['log2FC'].reindex(sort_idx).values
    sig_vals = em_de.set_index('strain_short')['significant'].reindex(sort_idx).values
    fc_colors = [UP_COLOR if fc > 0 else DN_COLOR for fc in fc_vals]
    bars = ax.barh(y, fc_vals, height=0.7, color=fc_colors, alpha=0.7,
                   edgecolor=['black' if s else 'gray' for s in sig_vals],
                   linewidth=[1.5 if s else 0.5 for s in sig_vals])
    ax.axvline(0, color='black', lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlabel('log2(Fold Change)', fontsize=11)
    ax.set_title('DE (EM)', fontsize=13, fontweight='bold')
    for bar, fc, sig in zip(bars, fc_vals, sig_vals):
        star = '*' if sig else ''
        x_pos = fc + 0.2 if fc > 0 else fc - 0.2
        ax.text(x_pos, bar.get_y()+bar.get_height()/2,
                f'{fc:+.1f}{star}', va='center', ha='left' if fc > 0 else 'right',
                fontsize=8, fontweight='bold')

    fig.suptitle('Strain Community — EM Deconvolution (all 11 strains)',
                 fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(os.path.join(PUBDIR, "Fig6_strain_contribution.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data
    src = em_de.copy()
    src['mean_pct_M9'] = [m9_mean.get(s, 0) for s in src['strain_short']]
    src['mean_pct_lignin'] = [lig_mean.get(s, 0) for s in src['strain_short']]
    save_xlsx(os.path.join(PUBDIR, "Fig6_strain_contribution_source.xlsx"), {
        "Strain_DE_statistics": src,
        "Relative_abundance_matrix": em_rel,
    })
    log(f"  Fig6 saved")


# =========================================================================
# SFig 1: Imputation QC
# =========================================================================
def sfig1_imputation_qc(data_imp, imp_mask, tier, sample_cols, col_rename, PUBDIR):
    log("\n[SFig1] Imputation QC...")

    data_log2_orig = data_imp.copy()
    # Reconstruct original by setting imputed cells to NaN
    data_orig = data_imp.copy()
    data_orig[imp_mask] = np.nan

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # A: Before imputation
    ax = axes[0, 0]
    for i, col in enumerate(sample_cols):
        sid = match_sample(col)
        cond = SAMPLE_GROUPS.get(sid)
        color = COND_M9 if cond == 'M9' else COND_LIG
        vals = data_orig[col].dropna()
        ax.hist(vals, bins=60, alpha=0.4, color=color)
    ax.set_xlabel('log2(intensity)'); ax.set_ylabel('Frequency')
    ax.set_title('A) Before Imputation')

    # B: After imputation
    ax = axes[0, 1]
    for col in sample_cols:
        sid = match_sample(col)
        cond = SAMPLE_GROUPS.get(sid)
        color = COND_M9 if cond == 'M9' else COND_LIG
        obs = data_imp.loc[~imp_mask[col], col].dropna()
        ax.hist(obs, bins=60, alpha=0.4, color=color)
        imp = data_imp.loc[imp_mask[col], col]
        if len(imp) > 0:
            ax.hist(imp, bins=30, alpha=0.6, color=color, edgecolor='black', lw=0.5, hatch='///')
    ax.set_xlabel('log2(intensity)'); ax.set_ylabel('Frequency')
    ax.set_title('B) After Imputation (/// = imputed)')

    # C: Tier classification
    ax = axes[1, 0]
    tc = tier.value_counts()
    colors_map = {'both': '#6A9F6A', 'M9_specific': COND_M9, 'lignin_specific': COND_LIG,
                  'M9_enriched': '#85C1E9', 'lignin_enriched': '#F1948A', 'sparse': '#bdc3c7'}
    bars = ax.bar(range(len(tc)), tc.values, color=[colors_map.get(t, '#999') for t in tc.index])
    ax.set_xticks(range(len(tc)))
    ax.set_xticklabels(tc.index, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Proteins'); ax.set_title('C) Tier Classification')
    for bar, cnt in zip(bars, tc.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'{cnt:,}', ha='center', fontsize=8)

    # D: Correlation after imputation
    ax = axes[1, 1]
    imputable = tier.isin({'both', 'M9_enriched', 'lignin_enriched'})
    corr = data_imp.loc[imputable, sample_cols].corr()
    labels_short = [col_rename[c].split('_')[0] for c in sample_cols]
    sns.heatmap(corr, annot=True, fmt='.3f', cmap='YlOrRd', vmin=0.85, vmax=1.0,
                ax=ax, xticklabels=labels_short, yticklabels=labels_short,
                linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})
    ax.set_title('D) Sample Correlation (after imputation)')

    fig.suptitle('Supplementary: Missing Value Imputation QC', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    fig.savefig(os.path.join(PUBDIR, "SFig1_imputation_QC.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data
    imp_stats = pd.DataFrame({
        'Sample': [col_rename[c] for c in sample_cols],
        'N_observed': [(~imp_mask[c]).sum() for c in sample_cols],
        'N_imputed': [imp_mask[c].sum() for c in sample_cols],
        'Pct_imputed': [imp_mask[c].mean() * 100 for c in sample_cols],
    })
    save_xlsx(os.path.join(PUBDIR, "SFig1_imputation_QC_source.xlsx"), {
        "Imputation_statistics": imp_stats,
        "Tier_classification": tier.value_counts().reset_index().rename(columns={'index': 'Tier', 0: 'Count'}),
        "Correlation_matrix": corr.rename(columns=dict(zip(sample_cols, [col_rename[c] for c in sample_cols])),
                                            index=dict(zip(sample_cols, [col_rename[c] for c in sample_cols]))),
    })
    log(f"  SFig1 saved")


# =========================================================================
# SFig 2: Strain-Resolved Heatmap (single-strain groups only)
# =========================================================================
def sfig2_heatmap_strain_resolved(data_imp, imp_mask, tier, func_df,
                                    sample_cols, col_rename, uniprot_annot, PUBDIR):
    log("\n[SFig2] Strain-Resolved Heatmap (single-strain)...")

    # Load overlap data to find single-strain groups
    overlap_file = os.path.join(WORKDIR, "results", "protein_group_strain_overlap.tsv")
    if not os.path.exists(overlap_file):
        log("  [SKIP] No overlap data")
        return

    overlap = pd.read_csv(overlap_file, sep='\t')
    single_pgs = set(overlap[overlap['is_single_strain']]['protein_group'])
    func_single = func_df[func_df['protein_group'].isin(single_pgs)].copy()

    # Balanced selection (same logic as Fig3)
    sig = func_single[(func_single['significant'] == True) & (func_single['category'] == 'both')].copy()
    sig['abs_fc'] = sig['log2FC'].abs()
    sig_up = sig[sig['direction'] == 'up_in_lignin'].nlargest(15, 'abs_fc')
    sig_dn = sig[sig['direction'] == 'down_in_lignin'].nlargest(15, 'abs_fc')
    quant = pd.concat([sig_up, sig_dn])

    m9_sp = func_single[func_single['direction'] == 'M9_specific'].copy()
    lig_sp = func_single[func_single['direction'] == 'lignin_specific'].copy()
    for df in [m9_sp, lig_sp]:
        df['mean_int'] = df[['mean_log2_M9', 'mean_log2_lignin']].max(axis=1)
    cond_sel = pd.concat([m9_sp.nlargest(10, 'mean_int'), lig_sp.nlargest(10, 'mean_int')])
    selected = pd.concat([quant, cond_sel]).drop_duplicates(subset='protein_group').head(50)

    pgs = [pg for pg in selected['protein_group'] if pg in data_imp.index]
    hm = data_imp.loc[pgs, sample_cols].copy()
    row_means = hm.mean(axis=1); row_stds = hm.std(axis=1).replace(0, 1)
    hm_z = hm.subtract(row_means, axis=0).divide(row_stds, axis=0)

    labels = {}
    strain_c = []; dir_c = []
    for pg in pgs:
        r = selected[selected['protein_group'] == pg].iloc[0]
        sn = STRAIN_SHORT_FROM_FULL.get(str(r.get('strain_name', '')), '?')
        labels[pg] = f"[{sn}] {truncate(str(r.get('description', '')), 40)}"
        strain_c.append(STRAIN_COLORS.get(sn, '#ccc'))
        d = str(r.get('direction', ''))
        dir_c.append(UP_COLOR if 'up' in d or 'lignin' in d else DN_COLOR)

    hm_z.index = [labels[pg] for pg in pgs]
    hm_z.columns = [col_rename[c] for c in sample_cols]

    row_colors_df = pd.DataFrame({'Strain': strain_c, 'DE': dir_c}, index=hm_z.index)
    col_colors = pd.Series(
        [COND_M9 if 'M9_lignin' not in c else COND_LIG for c in hm_z.columns],
        index=hm_z.columns, name='Condition')

    vmax = min(2.5, hm_z.abs().max().max())
    g = sns.clustermap(
        hm_z, cmap=NORD_CMAP, center=0, vmin=-vmax, vmax=vmax,
        figsize=(14, max(12, len(pgs) * 0.35)),
        row_colors=row_colors_df, col_colors=col_colors,
        linewidths=0.5, linecolor='white', dendrogram_ratio=(0.08, 0.08),
        cbar_kws={'label': 'Z-score'}, yticklabels=True, xticklabels=True,
    )
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=7)
    g.fig.suptitle('Strain-Resolved DE Proteins (single-strain groups only)',
                   fontsize=14, fontweight='bold', y=1.02)
    g.savefig(os.path.join(PUBDIR, "SFig2_heatmap_strain_resolved.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data with full identifiers
    renamed_cols = [col_rename[c] for c in sample_cols]
    raw_log2 = pd.DataFrame(data_imp.loc[pgs, sample_cols].values,
                            index=pgs, columns=renamed_cols)
    hm_z_raw = pd.DataFrame(hm_z.values, index=pgs, columns=hm_z.columns)

    hm_z_out = prepend_ids(hm_z_raw, pgs, labels, uniprot_annot)
    raw_log2_out = prepend_ids(raw_log2, pgs, labels, uniprot_annot)

    full_annot = build_full_annotation(pgs, func_df, uniprot_annot)

    save_xlsx(os.path.join(PUBDIR, "SFig2_heatmap_strain_resolved_source.xlsx"), {
        "Zscore_matrix": hm_z_out,
        "Log2_intensity_imputed": raw_log2_out,
        "Full_annotations": full_annot,
    })
    log(f"  SFig2 saved: {len(pgs)} proteins")


# =========================================================================
# Fig 7: Community Composition Pie Charts
# =========================================================================
def fig7_community_pie(PUBDIR):
    log("\n[Fig7] Community Composition Pie Charts...")

    em_rel = pd.read_csv(STRAIN_EM_REL, sep='\t', index_col=0)
    em_rel.index = [idx.split(' (')[0] for idx in em_rel.index]

    m9_c = [c for c in em_rel.columns if 'M9_lignin' not in c and 'M9' in c]
    lig_c = [c for c in em_rel.columns if 'M9_lignin' in c]

    m9_mean = em_rel[m9_c].mean(axis=1).sort_values(ascending=False)
    lig_mean = em_rel[lig_c].mean(axis=1).sort_values(ascending=False)

    colors = [STRAIN_COLORS.get(s, '#ccc') for s in m9_mean.index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    # Helper: auto-format label — show % only if >= 1%
    def make_autopct():
        def autopct(pct):
            return f'{pct:.1f}%' if pct >= 1.0 else ''
        return autopct

    # Left: M9 condition
    wedges1, _, autotexts1 = ax1.pie(
        m9_mean.values, labels=None, colors=colors,
        autopct=make_autopct(), pctdistance=0.75,
        startangle=90, counterclock=False,
        wedgeprops={'edgecolor': 'white', 'linewidth': 0.8})
    for at in autotexts1:
        at.set_fontsize(8)
    ax1.set_title('M9 (control)', fontsize=13, fontweight='bold')

    # Right: M9+lignin condition
    colors_lig = [STRAIN_COLORS.get(s, '#ccc') for s in lig_mean.index]
    _, _, autotexts2 = ax2.pie(
        lig_mean.values, labels=None, colors=colors_lig,
        autopct=make_autopct(), pctdistance=0.75,
        startangle=90, counterclock=False,
        wedgeprops={'edgecolor': 'white', 'linewidth': 0.8})
    for at in autotexts2:
        at.set_fontsize(8)
    ax2.set_title('M9 + lignin', fontsize=13, fontweight='bold')

    # Shared legend
    legend_labels = [f"{s} ({m9_mean.get(s, 0):.1f}% / {lig_mean.get(s, 0):.1f}%)"
                     for s in m9_mean.index]
    fig.legend(wedges1, legend_labels, loc='lower center', ncol=3,
               fontsize=9, title='Strain (M9% / Lignin%)', title_fontsize=10,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle('Community Composition (EM deconvolution)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    fig.savefig(os.path.join(PUBDIR, "Fig7_community_pie.pdf"),
                dpi=300, bbox_inches='tight')
    plt.close()

    # Source data
    src = pd.DataFrame({'strain': m9_mean.index,
                        'mean_M9_pct': m9_mean.values,
                        'mean_lignin_pct': [lig_mean.get(s, 0) for s in m9_mean.index]})
    save_xlsx(os.path.join(PUBDIR, "Fig7_community_pie_source.xlsx"),
              {"Mean_relative_abundance": src})
    log(f"  Fig7 saved: {len(m9_mean)} strains")


# =========================================================================
# SFig 3: EM vs Unique Comparison
# =========================================================================
def sfig3_em_vs_unique(PUBDIR):
    log("\n[SFig3] EM vs Unique Comparison...")

    # Load EM results
    em_rel = pd.read_csv(STRAIN_EM_REL, sep='\t', index_col=0)
    em_rel.index = [idx.split(' (')[0] for idx in em_rel.index]

    # Load peptide data to compute unique-only
    pep_map = pd.read_csv(PEPTIDE_MAP, sep='\t')
    report = pd.read_parquet(DIANN_REPORT)
    pep_quant = report.groupby(['Run', 'Stripped.Sequence']).agg(
        {'Precursor.Quantity': 'sum'}).reset_index()
    pep_quant.columns = ['run', 'peptide', 'intensity']

    pep_to_strains = {}
    for _, r in pep_map.iterrows():
        if r['strain_attribution'] == 'contaminant': continue
        pep_to_strains[r['peptide']] = {
            'strains': r['strains'].split(';'), 'is_unique': r['strain_attribution'] == 'strain_unique'
        }

    STRAIN_IDS = [f"S{i:02d}" for i in range(1, 12)]
    runs = sorted(report['Run'].unique())
    unique_matrix = pd.DataFrame(0.0, index=STRAIN_IDS, columns=runs)
    for run in runs:
        rd = pep_quant[pep_quant['run'] == run]
        for _, r in rd.iterrows():
            pep = r['peptide']
            if pep in pep_to_strains and pep_to_strains[pep]['is_unique']:
                for s in pep_to_strains[pep]['strains']:
                    if s in STRAIN_IDS:
                        unique_matrix.loc[s, run] += r['intensity']
    uniq_rel = unique_matrix.div(unique_matrix.sum(axis=0), axis=1) * 100

    STRAIN_SHORT_BY_ID = {f"S{i:02d}": s for i, s in enumerate(
        ["B.saf", "B.para", "B.alt", "B.sub(K)", "L.pak", "B.vel(11)",
         "B.toy", "B.vel(13)", "B.sub(D)", "B.lic", "Paeni"], 1)}

    m9_runs = [r for r in runs if SAMPLE_GROUPS.get(r) == 'M9']
    lig_runs = [r for r in runs if SAMPLE_GROUPS.get(r) == 'M9_lignin']

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    x = np.arange(11)
    width = 0.35

    for ax, condition_runs, title in [
        (axes[0], m9_runs, 'M9 (control)'),
        (axes[1], lig_runs, 'M9 + Lignin'),
    ]:
        em_vals = em_rel[[r.split('_')[-1] + '_' + SAMPLE_GROUPS[r] for r in condition_runs]
                          if False else []].mean(axis=1).values if False else []
        # Re-index EM properly
        em_means = []
        uniq_means = []
        for sid in STRAIN_IDS:
            short = STRAIN_SHORT_BY_ID[sid]
            em_means.append(em_rel.loc[short, [r.split('_')[-1] + '_' + SAMPLE_GROUPS[r]
                                                 for r in condition_runs]].mean())
            uniq_means.append(uniq_rel.loc[sid, condition_runs].mean())

        ax.bar(x - width/2, em_means, width, label='EM deconvolution', color=DN_COLOR, alpha=0.8)
        ax.bar(x + width/2, uniq_means, width, label='Unique peptides only', color=UP_COLOR, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([STRAIN_SHORT_BY_ID[s] for s in STRAIN_IDS], rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Relative Abundance (%)')
        ax.set_title(title); ax.legend(fontsize=8)
        ax.set_yscale('log'); ax.set_ylim(0.01, 100)

    fig.suptitle('EM vs Unique-Peptide-Only Quantification', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(PUBDIR, "SFig3_EM_vs_unique.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data
    comparison = pd.DataFrame({
        'Strain': [STRAIN_SHORT_BY_ID[s] for s in STRAIN_IDS],
    })
    for sid in STRAIN_IDS:
        short = STRAIN_SHORT_BY_ID[sid]
        comparison.loc[comparison['Strain'] == short, 'EM_M9_pct'] = em_rel.loc[
            short, [r.split('_')[-1] + '_' + SAMPLE_GROUPS[r] for r in m9_runs]].mean()
        comparison.loc[comparison['Strain'] == short, 'Unique_M9_pct'] = uniq_rel.loc[sid, m9_runs].mean()
        comparison.loc[comparison['Strain'] == short, 'EM_lignin_pct'] = em_rel.loc[
            short, [r.split('_')[-1] + '_' + SAMPLE_GROUPS[r] for r in lig_runs]].mean()
        comparison.loc[comparison['Strain'] == short, 'Unique_lignin_pct'] = uniq_rel.loc[sid, lig_runs].mean()

    save_xlsx(os.path.join(PUBDIR, "SFig3_EM_vs_unique_source.xlsx"), {
        "EM_vs_unique_comparison": comparison,
        "EM_relative_abundance": em_rel,
        "Unique_relative_abundance": uniq_rel.rename(index=STRAIN_SHORT_BY_ID),
    })
    log(f"  SFig3 saved")


# =========================================================================
# SFig4: GO Term Enrichment Dot Plot
# =========================================================================
def sfig4_go_enrichment(PUBDIR):
    log("\n[SFig4] GO Enrichment Dot Plot...")

    if not os.path.exists(GO_ENRICHMENT):
        log("  [SKIP] go_enrichment.tsv not found — run functional_analysis.py first")
        return

    go_df = pd.read_csv(GO_ENRICHMENT, sep='\t')
    sig = go_df[go_df['adj_p_value'] < 0.05].copy()
    log(f"  Significant GO terms (adj.p < 0.05): {len(sig)}")

    if len(sig) == 0:
        log("  [SKIP] No significant GO terms")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 10))
    ns_short = {'biological_process': 'BP', 'molecular_function': 'MF', 'cellular_component': 'CC'}

    for ax_idx, (direction, title, edge_color) in enumerate([
        ('up_in_lignin', 'Enriched in M9+Lignin (up-regulated)', UP_COLOR),
        ('down_in_lignin', 'Enriched in M9 (down-regulated)', DN_COLOR),
    ]):
        ax = axes[ax_idx]
        dir_df = sig[sig['direction'] == direction].copy()

        if len(dir_df) == 0:
            ax.text(0.5, 0.5, 'No significant GO terms', ha='center', va='center',
                    transform=ax.transAxes, fontsize=12, color='grey')
            ax.set_title(title, fontsize=11, fontweight='bold')
            ax.set_axis_off()
            continue

        # Top terms per namespace
        top_terms = []
        for ns_full in ['biological_process', 'molecular_function', 'cellular_component']:
            ns_df = dir_df[dir_df['namespace'] == ns_full].head(8)
            top_terms.append(ns_df)
        plot_df = pd.concat(top_terms)

        if len(plot_df) == 0:
            ax.set_axis_off()
            continue

        ns_order = {'biological_process': 0, 'molecular_function': 1, 'cellular_component': 2}
        plot_df = plot_df.copy()
        plot_df['ns_rank'] = plot_df['namespace'].map(ns_order)
        plot_df = plot_df.sort_values(['ns_rank', 'fold_enrichment'], ascending=[True, True])

        ns_label = plot_df['namespace'].map(ns_short).fillna('')
        labels = [f"{row['go_name'][:50]} ({ns})"
                  for (_, row), ns in zip(plot_df.iterrows(), ns_label)]
        y_pos = np.arange(len(labels))

        neg_log_p = -np.log10(plot_df['adj_p_value'].clip(lower=1e-20).values)
        sizes = plot_df['count_in_set'].values.astype(float)
        fold_e = plot_df['fold_enrichment'].values

        size_min, size_max = sizes.min(), sizes.max()
        if size_min == size_max:
            scatter_sizes = np.full(len(sizes), 80.0)
        else:
            scatter_sizes = 30 + 200 * (sizes - size_min) / (size_max - size_min)

        sc = ax.scatter(fold_e, y_pos, s=scatter_sizes, c=neg_log_p, cmap='YlOrRd',
                        edgecolors=edge_color, linewidths=1.0, alpha=0.85,
                        vmin=1.3, vmax=max(neg_log_p.max(), 5))

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel('Fold enrichment', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.axvline(1, color='grey', linestyle='--', linewidth=0.5, alpha=0.5)

        # Namespace separators
        prev_ns = None
        for i, (_, row) in enumerate(plot_df.iterrows()):
            if prev_ns is not None and row['namespace'] != prev_ns:
                ax.axhline(i - 0.5, color='grey', linestyle=':', linewidth=0.5, alpha=0.5)
            prev_ns = row['namespace']

        cbar = plt.colorbar(sc, ax=ax, shrink=0.5, pad=0.02)
        cbar.set_label('-log10(adj. p)', fontsize=8)

    fig.text(0.5, 0.02,
             'Dot size = number of proteins | Color = significance | Fisher\'s exact test, BH-corrected',
             ha='center', fontsize=8, style='italic', color='grey')

    fig.suptitle('GO Term Enrichment Analysis', fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(os.path.join(PUBDIR, "SFig4_GO_enrichment.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

    # Source data
    save_xlsx(os.path.join(PUBDIR, "SFig4_GO_enrichment_source.xlsx"), {
        "GO_enrichment_all": go_df,
        "GO_enrichment_significant": sig,
    })
    log(f"  SFig4 saved: {len(sig)} significant GO terms")


# =========================================================================
# Main
# =========================================================================
def main():
    (pg, diff_df, func_df, data_imp, imp_mask, tier,
     sample_cols, m9_cols, lig_cols, col_rename, uniprot_annot) = load_and_impute()

    fig1_volcano(diff_df, data_imp, imp_mask, tier, func_df, uniprot_annot, PUBDIR)
    fig2_pca(data_imp, tier, sample_cols, m9_cols, lig_cols, col_rename, PUBDIR)
    fig3_heatmap_top_de(data_imp, imp_mask, tier, func_df, diff_df,
                         sample_cols, m9_cols, lig_cols, col_rename, uniprot_annot, PUBDIR)
    fig4_lignin(data_imp, imp_mask, tier, func_df, sample_cols, col_rename, uniprot_annot, PUBDIR)
    fig5_community(PUBDIR)
    fig6_strain_contribution(PUBDIR)
    fig7_community_pie(PUBDIR)
    sfig1_imputation_qc(data_imp, imp_mask, tier, sample_cols, col_rename, PUBDIR)
    sfig2_heatmap_strain_resolved(data_imp, imp_mask, tier, func_df,
                                    sample_cols, col_rename, uniprot_annot, PUBDIR)
    sfig3_em_vs_unique(PUBDIR)
    sfig4_go_enrichment(PUBDIR)

    # Save log
    log("\n" + "=" * 70)
    log("ALL PUBLICATION FIGURES GENERATED")
    log("=" * 70)

    log(f"\nOutput directory: {PUBDIR}")
    log("\nFigures:")
    for f in sorted(os.listdir(PUBDIR)):
        if f.endswith('.pdf'):
            xlsx = f.replace('.pdf', '_source.xlsx')
            has_xlsx = os.path.exists(os.path.join(PUBDIR, xlsx))
            log(f"  {f:<50} Excel: {'YES' if has_xlsx else 'NO'}")

    # Write log file
    with open(os.path.join(PUBDIR, "figure_generation_log.txt"), 'w') as fh:
        fh.write('\n'.join(LOG_LINES))


if __name__ == "__main__":
    main()
