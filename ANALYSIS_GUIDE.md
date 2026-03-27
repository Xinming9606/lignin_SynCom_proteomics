# Data Analysis Guide

Step-by-step documentation of the metaproteomics data analysis pipeline for the 11-strain *Bacillus*/*Lysinibacillus*/*Paenibacillus* lignin degradation consortium.

---

## Step 0a: Sequence Database Construction

**File**: `combined_11strains.fasta`

The search database was constructed by combining predicted proteomes from the 11 consortium strains, each downloaded from NCBI RefSeq (O'Leary et al., 2016):

| Strain ID | Species | GCF Assembly | Proteins |
|-----------|---------|--------------|----------|
| S01 | *B. safensis* CEW-AP100 | GCF_030122965.1 | 3,710 |
| S02 | *B. paralicheniformis* CEW1W | GCF_030123025.1 | 4,264 |
| S03 | *B. altitudinis* G6S2 | GCF_030123125.1 | 3,784 |
| S04 | *B. subtilis* KF24 | GCF_030123145.1 | 4,262 |
| S05 | *L. pakistanensis* LY92 | GCF_030123265.1 | 5,000 |
| S06 | *B. velezensis* MB7B11 | GCF_030123285.1 | 3,761 |
| S07 | *B. toyonensis* PueblaS2 | GCF_030167055.1 | 5,584 |
| S08 | *B. velezensis* MB7B13 | GCF_030348465.1 | 3,998 |
| S09 | *B. subtilis* D9B56 | GCF_030348595.1 | 4,310 |
| S10 | *B. licheniformis* D9B45 | GCF_030348625.1 | 4,358 |
| S11 | *Paenibacillus* sp. 11B | GCF_030487755.1 | 6,357 |
| CONT | Laboratory contaminants (cRAP) | — | 175 |
| **Total** | | | **49,563** |

**Construction steps**:
1. Download `*_protein.faa` from NCBI RefSeq for each GCF accession
2. Prefix each protein header with strain ID: `>Snn|WP_accession description [strain=...] [gcf=...]`
3. Concatenate all 11 strain FASTA files
4. Append 175 common laboratory contaminants from cRAP (thegpm.org/crap) with `CONT_` prefix

**Protein ID format**: NCBI RefSeq non-redundant protein accessions (WP\_) are used. The strain prefix (S01–S11) enables unambiguous strain-level attribution even for proteins shared across organisms.

**Rationale**: Using strain-specific reference proteomes from the exact genome assemblies provides optimal sensitivity and specificity for defined consortium metaproteomics, as recommended by Tanca et al. (2016) and Kleiner et al. (2017).

---

## Step 0b: DIA-NN Search

**Script**: `run_diann.sh`

- **Input**: Raw `.d` files from Bruker timsTOF HT (diaPASEF)
- **Database**: `combined_11strains.fasta` (49,563 entries)
- **Parameters**: Library-free mode (`--fasta-search --predictor --gen-spec-lib`), 1% FDR (`--qvalue 0.01`), MBR enabled (`--reanalyse`), 1 missed cleavage, peptide length 7–30 aa, precursor charge 2–4, precursor m/z 300–1800, fragment m/z 200–1800
- **Output**: `diann_output/report.pg_matrix.tsv` (protein group × sample matrix), `diann_output/report.parquet` (full precursor-level report)

**Reference**: Demichev V et al. (2020) *Nat Methods* 17:41–44

---

## Step 1: Quality Control and Filtering

**Script**: `downstream_analysis.py` — Steps 1–3

- Count proteins and peptides per sample
- Assess missing value patterns across samples and conditions
- Identify and exclude contaminant proteins (175 CONT_ entries)
- Map peptides to strains (unique vs shared) using FASTA protein IDs

**Key metrics**:
- Protein groups per sample: ~2,800–3,400
- Peptide sharing: fraction of peptides mapping to >1 strain

---

## Step 2: VSN Normalization

**Script**: `downstream_analysis.py` — `vsn_normalize()` function

- **Method**: Variance Stabilizing Normalization via R's `vsn` package
- **Input**: Raw intensities (zeros treated as NA)
- **Process**: The vsn transformation maps raw intensities to a scale where the variance is approximately constant across the intensity range. The output is approximately on a log2 scale.
- **Output**: `results/vsn_normalized.tsv` — variance-stabilized matrix with NAs preserved

**Verification**: After VSN, per-sample density curves should be well-aligned (see analysis walkthrough Page 2). A QQ plot against the normal distribution confirms approximate normality.

**Reference**: Huber W et al. (2002) *Bioinformatics* 18(suppl_1):S96–S104

---

## Step 3: Perseus-Style Imputation

**Script**: `downstream_analysis.py` — within `differential_analysis()`

- **Method**: For each sample, missing values (assumed MNAR — below detection limit) are drawn from N(μ − 1.8σ, 0.3σ), where μ and σ are the mean and standard deviation of observed values in that sample.
- **Parameters**: downshift = 1.8, width = 0.3, random seed = 42
- **Rationale**: In label-free proteomics, most missing values occur because peptide signals fall below the instrument detection limit (Missing Not At Random). Imputing from the lower tail of the observed distribution is a standard approach to preserve the MNAR character while enabling statistical testing of all proteins.
- **Output**: Complete matrix (no NAs) used for limma DE testing

**Note**: ~12,797 NaN values are imputed across all samples. Imputed values are flagged in the results (`n_imputed_M9`, `n_imputed_lignin` columns).

**Reference**: Tyanova S et al. (2016) *Nat Methods* 13:731–740; Lazar C et al. (2016) *J Proteome Res* 15:1116–1125

---

## Step 4: Differential Expression Analysis (limma)

**Script**: `downstream_analysis.py` — `differential_analysis()` + `_run_limma()`

- **Method**: limma with empirical Bayes moderation
- **Pipeline**:
  1. Filter: require ≥3/4 observed (non-imputed) values in at least one condition
  2. Build design matrix: `~0 + condition` (M9 vs M9_lignin)
  3. Fit linear model: `lmFit(expr_mat, design)`
  4. Define contrast: `M9_lignin − M9`
  5. Apply contrast: `contrasts.fit(fit, contrast.matrix)`
  6. Empirical Bayes moderation: `eBayes(fit2, trend=TRUE, robust=TRUE)`
  7. Multiple testing correction: Benjamini-Hochberg FDR
- **Significance thresholds**: |log2FC| > 1 AND adjusted p-value < 0.05
- **Output**: `results/differential_analysis.tsv` (all tested proteins), `results/differential_significant.tsv` (significant only)

**Why `trend=TRUE`**: In proteomics, variance often depends on intensity (heteroscedastic). The `trend=TRUE` option models this intensity-variance relationship, giving more accurate moderated statistics.

**Why `robust=TRUE`**: Protects against outlier proteins that could distort the prior variance estimate (Phipson et al., 2016).

**Reference**: Ritchie ME et al. (2015) *Nucleic Acids Res* 43(7):e47

---

## Step 5: Functional Annotation

**Script**: `functional_analysis.py`, `fetch_uniprot_annotations.py`

### Layer 1: Official database annotation (UniProt)

Protein sequences are annotated by mapping NCBI RefSeq WP_ accessions to UniProt entries via the UniProt REST API (The UniProt Consortium, 2023). This provides standardized, database-sourced annotations:
- **GO terms** (Gene Ontology) — molecular function, biological process, cellular component
- **EC numbers** — Enzyme Commission classification
- **Pfam domains** — protein family/domain assignments
- **KEGG** — metabolic pathway cross-references

**Output**: `results/uniprot_annotations.tsv`

### Layer 2: Lignin-specific enzyme identification (keyword + EC number)

Proteins are classified into lignin degradation-related enzyme categories using two complementary approaches: (1) curated keyword dictionaries matched against NCBI RefSeq protein descriptions, and (2) UniProt-sourced EC number matching against known lignin-associated enzyme classes (e.g., EC 1.11.1.19 for DyP, EC 1.13.11.3 for protocatechuate 3,4-dioxygenase, EC 1.10.3.2 for laccase). A protein is classified if it matches either layer. The `annotation_source` column records which method(s) contributed to the classification. The 10 categories follow the canonical bacterial lignin degradation pathway framework:

| Category | Pathway role | Literature basis |
|----------|-------------|-----------------|
| DyP-type peroxidase | Extracellular lignin oxidation | Bugg et al. (2011) *Nat Prod Rep*; de Gonzalo et al. (2016) |
| Laccase/MCO | Extracellular radical-mediated depolymerization | Bugg et al. (2011) *Curr Opin Biotechnol* |
| Ring-cleavage dioxygenase | Aromatic ring fission (protocatechuate, catechol, gentisate pathways) | Masai et al. (2007); Kamimura et al. (2017) |
| Aromatic monooxygenase/P450 | Aromatic ring hydroxylation | de Gonzalo et al. (2016) |
| Vanillate O-demethylase | Guaiacyl unit demethylation (LigM) | Masai et al. (2007); Kamimura et al. (2017) |
| Aromatic aldehyde dehydrogenase | Vanillin → vanillate (LigV) | Masai et al. (2007) |
| CoA ligase/thioester | Lower catabolic pathway (feruloyl-CoA, 4-coumarate-CoA) | Kamimura et al. (2017) |
| Feruloyl esterase | Lignin-carbohydrate complex cleavage | Kamimura et al. (2017) |
| GST/beta-etherase | Beta-aryl ether bond cleavage (LigD/E/F/G) | Masai et al. (2007); de Gonzalo et al. (2016) |
| Aromatic transporter | Uptake of lignin-derived aromatics | Kamimura et al. (2017) |

**False positive exclusions**: Oxidative-stress peroxidases (thiol peroxidase, catalase-peroxidase, AhpC), non-aromatic aldehyde dehydrogenases (semialdehyde, formaldehyde), and non-lignin monooxygenases (LPMO, antibiotic biosynthesis monooxygenase) are explicitly excluded.

**Key references**:
- Bugg TDH et al. (2011) *Nat Prod Rep* 28:1883 — pathway framework
- de Gonzalo G et al. (2016) *J Biotechnol* 236:110 — bacterial enzyme classification
- Masai E et al. (2007) *Biosci Biotechnol Biochem* 71:1 — SYK-6 enzymology
- Kamimura N et al. (2017) *Environ Microbiol Rep* 9:679 — aromatic catabolic pathways

### GO term enrichment analysis (primary)

Over-representation of GO terms among up-regulated and down-regulated proteins was tested using Fisher's exact test (one-sided, greater) with Benjamini-Hochberg FDR correction. Each GO term annotated to ≥3 proteins was tested. GO term names and namespaces were obtained from the Gene Ontology OBO file (Ashburner et al., 2000; Gene Ontology Consortium, 2023).

**Output**: `results/go_enrichment.tsv` (all tested GO terms with p-values and fold enrichment)

### Supplementary keyword-based classification

As an exploratory overview, proteins were additionally classified into 24 broad functional categories (e.g., "Ribosomal protein", "Central carbon metabolism") by regex matching against NCBI RefSeq protein descriptions. The grouping is inspired by COG functional classes (Galperin et al., 2021) but represents a **custom, heuristic classification** — not a formal COG assignment. This is provided as supplementary information only.

**Output**: `results/functional_annotation.tsv` (includes `functional_category` column), `results/functional_enrichment.tsv` (keyword category Fisher test)

---

## Step 6: EM Strain Deconvolution

**Script**: `em_strain_deconvolution.py`

- **Purpose**: Redistribute shared peptide intensities to individual strains using an Expectation-Maximization (EM) algorithm
- **Method basis**:
  - Shared peptide redistribution follows the EM framework of ProteinProphet (Nesvizhskii et al., 2003)
  - Community biomass estimation via peptide intensity summation follows Kleiner et al. (2017)
  - EM for metaproteomics taxonomic deconvolution as in MiCId (Alves et al., 2018)
- **Algorithm**:
  1. **Initialize**: Strain abundance from unique peptide intensity sums + pseudocount (1.0)
  2. **E-step**: Assign shared peptide probability to each strain proportional to current abundance estimate
  3. **M-step**: Update strain abundance by summing assigned intensities (unique + weighted shared)
  4. **Converge**: Repeat until relative change < 1e-6 or max 100 iterations
- **Output**:
  - `results/strain_abundance_EM.tsv` — absolute peptide intensity per strain
  - `results/strain_relative_abundance_EM.tsv` — relative abundance (%) per strain per sample
  - `results/strain_level_DE_EM.tsv` — strain-level differential testing

**Note**: This approach is based on established methods, not an original algorithm. It adapts the ProteinProphet EM framework for our specific 11-strain consortium context.

**References**:
- Nesvizhskii AI et al. (2003) *Anal Chem* 75:4646–4658 (ProteinProphet EM)
- Kleiner M et al. (2017) *Nat Commun* 8:1558 (biomass estimation)
- Dempster AP et al. (1977) *J R Stat Soc B* 39:1–38 (general EM algorithm)

---

## Step 7: Publication Figures

**Script**: `publication_figures.py`

Generates publication-ready PDF figures with accompanying Excel source data:

| Figure | Description |
|--------|-------------|
| Fig1 | Volcano plot (all tested proteins) |
| Fig2 | PCA (sample clustering) |
| Fig3 | Top DE proteins heatmap |
| Fig4 | Lignin enzyme heatmap (if Pfam data available) |
| Fig5 | Community composition (stacked bar) |
| Fig6 | Strain contribution to DE proteins |
| Fig7 | Community composition pie charts (M9 vs lignin) |
| SFig1 | Imputation QC |
| SFig2 | Strain-resolved heatmap |
| SFig3 | EM vs unique-peptide comparison |
| SFig4 | GO term enrichment dot plot |

---

## Visualization Walkthrough

**Script**: `analysis_walkthrough.py`

Generates a 6-page PDF (`results/figures/analysis_walkthrough.pdf`) showing data at every processing stage:

1. **Raw data**: Density plots, missing values, sample correlations
2. **VSN normalization**: Before/after density curves, QQ plot, boxplot comparison
3. **Imputation**: Observed vs imputed distributions, per-sample densities, correlation impact
4. **Differential expression**: Volcano, p-value histogram, FC distribution, category breakdown
5. **Community composition**: Pie charts, stacked bars, condition comparison
6. **Method summary table**: Pipeline overview with parameters and references

---

## Running the Full Pipeline

```bash
# Set environment (if not using default paths)
export BLISG_WORKDIR="/path/to/your/workdir"

# Run all steps in order
python downstream_analysis.py       # Steps 1-4: QC, VSN, imputation, limma DE
python functional_analysis.py       # Step 5: Functional annotation
python improved_heatmap_analysis.py # Additional heatmap analyses
python em_strain_deconvolution.py   # Step 6: EM strain deconvolution
python publication_figures.py       # Step 7: Publication figures
python analysis_walkthrough.py      # Visualization walkthrough

# Or use the convenience script:
bash rerun_downstream_newtag.sh
```

---

## Key Files

| File | Description |
|------|-------------|
| `results/vsn_normalized.tsv` | VSN-normalized intensity matrix |
| `results/differential_analysis.tsv` | Full DE results (all tested proteins) |
| `results/differential_significant.tsv` | Significant DE proteins only |
| `results/functional_annotation.tsv` | Functional category assignments |
| `results/uniprot_annotations.tsv` | UniProt annotations (GO, EC, Pfam, KEGG) |
| `results/go_enrichment.tsv` | GO term enrichment results (primary) |
| `results/lignin_enzymes.tsv` | Lignin-related enzyme candidates |
| `results/strain_relative_abundance_EM.tsv` | EM-derived strain composition (%) |
| `results/publication/*.pdf` | Publication-ready figures |
| `results/publication/*.xlsx` | Excel source data for each figure |
| `results/figures/analysis_walkthrough.pdf` | Step-by-step pipeline visualization |
