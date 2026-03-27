# Metaproteomics Analysis of an 11-Strain Bacterial Lignin Degradation Consortium

Quantitative metaproteomics pipeline for studying protein expression in an 11-strain *Bacillus*/*Lysinibacillus*/*Paenibacillus* consortium under lignin and control (M9) conditions using DIA-MS (timsTOF Pro).

## Data Availability

- **Raw mass spectrometry data**: Deposited at the ProteomeXchange Consortium via the PRIDE partner repository with dataset identifier **PXDxxxxxx** (update after submission).
  - Includes: Bruker timsTOF .d files (8 samples), combined FASTA database, DIA-NN search output
- **Analysis code**: This repository

To reproduce the analysis, download the DIA-NN output files from PRIDE and place them in a `diann_output/` directory alongside these scripts (see [Reproducing the Analysis](#reproducing-the-analysis) below).

## Experimental Design

- **Samples**: 8 total (4 M9 control + 4 M9+lignin), biological replicates
- **Strains**: 11 bacterial strains (S01-S11)
- **Acquisition**: DIA-PASEF on Bruker timsTOF Pro
- **Search**: DIA-NN 2.2.0, library-free mode, Trypsin/P (`--cut K*,R*`), 1% FDR
- **Database**: 49,563 proteins (11 strain proteomes from NCBI RefSeq + 175 cRAP contaminants)

## Pipeline Overview

| Step | Script | Description |
|------|--------|-------------|
| 0 | `run_diann.sh` | DIA-NN search (library-free, DIA-PASEF) |
| 1 | `downstream_analysis.py` | QC, VSN normalization, limma DE analysis, strain attribution |
| 2 | `functional_analysis.py` | UniProt annotation + lignin enzyme identification + GO enrichment |
| 3 | `improved_heatmap_analysis.py` | Perseus-style imputation, advanced heatmaps |
| 4 | `em_strain_deconvolution.py` | EM algorithm for shared peptide strain deconvolution |
| 5 | `pfam_lignin_validation.py` | Pfam domain validation (optional, requires hmmscan) |
| 6 | `publication_figures.py` | Publication-ready figures with Excel source data |

Utility scripts: `fdr_utils.py` (BH-FDR correction), `build_report_from_pr_matrix.py` (report reconstruction), `fetch_uniprot_annotations.py` (UniProt API batch retrieval), `analysis_walkthrough.py` (pipeline visualization).

See [ANALYSIS_GUIDE.md](ANALYSIS_GUIDE.md) for detailed documentation of each processing step.

## Reproducing the Analysis

### Prerequisites

```bash
# Python 3.9+
pip install -r requirements.txt

# R 4.x with Bioconductor packages (required for VSN normalization and limma DE)
Rscript -e 'if (!require("BiocManager")) install.packages("BiocManager"); BiocManager::install(c("limma", "vsn"))'

# Optional: HMMER for Pfam validation
# brew install hmmer  (macOS)
# apt install hmmer    (Linux)
```

### Input Data

Download from PRIDE (PXDxxxxxx) and place in the working directory:

```
your_working_directory/
├── diann_output/
│   ├── report.tsv              # DIA-NN main report
│   ├── report.pg_matrix.tsv    # Protein group quantification matrix
│   └── report.parquet          # (optional, faster loading)
├── combined_11strains.fasta    # Protein sequence database
├── *.py                        # Analysis scripts (this repo)
└── *.sh                        # Shell scripts (this repo)
```

### Run

```bash
# Full pipeline (Steps 1-6, produces all results and publication figures)
bash rerun_downstream_newtag.sh

# Or run individual steps:
python3 downstream_analysis.py           # Step 1
python3 functional_analysis.py           # Step 2
python3 improved_heatmap_analysis.py     # Step 3
python3 em_strain_deconvolution.py       # Step 4
python3 pfam_lignin_validation.py        # Step 5 (optional)
python3 publication_figures.py           # Step 6
```

### Environment Variables (optional)

All scripts auto-detect paths relative to the script directory. Override with:

```bash
export BLISG_WORKDIR=/path/to/working/dir
export BLISG_DIANN_DIR=/path/to/diann_output
export BLISG_RESULTS_DIR=/path/to/results
export BLISG_FASTA=/path/to/combined_11strains.fasta
```

## Output

Running the pipeline produces:

```
results/
├── *.tsv                       # Intermediate analysis tables
│   ├── differential_analysis.tsv
│   ├── functional_annotation.tsv
│   ├── lignin_enzymes.tsv
│   ├── strain_abundance_EM.tsv
│   └── ...
├── figures/                    # Exploratory QC figures
│   ├── volcano_plot.pdf
│   ├── pca_samples.pdf
│   └── ...
└── publication/                # Publication-ready figures + source data
    ├── Fig1_volcano.pdf + .xlsx
    ├── Fig2_PCA.pdf + .xlsx
    ├── Fig3_heatmap_top50_DE.pdf + .xlsx
    ├── Fig4_lignin_enzymes.pdf + .xlsx
    ├── Fig5_community_composition.pdf + .xlsx
    ├── Fig6_strain_contribution.pdf + .xlsx
    ├── Fig7_community_pie.pdf + .xlsx
    ├── SFig1_imputation_QC.pdf + .xlsx
    ├── SFig2_heatmap_strain_resolved.pdf + .xlsx
    ├── SFig3_EM_vs_unique.pdf + .xlsx
    └── SFig4_GO_enrichment.pdf + .xlsx
```

Pre-generated publication figures and source data are included in `results/publication/` for reference.

## Key Methods

- **Normalization**: Variance Stabilizing Normalization (vsn; Huber et al., 2002)
- **Missing value imputation**: Perseus-style N(mu-1.8*sigma, 0.3*sigma) on VSN-normalized data (Tyanova et al., 2016)
- **Differential expression**: limma with `eBayes(trend=TRUE, robust=TRUE)` (Ritchie et al., 2015)
- **Significance**: |log2FC| > 1 and BH-adjusted p-value < 0.05
- **Functional annotation**: UniProt (GO/EC/Pfam/KEGG) + lignin enzyme keyword classification
- **Strain deconvolution**: EM-based shared peptide redistribution (Kleiner et al., 2017)

## References

- Demichev V et al. (2020) DIA-NN: neural networks and interference correction enable deep proteome coverage in high throughput. *Nat Methods* 17:41-44
- Ritchie ME et al. (2015) limma powers differential expression analyses. *Nucleic Acids Res* 43(7):e47
- Huber W et al. (2002) Variance stabilization applied to microarray data calibration. *Bioinformatics* 18(S1):S96-S104
- Tyanova S et al. (2016) The Perseus computational platform for comprehensive analysis of (prote)omics data. *Nat Methods* 13:731-740
- Kleiner M et al. (2017) Assessing species biomass contributions in microbial communities via metaproteomics. *Nat Commun* 8:1558

## Acknowledgments

Code development was assisted by Claude (Anthropic).

## License

MIT License. See [LICENSE](LICENSE).
