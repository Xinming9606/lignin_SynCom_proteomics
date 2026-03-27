#!/bin/bash
#=============================================================================
# DIA-NN Analysis Script for 11-Strain Lignin Degradation Consortium
#
# Usage: bash run_diann.sh
# For cluster submission: sbatch run_diann.sh (uncomment SBATCH lines below)
#
# Notes:
# 1. DIA-NN 2.2.0 library-free mode performs two-pass search automatically
# 2. timsTOF .d files are auto-detected as dia-PASEF data
# 3. Runtime depends on CPU cores; 8 samples + 49k proteins typically takes minutes to hours
#=============================================================================

##SBATCH --job-name=diann_lignin
##SBATCH --cpus-per-task=16
##SBATCH --mem=64G
##SBATCH --time=24:00:00
##SBATCH --output=diann_%j.log

set -euo pipefail

# ===== Path configuration (modify to your actual paths) =====
WORKDIR="${BLISG_WORKDIR:-$(cd "$(dirname "$0")" && pwd)}"
DIANN="${BLISG_DIANN:-diann-linux}"
FASTA="${WORKDIR}/combined_11strains.fasta"
RAWDIR="${WORKDIR}/20260130_MOL0308_DUXX_IBL_lingin_degreadation-Qing"
OUTDIR="${WORKDIR}/diann_output"
THREADS="${BLISG_THREADS:-16}"

# ===== Shared library paths (adjust for your environment) =====
# Required: libtimsdata.so (Bruker), libtorch*.so (DIA-NN), libstdc++ >= GLIBCXX_3.4.30
# export LD_LIBRARY_PATH=/path/to/libs:${LD_LIBRARY_PATH:-}

# ===== Create output directory =====
mkdir -p "${OUTDIR}"

echo "============================================"
echo "DIA-NN Analysis Pipeline"
echo "Start time: $(date)"
echo "Working directory: ${WORKDIR}"
echo "FASTA: ${FASTA}"
echo "Output: ${OUTDIR}"
echo "Threads: ${THREADS}"
echo "============================================"

# ===== Verify input files =====
echo "[CHECK] Verifying input files..."
PROTEIN_COUNT=$(grep -c "^>" "${FASTA}")
echo "  FASTA database: ${PROTEIN_COUNT} protein entries"

SAMPLE_COUNT=0
for d in "${RAWDIR}"/*.d; do
    if [ -d "$d" ]; then
        echo "  Raw data: $(basename $d)"
        SAMPLE_COUNT=$((SAMPLE_COUNT + 1))
    fi
done
echo "  Total samples: ${SAMPLE_COUNT}"

if [ ${SAMPLE_COUNT} -ne 8 ]; then
    echo "[WARNING] Expected 8 samples, found ${SAMPLE_COUNT}"
fi

# ===== Run DIA-NN =====
echo ""
echo "[RUNNING] DIA-NN library-free analysis..."
echo "  Mode: Library-free (in silico predicted library + two-pass search)"
echo "  MBR: Enabled (--reanalyse)"
echo ""

${DIANN} \
  --f "${RAWDIR}/12833_MOL0308_S001_Q1.d" \
  --f "${RAWDIR}/12834_MOL0308_S002_Q5.d" \
  --f "${RAWDIR}/12835_MOL0308_S003_Q3.d" \
  --f "${RAWDIR}/12836_MOL0308_S004_Q8.d" \
  --f "${RAWDIR}/12837_MOL0308_S005_Q2.d" \
  --f "${RAWDIR}/12838_MOL0308_S006_Q6.d" \
  --f "${RAWDIR}/12839_MOL0308_S007_Q4.d" \
  --f "${RAWDIR}/12840_MOL0308_S008_Q7.d" \
  --fasta "${FASTA}" \
  --fasta-search \
  --lib "" \
  --predictor \
  --threads ${THREADS} \
  --verbose 1 \
  --out "${OUTDIR}/report.tsv" \
  --out-lib "${OUTDIR}/spectral_lib.tsv" \
  --gen-spec-lib \
  --qvalue 0.01 \
  --matrices \
  --reanalyse \
  --smart-profiling \
  --unimod4 \
  --met-excision \
  --cut "K*,R*" \
  --missed-cleavages 1 \
  --min-pep-len 7 \
  --max-pep-len 30 \
  --min-pr-charge 2 \
  --max-pr-charge 4 \
  --min-pr-mz 300 \
  --max-pr-mz 1800 \
  --min-fr-mz 200 \
  --max-fr-mz 1800 \
  2>&1 | tee "${OUTDIR}/diann_run.log"

echo ""
echo "[DONE] DIA-NN analysis completed at $(date)"
echo "Output files in: ${OUTDIR}/"
echo ""
echo "Key output files:"
echo "  report.tsv           - Main results (all PSMs/precursors)"
echo "  report.pg_matrix.tsv - Protein group quantification matrix"
echo "  report.pr_matrix.tsv - Precursor quantification matrix"
echo "  spectral_lib.tsv     - Generated spectral library"
echo "  report.stats.tsv     - Run statistics"
echo ""
echo "Next step: Run downstream analysis with:"
echo "  python3 downstream_analysis.py"
