#!/usr/bin/env bash
set -euo pipefail

WORKDIR="${WORKDIR:-$(cd "$(dirname "$0")" && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DIANN_DIR="${DIANN_DIR:-$WORKDIR/diann_output}"
RESULTS_DIR="${RESULTS_DIR:-$WORKDIR/results}"
FIG_DIR="$RESULTS_DIR/figures"
PUB_DIR="$RESULTS_DIR/publication"

export BLISG_WORKDIR="$WORKDIR"
export BLISG_DIANN_DIR="$DIANN_DIR"
export BLISG_RESULTS_DIR="$RESULTS_DIR"
export BLISG_FIG_DIR="$FIG_DIR"
export BLISG_PUBDIR="$PUB_DIR"
export BLISG_FASTA="${BLISG_FASTA:-$WORKDIR/combined_11strains.fasta}"

# Avoid matplotlib cache permission issues in restricted env
export MPLCONFIGDIR="$WORKDIR/.mplcache"
mkdir -p "$MPLCONFIGDIR" "$RESULTS_DIR" "$FIG_DIR" "$PUB_DIR"

run_py() {
  local script="$1"
  echo ""
  echo "========================================"
  echo "[RUN] $script"
  echo "========================================"
  "$PYTHON_BIN" "$WORKDIR/$script"
}

# Check DIA-NN output exists
if [[ ! -f "$DIANN_DIR/report.parquet" && ! -f "$DIANN_DIR/report.tsv" && ! -f "$DIANN_DIR/report.pr_matrix.tsv" ]]; then
  echo "[ERROR] DIA-NN report not found in $DIANN_DIR"
  exit 1
fi

if [[ ! -f "$DIANN_DIR/report.tsv" ]]; then
  if [[ -f "$DIANN_DIR/report.pr_matrix.tsv" ]]; then
    echo "[INFO] report.tsv missing; reconstructing from report.pr_matrix.tsv"
    "$PYTHON_BIN" "$WORKDIR/build_report_from_pr_matrix.py" \
      "$DIANN_DIR/report.pr_matrix.tsv" \
      "$DIANN_DIR/report.tsv"
  else
    echo "[ERROR] report.tsv missing and report.pr_matrix.tsv not available"
    exit 1
  fi
fi

# Core pipeline
run_py downstream_analysis.py          # Step 1: QC + VSN + limma DE
run_py functional_analysis.py          # Step 2: Functional annotation
run_py improved_heatmap_analysis.py    # Step 3: Perseus-style heatmaps
run_py em_strain_deconvolution.py      # Step 4: EM strain deconvolution

# Optional: Pfam domain validation (requires hmmscan + Pfam-A.hmm)
HMMSCAN_BIN="${BLISG_HMMSCAN:-hmmscan}"
PFAM_DB="${BLISG_PFAM_HMM:-}"
if command -v "$HMMSCAN_BIN" &>/dev/null && [[ -n "$PFAM_DB" && -f "$PFAM_DB" ]]; then
  run_py pfam_lignin_validation.py     # Step 5: Pfam validation
else
  echo ""
  echo "[SKIP] pfam_lignin_validation.py (hmmscan or Pfam DB not found)"
fi

# Publication figures (always run — handles missing Pfam gracefully)
run_py publication_figures.py          # Step 6: Publication figures + Excel

echo ""
echo "========================================"
echo "[DONE] Pipeline complete"
echo "  Results: $RESULTS_DIR"
echo "  Figures: $FIG_DIR"
echo "  Publication: $PUB_DIR"
echo "========================================"
