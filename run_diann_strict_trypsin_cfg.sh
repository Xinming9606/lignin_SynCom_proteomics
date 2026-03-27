#!/usr/bin/env bash
set -euo pipefail

WORKDIR="${WORKDIR:-$(cd "$(dirname "$0")" && pwd)}"
TAG="${TAG:-20260226_trypsin_strict}"
DIANN_BIN="${DIANN_BIN:-$WORKDIR/diann-linux}"
RAWDIR="${RAWDIR:-$WORKDIR/20260130_MOL0308_DUXX_IBL_lingin_degreadation-Qing}"
FASTA="${FASTA:-$WORKDIR/combined_11strains.fasta}"
THREADS="${THREADS:-64}"

DIANN_OUT="${DIANN_OUT:-$WORKDIR/diann_output_${TAG}}"
TMPDIR_DIANN="$DIANN_OUT/temp"
CFG="$DIANN_OUT/diann_run_cfg_${TAG}.txt"

mkdir -p "$DIANN_OUT" "$TMPDIR_DIANN"

cat > "$CFG" <<CFG
--f $RAWDIR/12833_MOL0308_S001_Q1.d
--f $RAWDIR/12834_MOL0308_S002_Q5.d
--f $RAWDIR/12835_MOL0308_S003_Q3.d
--f $RAWDIR/12836_MOL0308_S004_Q8.d
--f $RAWDIR/12837_MOL0308_S005_Q2.d
--f $RAWDIR/12838_MOL0308_S006_Q6.d
--f $RAWDIR/12839_MOL0308_S007_Q4.d
--f $RAWDIR/12840_MOL0308_S008_Q7.d
--fasta $FASTA
--out $DIANN_OUT/report.tsv
--temp $TMPDIR_DIANN
--out-lib $DIANN_OUT/spectral_lib.tsv
--threads $THREADS
--verbose 1
--qvalue 0.01
--fasta-search
--lib ""
--predictor
--gen-spec-lib
--matrices
--reanalyse
--smart-profiling
--unimod4
--met-excision
--cut K*,R*
--missed-cleavages 1
--min-pep-len 7
--max-pep-len 30
--min-pr-charge 2
--max-pr-charge 4
--min-pr-mz 300
--max-pr-mz 1800
--min-fr-mz 200
--max-fr-mz 1800
CFG

echo "[INFO] Config written: $CFG"
echo "[INFO] Output dir: $DIANN_OUT"

if ! "$DIANN_BIN" --help >/dev/null 2>&1; then
  echo "[ERROR] DIA-NN binary is not executable on this host: $DIANN_BIN"
  echo "[HINT] This script must run on a Linux host with compatible DIA-NN binary."
  exit 2
fi

"$DIANN_BIN" --cfg "$CFG" 2>&1 | tee "$DIANN_OUT/diann_run.log"

echo "[DONE] DIA-NN completed. Output in: $DIANN_OUT"
