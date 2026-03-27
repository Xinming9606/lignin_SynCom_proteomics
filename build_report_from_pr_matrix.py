#!/usr/bin/env python3
"""Reconstruct a DIA-NN-like long-format report.tsv from report.pr_matrix.tsv."""

import os
import re
import sys
import pandas as pd


def main():
    if len(sys.argv) != 3:
        print("Usage: build_report_from_pr_matrix.py <report.pr_matrix.tsv> <report.tsv>")
        sys.exit(1)

    pr_matrix_path, out_report_path = sys.argv[1], sys.argv[2]
    if not os.path.exists(pr_matrix_path):
        print(f"[ERROR] Input file not found: {pr_matrix_path}")
        sys.exit(1)

    print(f"[LOAD] {pr_matrix_path}")
    df = pd.read_csv(pr_matrix_path, sep='\t', low_memory=False)

    # DIA-NN sample columns are run paths ending with .d
    run_cols = [c for c in df.columns if re.search(r"\.d$", str(c))]
    if not run_cols:
        print("[ERROR] No run columns (*.d) found in pr_matrix file")
        sys.exit(1)

    id_cols = [
        c for c in [
            'Protein.Group', 'Protein.Ids', 'Protein.Names', 'Genes', 'First.Protein.Description',
            'Proteotypic', 'Stripped.Sequence', 'Modified.Sequence', 'Precursor.Charge', 'Precursor.Id'
        ] if c in df.columns
    ]

    print(f"[INFO] ID columns: {len(id_cols)}, run columns: {len(run_cols)}")

    long_df = df[id_cols + run_cols].melt(
        id_vars=id_cols,
        value_vars=run_cols,
        var_name='Run',
        value_name='Precursor.Quantity'
    )

    # Keep quantified entries only
    long_df['Precursor.Quantity'] = pd.to_numeric(long_df['Precursor.Quantity'], errors='coerce')
    long_df = long_df[long_df['Precursor.Quantity'].notna() & (long_df['Precursor.Quantity'] > 0)].copy()

    # Add columns expected by downstream loader/filter
    long_df['File.Name'] = long_df['Run']
    long_df['Q.Value'] = 0.0
    long_df['PG.Q.Value'] = 0.0

    os.makedirs(os.path.dirname(out_report_path), exist_ok=True)
    long_df.to_csv(out_report_path, sep='\t', index=False)

    print(f"[DONE] Reconstructed report: {out_report_path}")
    print(f"       Rows: {len(long_df):,}; Columns: {len(long_df.columns)}")


if __name__ == '__main__':
    main()
