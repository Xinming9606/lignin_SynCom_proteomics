#!/usr/bin/env python3
"""
Pfam Domain-Based Lignin Enzyme Validation v1.0
================================================
Validate functional domains of lignin-degrading enzymes using HMMER + Pfam database,
replacing pure keyword-matching annotation methods.

Workflow:
1. Extract candidate protein sequences from combined_11strains.fasta
2. Search the Pfam-A.hmm database using hmmscan
3. Verify presence of lignin degradation-related Pfam domains
4. Generate enhanced lignin enzyme annotations with domain-level evidence

Usage:
  python3 pfam_lignin_validation.py
"""

import os
import sys
import re
import subprocess
import pandas as pd
from pathlib import Path

# ==========================================================================
# Path configuration
# ==========================================================================
DEFAULT_WORKDIR = os.path.dirname(os.path.abspath(__file__))
WORKDIR = os.environ.get("BLISG_WORKDIR", DEFAULT_WORKDIR)
RESULTS_DIR = os.environ.get("BLISG_RESULTS_DIR", os.path.join(WORKDIR, "results"))
FASTA_FILE = os.environ.get("BLISG_FASTA", os.path.join(WORKDIR, "combined_11strains.fasta"))
LIGNIN_ENZYMES_TSV = os.path.join(RESULTS_DIR, "lignin_enzymes.tsv")

# HMMER and Pfam
HMMSCAN = os.environ.get("BLISG_HMMSCAN", "hmmscan")
PFAM_HMM = os.environ.get("BLISG_PFAM_HMM", "")

# Output files
QUERY_FASTA = os.path.join(WORKDIR, "temp_lignin_candidates.fasta")
HMMSCAN_OUT = os.path.join(WORKDIR, "hmmscan_lignin_results.txt")
HMMSCAN_DOMTBL = os.path.join(WORKDIR, "hmmscan_lignin_domtbl.txt")
ENHANCED_LIGNIN_TSV = os.path.join(RESULTS_DIR, "lignin_enzymes_pfam_validated.tsv")

# ==========================================================================
# Lignin degradation-related Pfam domain definitions
# Based on literature review and Pfam annotations
# ==========================================================================
# Key: Pfam short name (as appears in hmmscan output), Value: annotation info
# Based on actual hmmscan output format
LIGNIN_PFAM_DOMAINS = {
    # Dioxygenase-related - Glyoxalase family includes extradiol dioxygenases
    "Glyoxalase": {"category": "Ring-cleavage dioxygenase",
                   "desc": "Glyoxalase/Bleomycin resistance/extradiol dioxygenase superfamily - includes catechol/protocatechuate ring-cleaving enzymes"},
    "Glyoxalase_4": {"category": "Ring-cleavage dioxygenase",
                     "desc": "Glyoxalase/extradiol dioxygenase variant"},
    "Dioxygenase_C": {"category": "Ring-cleavage dioxygenase",
                      "desc": "Dioxygenase C-terminal domain"},

    # Aldehyde dehydrogenase
    "Aldedh": {"category": "Aldehyde dehydrogenase",
               "desc": "Aldehyde dehydrogenase family - includes aromatic aldehyde oxidation enzymes"},

    # Cytochrome P450
    "p450": {"category": "Cytochrome P450",
             "desc": "Cytochrome P450 monooxygenase - aromatic compound hydroxylation"},

    # Monooxygenase-related
    "ABM": {"category": "Aromatic monooxygenase",
            "desc": "Antibiotic biosynthesis monooxygenase (ABM) - quinol monooxygenase family"},
    "FAD_binding_1": {"category": "FAD-dependent monooxygenase",
                      "desc": "FAD binding domain - often associated with monooxygenases"},
    "FAD_binding_3": {"category": "FAD-dependent monooxygenase",
                      "desc": "FAD binding domain in monooxygenases"},

    # Esterase/hydrolase
    "AXE1": {"category": "Acetylxylan esterase",
             "desc": "Acetyl xylan esterase - hemicellulose deacetylation (facilitates lignin exposure)"},
    "Abhydrolase_1": {"category": "Alpha/beta hydrolase",
                      "desc": "Alpha/beta hydrolase fold - includes various esterases"},
    "Hydrolase_4": {"category": "Serine hydrolase",
                    "desc": "Serine aminopeptidase/hydrolase family"},
    "DLH": {"category": "Dienelactone hydrolase",
            "desc": "Dienelactone hydrolase - aromatic compound catabolism"},

    # Alcohol dehydrogenase (related but less specific)
    "ADH_N": {"category": "Alcohol dehydrogenase",
              "desc": "Alcohol dehydrogenase N-terminal domain"},
    "ADH_zinc_N": {"category": "Alcohol dehydrogenase",
                   "desc": "Zinc-binding dehydrogenase domain"},

    # Auxiliary domains
    "Flavodoxin_1": {"category": "Electron carrier",
                     "desc": "Flavodoxin - electron transfer in redox reactions"},
    "NAD_binding_1": {"category": "NAD-binding",
                      "desc": "Oxidoreductase NAD-binding domain"},
}

# Non-lignin degradation-related domains (used for excluding false positives)
EXCLUDE_PFAM_DOMAINS = {
    "PF01746": {"name": "tRNA_synt_1e", "reason": "tRNA synthetase, not lignin metabolism"},
    "PF00127": {"name": "Copper-bind", "reason": "Generic copper binding, too broad"},
}


def load_fasta_sequences(fasta_file):
    """Load protein sequences from a FASTA file."""
    sequences = {}
    current_id = None
    current_seq = []

    with open(fasta_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_id:
                    sequences[current_id] = ''.join(current_seq)
                # Parse header: >S01|WP_xxx description
                header = line[1:]
                current_id = header.split()[0]  # S01|WP_xxx
                current_seq = []
            else:
                current_seq.append(line)
        if current_id:
            sequences[current_id] = ''.join(current_seq)

    return sequences


def extract_candidate_sequences(lignin_tsv, all_sequences, output_fasta):
    """Extract sequences of lignin enzyme candidate proteins."""
    df = pd.read_csv(lignin_tsv, sep='\t')

    extracted_ids = []
    with open(output_fasta, 'w') as f:
        for _, row in df.iterrows():
            pg = str(row['protein_group'])
            # Handle protein groups with multiple IDs (;-separated)
            for prot_id in pg.split(';'):
                prot_id = prot_id.strip()
                if prot_id in all_sequences:
                    f.write(f">{prot_id}\n")
                    f.write(f"{all_sequences[prot_id]}\n")
                    extracted_ids.append(prot_id)

    print(f"  Extracted {len(extracted_ids)} protein sequences for Pfam validation")
    return extracted_ids


def run_hmmscan(query_fasta, hmm_db, output_txt, domtbl_output, cpus=8):
    """Run HMMER hmmscan to search for Pfam domains."""
    cmd = [
        HMMSCAN,
        "--cpu", str(cpus),
        "-E", "1e-5",           # E-value threshold
        "--domE", "1e-3",       # Domain E-value threshold
        "--noali",              # Don't output alignments
        "--domtblout", domtbl_output,  # Domain table output
        "-o", output_txt,       # Main output
        hmm_db,
        query_fasta
    ]

    print(f"\n[HMMSCAN] Running Pfam domain search...")
    print(f"  Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            print(f"  [ERROR] hmmscan failed: {result.stderr}")
            return False
        print(f"  hmmscan completed successfully")
        return True
    except subprocess.TimeoutExpired:
        print(f"  [ERROR] hmmscan timed out after 1 hour")
        return False
    except Exception as e:
        print(f"  [ERROR] hmmscan error: {e}")
        return False


def parse_hmmscan_domtbl(domtbl_file):
    """Parse hmmscan domain table (domtbl) output."""
    domains = {}  # protein_id -> list of domain hits

    with open(domtbl_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) < 23:
                continue

            pfam_name = parts[0]        # Pfam short name (e.g., Aldedh, Glyoxalase)
            pfam_acc_full = parts[1]    # Pfam accession with version (e.g., PF00171.25)
            pfam_acc = pfam_acc_full.split('.')[0]  # PF00171
            query_name = parts[3]       # Protein ID (e.g., S11|WP_xxx)
            evalue = float(parts[6])    # Full sequence E-value
            score = float(parts[7])     # Full sequence score
            dom_evalue = float(parts[12])  # Domain E-value
            dom_score = float(parts[13])   # Domain score

            if query_name not in domains:
                domains[query_name] = []

            domains[query_name].append({
                'pfam_acc': pfam_acc,
                'pfam_name': pfam_name,
                'evalue': evalue,
                'score': score,
                'dom_evalue': dom_evalue,
                'dom_score': dom_score
            })

    return domains


def validate_and_annotate(lignin_tsv, pfam_domains):
    """Integrate keyword-based annotation with Pfam domain validation."""
    df = pd.read_csv(lignin_tsv, sep='\t')

    # Add new columns
    df['pfam_domains'] = ''
    df['pfam_categories'] = ''
    df['pfam_validated'] = False
    df['validation_confidence'] = ''

    for idx, row in df.iterrows():
        pg = str(row['protein_group'])
        prot_ids = [p.strip() for p in pg.split(';')]

        all_domains = []
        all_categories = set()

        for prot_id in prot_ids:
            if prot_id in pfam_domains:
                for hit in pfam_domains[prot_id]:
                    pfam_name = hit['pfam_name']  # Use short name (e.g., "Aldedh")
                    pfam_acc = hit['pfam_acc']    # Keep accession for output
                    if pfam_name in LIGNIN_PFAM_DOMAINS:
                        dom_info = LIGNIN_PFAM_DOMAINS[pfam_name]
                        all_domains.append(f"{pfam_name}({pfam_acc}, E={hit['evalue']:.1e})")
                        all_categories.add(dom_info['category'])

        if all_domains:
            df.at[idx, 'pfam_domains'] = '; '.join(all_domains)
            df.at[idx, 'pfam_categories'] = '; '.join(sorted(all_categories))
            df.at[idx, 'pfam_validated'] = True

            # Confidence based on number of matching domains and categories
            if len(all_domains) >= 2:
                df.at[idx, 'validation_confidence'] = 'High'
            elif len(all_domains) == 1:
                df.at[idx, 'validation_confidence'] = 'Medium'
        else:
            df.at[idx, 'validation_confidence'] = 'Low (keyword only)'

    return df


def generate_summary(df):
    """Generate validation summary."""
    print("\n" + "=" * 60)
    print("[SUMMARY] Pfam Domain Validation Results")
    print("=" * 60)

    total = len(df)
    validated = df['pfam_validated'].sum()
    high_conf = (df['validation_confidence'] == 'High').sum()
    med_conf = (df['validation_confidence'] == 'Medium').sum()
    low_conf = (df['validation_confidence'] == 'Low (keyword only)').sum()

    print(f"\n  Total lignin enzyme candidates: {total}")
    print(f"  Pfam domain validated: {validated} ({100*validated/total:.1f}%)")
    print(f"    - High confidence (2+ domains): {high_conf}")
    print(f"    - Medium confidence (1 domain): {med_conf}")
    print(f"  Keyword-only (no Pfam support): {low_conf} ({100*low_conf/total:.1f}%)")

    # By strain
    print(f"\n  Validated enzymes by strain:")
    validated_df = df[df['pfam_validated']]
    strain_counts = validated_df['strain_name'].value_counts()
    for strain, count in strain_counts.items():
        print(f"    {strain}: {count}")

    # By category (Pfam-based)
    print(f"\n  Pfam-validated categories:")
    for idx, row in df[df['pfam_validated']].iterrows():
        cats = row['pfam_categories']
        if cats:
            for cat in cats.split('; '):
                print(f"    {cat}: {row['protein_group'][:30]}...")

    return {
        'total': total,
        'validated': validated,
        'high_conf': high_conf,
        'med_conf': med_conf,
        'low_conf': low_conf
    }


def main():
    print("=" * 70)
    print("Pfam Domain-Based Lignin Enzyme Validation v1.0")
    print("Using HMMER + Pfam for evidence-based annotation")
    print("=" * 70)

    # Check dependencies
    import shutil
    if not os.path.exists(HMMSCAN) and not shutil.which(HMMSCAN):
        print(f"[ERROR] hmmscan not found at {HMMSCAN}")
        sys.exit(1)
    if not os.path.exists(PFAM_HMM):
        print(f"[ERROR] Pfam HMM database not found at {PFAM_HMM}")
        sys.exit(1)
    if not os.path.exists(LIGNIN_ENZYMES_TSV):
        print(f"[ERROR] Lignin enzymes file not found: {LIGNIN_ENZYMES_TSV}")
        sys.exit(1)

    # Step 1: Load sequences
    print("\n[STEP 1] Loading protein sequences...")
    all_sequences = load_fasta_sequences(FASTA_FILE)
    print(f"  Loaded {len(all_sequences):,} protein sequences")

    # Step 2: Extract candidate sequences
    print("\n[STEP 2] Extracting lignin enzyme candidates...")
    extracted_ids = extract_candidate_sequences(LIGNIN_ENZYMES_TSV, all_sequences, QUERY_FASTA)

    # Step 3: Run hmmscan
    print("\n[STEP 3] Running HMMER hmmscan vs Pfam...")
    success = run_hmmscan(QUERY_FASTA, PFAM_HMM, HMMSCAN_OUT, HMMSCAN_DOMTBL, cpus=16)

    if not success:
        print("[ERROR] hmmscan failed, cannot proceed with validation")
        sys.exit(1)

    # Step 4: Parse results
    print("\n[STEP 4] Parsing Pfam domain hits...")
    pfam_domains = parse_hmmscan_domtbl(HMMSCAN_DOMTBL)
    print(f"  Found Pfam domain hits for {len(pfam_domains)} proteins")

    # Step 5: Validate and annotate
    print("\n[STEP 5] Integrating keyword annotation with Pfam validation...")
    validated_df = validate_and_annotate(LIGNIN_ENZYMES_TSV, pfam_domains)

    # Step 6: Save results
    validated_df.to_csv(ENHANCED_LIGNIN_TSV, sep='\t', index=False)
    print(f"\n[OUTPUT] Enhanced lignin enzymes saved to: {ENHANCED_LIGNIN_TSV}")

    # Step 7: Generate summary
    summary = generate_summary(validated_df)

    # Cleanup
    # os.remove(QUERY_FASTA)  # Keep for debugging

    print("\n" + "=" * 70)
    print("Pfam validation complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
