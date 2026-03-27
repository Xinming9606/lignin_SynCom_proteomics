#!/usr/bin/env python3
"""
Fetch official functional annotations from UniProt for all proteins in the FASTA database.

Strategy:
  1. Extract unique WP_ accessions from combined_11strains.fasta
  2. Batch-search UniProt by RefSeq cross-reference (xref:refseq-WP_xxx)
     using the search/stream API with annotation fields
  3. Take first UniProt hit per WP_ accession
  4. Save as results/uniprot_annotations.tsv

This approach uses the UniProt search API (fast, ~3s/batch) instead of
the ID mapping API (slow, often times out for large batches).

Output columns:
  fasta_id        Original FASTA ID (e.g., S01|WP_003152957.1)
  wp_accession    NCBI RefSeq WP_ accession
  uniprot_id      Mapped UniProt accession
  gene_names      Gene name(s) from UniProt (e.g., spoVS, dypB, ligM)
  protein_name    UniProt protein name
  organism        Organism name from UniProt
  go_ids          GO term IDs (semicolon-separated)
  ec_number       EC number(s)
  pfam            Pfam domain IDs
  kegg            KEGG cross-references

References:
  - UniProt REST API: https://www.uniprot.org/help/api
  - The UniProt Consortium (2023) Nucleic Acids Res 51:D523-D531

Usage:
  python3 fetch_uniprot_annotations.py
"""

import os
import sys
import time
import re
import requests
from collections import defaultdict

# ===== Configuration =====
WORKDIR = os.environ.get("BLISG_WORKDIR",
    os.path.dirname(os.path.abspath(__file__)))
FASTA_PATH = os.path.join(WORKDIR, "combined_11strains.fasta")
RESULTS_DIR = os.environ.get("BLISG_RESULTS_DIR",
    os.path.join(WORKDIR, "results"))
OUTPUT_FILE = os.path.join(RESULTS_DIR, "uniprot_annotations.tsv")
PROGRESS_FILE = os.path.join(RESULTS_DIR, ".uniprot_progress.tsv")

UNIPROT_API = "https://rest.uniprot.org"
SEARCH_BATCH = 100      # WP_ accessions per search query
ANNOTATION_FIELDS = "accession,gene_names,protein_name,organism_name,xref_refseq,go_id,ec,xref_pfam,xref_kegg"
MAX_RETRIES = 3
RETRY_DELAY = 5
PAGE_SIZE = 500


def extract_fasta_ids(fasta_path):
    """Extract (fasta_id, wp_accession) pairs from FASTA headers."""
    entries = []
    with open(fasta_path) as f:
        for line in f:
            if line.startswith('>'):
                header = line.strip()[1:]
                fasta_id = header.split()[0]
                parts = fasta_id.split('|')
                if len(parts) >= 2 and parts[1].startswith('WP_'):
                    entries.append((fasta_id, parts[1]))
    return entries


def search_by_refseq(wp_accessions, target_wps):
    """Search UniProt for proteins matching RefSeq WP_ accessions.

    Uses the search API with OR queries: (xref:refseq-WP_xxx) OR ...
    Returns dict: wp_accession -> annotation dict (first hit only).
    target_wps: set of WP_ accessions we want to find.
    """
    query_parts = [f"(xref:refseq-{wp})" for wp in wp_accessions]
    query = " OR ".join(query_parts)

    mappings = {}
    url = f"{UNIPROT_API}/uniprotkb/search"
    params = {
        "query": query,
        "format": "tsv",
        "fields": ANNOTATION_FIELDS,
        "size": PAGE_SIZE,
    }

    while url:
        resp = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.get(url, params=params, timeout=120)
                if resp.status_code == 200:
                    break
                if resp.status_code == 429:
                    # Rate limited
                    retry_after = int(resp.headers.get("Retry-After", 10))
                    print(f"      Rate limited, waiting {retry_after}s...")
                    time.sleep(retry_after)
                    continue
            except Exception as e:
                print(f"      [WARN] Search error: {e}")
            time.sleep(RETRY_DELAY * (attempt + 1))

        if resp is None or resp.status_code != 200:
            break

        lines = resp.text.strip().split('\n')
        if len(lines) < 2:
            break

        # Parse TSV: Entry, Gene Names, Protein names, Organism, RefSeq, GO, EC, Pfam, KEGG
        for line in lines[1:]:
            cols = line.split('\t')
            if len(cols) < 9:
                continue

            entry = cols[0]
            gene_names = cols[1]
            protein_name = cols[2]
            organism = cols[3]
            refseq_str = cols[4]
            go_ids = cols[5]
            ec_number = cols[6]
            pfam = cols[7]
            kegg = cols[8]

            # Parse RefSeq cross-references to find matching WP_ accessions
            for ref_id in refseq_str.split(';'):
                ref_id = ref_id.strip()
                if ref_id in target_wps and ref_id not in mappings:
                    mappings[ref_id] = {
                        'uniprot_id': entry,
                        'gene_names': gene_names,
                        'protein_name': protein_name,
                        'organism': organism,
                        'go_ids': go_ids,
                        'ec_number': ec_number,
                        'pfam': pfam,
                        'kegg': kegg,
                    }

        # Check if we found all target WP_ accessions
        if all(wp in mappings for wp in wp_accessions if wp in target_wps):
            break

        # Check for pagination
        link = resp.headers.get("Link", "")
        url = None
        params = None
        if 'rel="next"' in link:
            match = re.search(r'<([^>]+)>', link)
            if match:
                url = match.group(1)

    return mappings


def save_progress(mappings, progress_file):
    """Save intermediate mapping results."""
    with open(progress_file, 'w') as f:
        f.write("wp_accession\tuniprot_id\tgene_names\tprotein_name\torganism\tgo_ids\tec_number\tpfam\tkegg\n")
        for wp, ann in mappings.items():
            row = [wp, ann.get('uniprot_id', ''), ann.get('gene_names', ''),
                   ann.get('protein_name', ''), ann.get('organism', ''),
                   ann.get('go_ids', ''), ann.get('ec_number', ''),
                   ann.get('pfam', ''), ann.get('kegg', '')]
            f.write('\t'.join(row) + '\n')


def load_progress(progress_file):
    """Load previously saved progress."""
    if not os.path.isfile(progress_file):
        return {}
    mappings = {}
    with open(progress_file) as f:
        header = f.readline().strip().split('\t')
        has_gene = len(header) >= 9  # new format with gene_names
        for line in f:
            parts = line.strip().split('\t')
            if has_gene and len(parts) >= 9:
                mappings[parts[0]] = {
                    'uniprot_id': parts[1],
                    'gene_names': parts[2],
                    'protein_name': parts[3],
                    'organism': parts[4],
                    'go_ids': parts[5],
                    'ec_number': parts[6],
                    'pfam': parts[7],
                    'kegg': parts[8],
                }
            elif len(parts) >= 7:
                # Legacy format without gene_names
                mappings[parts[0]] = {
                    'uniprot_id': parts[1],
                    'gene_names': '',
                    'protein_name': parts[2],
                    'organism': '',
                    'go_ids': parts[3],
                    'ec_number': parts[4],
                    'pfam': parts[5],
                    'kegg': parts[6],
                }
    return mappings


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 70)
    print("UniProt Functional Annotation Pipeline")
    print("  Method: Search API with RefSeq cross-reference queries")
    print("=" * 70)

    # Step 1: Extract WP_ accessions
    print("\n[1] Extracting protein IDs from FASTA...")
    entries = extract_fasta_ids(FASTA_PATH)
    print(f"    Total FASTA entries (excl. contaminants): {len(entries)}")

    wp_to_fasta = defaultdict(list)
    for fasta_id, wp_acc in entries:
        wp_to_fasta[wp_acc].append(fasta_id)

    unique_wps = sorted(wp_to_fasta.keys())
    target_set = set(unique_wps)
    print(f"    Unique WP_ accessions: {len(unique_wps)}")

    # Load any previously saved progress
    all_mappings = load_progress(PROGRESS_FILE)
    if all_mappings:
        print(f"    Resumed: {len(all_mappings)} mappings from previous run")

    # Determine which WP_ accessions still need mapping
    remaining = [wp for wp in unique_wps if wp not in all_mappings]
    print(f"    Remaining to map: {len(remaining)}")

    if remaining:
        # Step 2: Batch search
        chunks = [remaining[i:i+SEARCH_BATCH]
                  for i in range(0, len(remaining), SEARCH_BATCH)]
        print(f"\n[2] Searching UniProt ({len(chunks)} batches of {SEARCH_BATCH})...")

        t0 = time.time()
        for ci, chunk in enumerate(chunks):
            batch_mappings = search_by_refseq(chunk, target_set)
            all_mappings.update(batch_mappings)

            # Progress reporting
            if (ci + 1) % 10 == 0 or ci == 0 or ci == len(chunks) - 1:
                elapsed = time.time() - t0
                rate = (ci + 1) / elapsed * 60 if elapsed > 0 else 0
                eta = (len(chunks) - ci - 1) / rate if rate > 0 else 0
                print(f"    Batch {ci+1}/{len(chunks)}: "
                      f"+{len(batch_mappings)} this batch, "
                      f"{len(all_mappings)} total mapped "
                      f"({rate:.0f} batches/min, ETA {eta:.0f} min)")

            # Save progress every 50 batches
            if (ci + 1) % 50 == 0:
                save_progress(all_mappings, PROGRESS_FILE)

            # Brief pause between batches to avoid rate limiting
            time.sleep(0.5)

        # Save final progress
        save_progress(all_mappings, PROGRESS_FILE)

        elapsed_total = time.time() - t0
        print(f"\n    Search completed in {elapsed_total/60:.1f} minutes")

    mapped_count = len(all_mappings)
    unmapped = len(unique_wps) - mapped_count
    print(f"\n    Total mapped: {mapped_count} / {len(unique_wps)} "
          f"({100*mapped_count/len(unique_wps):.1f}%)")
    print(f"    Unmapped: {unmapped}")

    # Step 3: Write final output
    print(f"\n[3] Writing output: {OUTPUT_FILE}")
    out_cols = ["fasta_id", "wp_accession", "uniprot_id", "gene_names",
                "protein_name", "organism", "go_ids", "ec_number", "pfam", "kegg"]

    n_annotated = 0
    with open(OUTPUT_FILE, 'w') as f:
        f.write('\t'.join(out_cols) + '\n')

        for fasta_id, wp_acc in entries:
            ann = all_mappings.get(wp_acc, {})
            row = [
                fasta_id, wp_acc,
                ann.get('uniprot_id', ''),
                ann.get('gene_names', ''),
                ann.get('protein_name', ''),
                ann.get('organism', ''),
                ann.get('go_ids', ''),
                ann.get('ec_number', ''),
                ann.get('pfam', ''),
                ann.get('kegg', ''),
            ]
            if ann:
                n_annotated += 1
            f.write('\t'.join(row) + '\n')

    print(f"    Total entries written: {len(entries)}")
    print(f"    Annotated: {n_annotated}")
    print(f"    Unannotated: {len(entries) - n_annotated}")

    # Summary statistics
    gene_count = sum(1 for _, wp in entries
                     if all_mappings.get(wp, {}).get('gene_names', ''))
    go_count = sum(1 for _, wp in entries
                   if all_mappings.get(wp, {}).get('go_ids', ''))
    ec_count = sum(1 for _, wp in entries
                   if all_mappings.get(wp, {}).get('ec_number', ''))
    pfam_count = sum(1 for _, wp in entries
                     if all_mappings.get(wp, {}).get('pfam', ''))

    print("\n    Annotation coverage:")
    print(f"      Gene name: {gene_count:,} / {len(entries):,} "
          f"({100*gene_count/len(entries):.1f}%)")
    print(f"      GO terms:  {go_count:,} / {len(entries):,} "
          f"({100*go_count/len(entries):.1f}%)")
    print(f"      EC number: {ec_count:,} / {len(entries):,} "
          f"({100*ec_count/len(entries):.1f}%)")
    print(f"      Pfam:      {pfam_count:,} / {len(entries):,} "
          f"({100*pfam_count/len(entries):.1f}%)")

    # Clean up progress file
    if os.path.isfile(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)

    print(f"\n[DONE] Annotations saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
