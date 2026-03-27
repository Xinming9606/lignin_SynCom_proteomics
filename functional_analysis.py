#!/usr/bin/env python3
"""
Functional Annotation and Lignin Degradation Enzyme Analysis v1.0
==================================================================
Input: DIA-NN results + Differential analysis results + FASTA database
Output:
  results/
  ├── functional_annotation.tsv      Functional annotation of all DE proteins
  ├── lignin_enzymes.tsv             Lignin-related enzyme list
  ├── go_enrichment.tsv              GO term enrichment (primary, Fisher+BH)
  ├── functional_enrichment.tsv      Keyword category enrichment (supplementary)
  └── figures/
      ├── go_enrichment.pdf           GO enrichment dot plot (primary)
      ├── functional_categories.pdf   Keyword category bar chart (supplementary)
      ├── lignin_enzymes_heatmap.pdf  Lignin-related enzyme heatmap
      └── strain_function_bubble.pdf  Strain-function bubble plot
"""

import os
import re
import sys
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from fdr_utils import multipletests_fdr_bh
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

NORD_CMAP = LinearSegmentedColormap.from_list('nord', ['#3F6FA0', '#d9d9d9', '#B36A6A'], N=100)

# ===== Configuration =====
DEFAULT_WORKDIR = os.path.dirname(os.path.abspath(__file__))
WORKDIR = os.environ.get("BLISG_WORKDIR", DEFAULT_WORKDIR)
DIANN_DIR = os.environ.get("BLISG_DIANN_DIR", os.path.join(WORKDIR, "diann_output"))
RESULTS_DIR = os.environ.get("BLISG_RESULTS_DIR", os.path.join(WORKDIR, "results"))
FIG_DIR = os.environ.get("BLISG_FIG_DIR", os.path.join(RESULTS_DIR, "figures"))
FASTA_PATH = os.environ.get("BLISG_FASTA", os.path.join(WORKDIR, "combined_11strains.fasta"))
PG_MATRIX = os.path.join(DIANN_DIR, "report.pg_matrix.tsv")
DE_RESULTS = os.path.join(RESULTS_DIR, "differential_analysis.tsv")

STRAIN_MAP = {
    "S01": "B.safensis", "S02": "B.paralicheniformis", "S03": "B.altitudinis",
    "S04": "B.subtilis_KF24", "S05": "L.pakistanensis", "S06": "B.velezensis_MB7B11",
    "S07": "B.toyonensis", "S08": "B.velezensis_MB7B13", "S09": "B.subtilis_D9B56",
    "S10": "B.licheniformis", "S11": "Paenibacillus_sp",
}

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

UNIPROT_ANNOT_FILE = os.path.join(RESULTS_DIR, "uniprot_annotations.tsv")
GO_OBO_FILE = os.path.join(WORKDIR, "go-basic.obo")

# EC numbers associated with lignin degradation enzymes.
# Source: BRENDA / KEGG / Masai et al. (2007), Kamimura et al. (2017)
LIGNIN_EC_NUMBERS = {
    "DyP-type peroxidase": ["1.11.1.19"],           # DyP
    "Laccase/MCO": ["1.10.3.2"],                     # laccase
    "Ring-cleavage dioxygenase": [
        "1.13.11.3",   # protocatechuate 3,4-dioxygenase
        "1.13.11.1",   # catechol 1,2-dioxygenase
        "1.13.11.2",   # catechol 2,3-dioxygenase
        "1.13.11.4",   # gentisate 1,2-dioxygenase
        "1.13.11.15",  # 3-hydroxyanthranilate 3,4-dioxygenase
        "1.13.11.5",   # homogentisate 1,2-dioxygenase
    ],
    "Vanillate O-demethylase": ["1.14.13.82"],       # vanillate monooxygenase
    "Aromatic aldehyde dehydrogenase": [
        "1.2.1.67",    # vanillin dehydrogenase
        "1.2.1.28",    # benzaldehyde dehydrogenase
    ],
    "Aromatic monooxygenase/P450": [
        "1.14.14.1",   # unspecific monooxygenase (P450)
        "1.14.13.7",   # phenol 2-monooxygenase
    ],
    "CoA ligase/thioester": [
        "6.2.1.34",    # trans-feruloyl-CoA synthase
        "6.2.1.12",    # 4-coumarate-CoA ligase
    ],
    "Feruloyl esterase": ["3.1.1.73"],               # feruloyl esterase
    "GST/beta-etherase": ["2.5.1.18"],               # glutathione transferase
}

# ==========================================================================
# Lignin degradation-related enzyme keywords
#
# Classification follows the established bacterial lignin degradation pathway
# framework from the following review papers:
#   [A] Bugg TDH et al. (2011) Nat Prod Rep 28:1883 — pathway hierarchy
#   [B] Bugg TDH et al. (2011) Curr Opin Biotechnol 22:394 — bacterial roles
#   [C] de Gonzalo G et al. (2016) J Biotechnol 236:110 — enzyme classification
#   [D] Masai E et al. (2007) Biosci Biotechnol Biochem 71:1 — SYK-6 enzymology
#   [E] Kamimura N et al. (2017) Environ Microbiol Rep 9:679 — aromatic catabolism
#
# Each category maps to a specific step in the bacterial lignin degradation
# pathway. Keywords match against NCBI RefSeq protein descriptions.
# ==========================================================================
LIGNIN_KEYWORDS = {
    # Phase 1: Extracellular lignin depolymerization [A,B,C]
    "DyP-type peroxidase": [                    # Refs: [A] Table 1, [C] Section 2.1
        r"DyP", r"dye.decoloriz", r"lignin\s*peroxidase",
        r"manganese\s*peroxidase", r"versatile\s*peroxidase",
    ],
    "Laccase/MCO": [                            # Refs: [A] Table 1, [B] Section 3, [C] Section 2.2
        r"laccase", r"multicopper\s*oxidas", r"copper\s*oxidas", r"phenol\s*oxidas",
    ],
    # Phase 2: Beta-aryl ether bond cleavage [C,D]
    "GST/beta-etherase": [                      # Refs: [C] Section 2.3, [D] Fig. 2 (LigD/E/F/G)
        r"glutathione\s*S-transferase", r"beta.aryl.ether",
    ],
    # Phase 3: Upper catabolic pathway — aromatic modification [D,E]
    "Vanillate O-demethylase": [                # Refs: [D] Section 3.2 (LigM), [E] Section 3
        r"vanillate.*demethylase", r"O-demethylase",
    ],
    "Aromatic aldehyde dehydrogenase": [         # Refs: [D] Section 3.1 (LigV: vanillin → vanillate)
        r"vanillin.*dehydrogenase", r"benzaldehyde.*dehydrogenase",
        r"aryl.alcohol.*dehydrogenase",
    ],
    "Aromatic monooxygenase/P450": [             # Refs: [C] Section 3, [E] Section 4
        r"cytochrome\s*P450", r"aromatic.*hydroxyl",
        r"phenol\s*hydroxylase", r"quinol\s*monooxygenase",
    ],
    "CoA ligase/thioester": [                   # Refs: [E] Section 5 (feruloyl-CoA, 4-coumarate-CoA)
        r"feruloyl.CoA", r"coumaroyl.CoA", r"4.coumarate.CoA",
        r"benzoyl.CoA", r"phenylacet.*CoA",
    ],
    # Phase 4: Aromatic ring fission [D,E]
    "Ring-cleavage dioxygenase": [               # Refs: [D] Section 4 (LigAB), [E] Sections 2-3
        r"protocatechuate.*dioxygenase", r"catechol.*dioxygenase",
        r"gentisate.*dioxygenase", r"homogentisate.*dioxygenase",
        r"ring.cleav.*dioxygenase", r"extradiol.*dioxygenase",
        r"intradiol.*dioxygenase", r"homoprotocatechuate.*dioxygenase",
    ],
    # Auxiliary: Lignin-carbohydrate complex cleavage [E]
    "Feruloyl esterase": [                      # Refs: [E] Section 6 (LCC cleavage)
        r"feruloyl\s*esterase", r"ferulate\s*esterase",
        r"coumaroyl\s*esterase", r"acetyl\s*xylan\s*esterase",
        r"acetylxylan\s*esterase",
    ],
    # Auxiliary: Aromatic compound uptake [E]
    "Aromatic transporter": [                   # Refs: [E] Section 7
        r"vanillate.*transport", r"benzoate.*transport",
        r"aromatic.*transport", r"aromatic.*permease",
    ],
}

# Patterns that EXCLUDE hits from lignin enzymes (false positive reduction).
# Each exclusion has a documented biological rationale.
LIGNIN_EXCLUDE_PATTERNS = [
    r"semialdehyde\s*dehydrogenase",   # amino acid metabolism (not aromatic aldehyde)
    r"formaldehyde\s*dehydrogenase",   # C1 metabolism, NOT lignin (Pfam: ADH not Aldedh)
    r"thiol\s*peroxidase",             # oxidative stress response (TrxP)
    r"thioredoxin.dependent.*peroxidase",  # oxidative stress (Tpx)
    r"glutathione\s*peroxidase",       # oxidative stress (BsaA)
    r"alkyl\s*hydroperoxide",          # oxidative stress (AhpC/AhpF)
    r"biofilm.specific\s*peroxidase",  # AhpA, oxidative stress
    r"lytic\s*polysaccharide\s*monooxygenase",  # LPMO — cellulose, not lignin
    r"antibiotic\s*biosynthesis\s*monooxygenase",  # secondary metabolism
    r"catalase.peroxidase",            # oxidative stress (KatG)
]

# ==========================================================================
# Manual lignin enzyme additions: verified by synteny + sequence homology
#
# These proteins have generic NCBI descriptions (e.g., "alpha/beta hydrolase")
# but were confirmed as lignin-related via:
#   - Conserved domain architecture matching known lignin enzymes
#   - Sequence alignment (>50% identity to characterized homologs)
#   - Genomic synteny (adjacent to other lignin-degradation genes)
#
# Ref: Fanitsios et al. (2025) FEMS Lett. — mhqPOD cluster in Paenibacillus
# Verification: NCBI CDD domain architecture + IPG genomic context
# ==========================================================================
MANUAL_LIGNIN_PROTEINS = {
    # S11 mhqD: alpha/beta hydrolase = C-C bond hydrolase in mhq cluster
    # Domain arch 10785415 (YpfH/COG0400), 57.7% identity to B2 MhqD (WP_149645412)
    # Syntenic: adjacent to MhqO on NZ_JAUKNS010000005.1 (383733-384338, strand -)
    "S11|WP_301880910.1": {
        "lignin_enzyme_class": "Ring-cleavage dioxygenase",
        "annotation_source": "synteny+homology",
        "gene_label": "mhqD",
        "note": "MhqD C-C hydrolase, mhq cluster (57.7% to B2 WP_149645412)",
    },
}

# ==========================================================================
# General functional category keywords  (SUPPLEMENTARY — heuristic grouping)
#
# These categories provide a broad overview of protein functions based on
# regex matching against NCBI RefSeq protein descriptions (assigned by PGAP).
# The categories are inspired by COG functional classes (Galperin et al.,
# 2021, Nucleic Acids Res 49:D274) but are NOT a formal COG assignment.
# This classification is used for exploratory visualization only.
#
# The PRIMARY functional enrichment analysis uses Gene Ontology (GO) terms
# sourced from UniProt (see go_enrichment_analysis function).
# ==========================================================================
FUNCTIONAL_CATEGORIES = {
    "Ribosomal protein": [r"ribosomal protein", r"\dS ribosomal"],
    "Translation": [r"translation.*factor", r"elongation factor", r"initiation factor",
                    r"tRNA.*synthetas", r"tRNA.*ligase", r"peptide chain release"],
    "Chaperone/Stress": [r"chaperone", r"heat shock", r"GroE", r"DnaK", r"DnaJ",
                         r"ClpB", r"ClpC", r"ClpP", r"ClpX", r"Hsp\d", r"cold.shock",
                         r"trigger factor", r"SurA", r"PpiB"],
    "Oxidative stress response": [r"superoxide.*dismutase", r"catalase", r"thioredoxin",
                                  r"glutaredoxin", r"peroxiredoxin", r"alkyl.*hydroperoxide",
                                  r"peroxidase", r"glutathione\s*peroxidase", r"thiol\s*peroxidase",
                                  r"rubrerythrin", r"ferroxidase"],
    "Sporulation": [r"sporulation", r"spore\s", r"Spo0", r"SpoII", r"SpoIII", r"SpoIV",
                    r"SpoV", r"SigE", r"SigF", r"SigG", r"SigK", r"stage [IV].*sporulation",
                    r"cortex", r"dipicolinate"],
    "Cell wall/membrane": [r"cell wall", r"peptidoglycan", r"penicillin.binding", r"murein",
                           r"membrane protein", r"porin", r"teichoic acid", r"lipoteichoic",
                           r"autolysis", r"N-acetylmuramoyl", r"cell division protein",
                           r"FtsZ", r"FtsA", r"MreB", r"MurA", r"MurB", r"MurC", r"MurD",
                           r"MurE", r"MurF", r"MurG"],
    "DNA replication/repair": [r"DNA polymerase", r"helicase", r"DNA repair", r"recombinase",
                               r"topoisomerase", r"ligase.*DNA", r"DNA-binding", r"single-stranded DNA",
                               r"gyrase", r"RecA", r"RecB", r"UvrA", r"UvrB", r"UvrC",
                               r"DNA primase", r"chromosome"],
    "Transcription": [r"RNA polymerase", r"sigma factor", r"transcription.*factor",
                      r"transcriptional.*regulat", r"anti-sigma", r"rho factor",
                      r"NusA", r"NusB", r"NusG"],
    "Central carbon metabolism": [r"glycol", r"glyceraldehyde", r"pyruvate", r"citrate",
                                  r"isocitrate", r"succinate.*dehydrogenase", r"fumarase",
                                  r"malate.*dehydrogenase", r"enolase", r"phosphoglycerate",
                                  r"fructose.bisphosphate", r"TCA cycle", r"tricarboxylic",
                                  r"phosphoenolpyruvate", r"6-phosphofructokinase", r"aldolase",
                                  r"aconitase", r"oxoglutarate", r"phosphotransferase system",
                                  r"phosphocarrier", r"glucose.*kinase", r"pentose.*phosphate"],
    "Electron transport/respiration": [r"cytochrome", r"NADH.*dehydrogenase", r"ubiquinol",
                                       r"electron.*transfer", r"oxidase.*terminal",
                                       r"quinone", r"menaquinone", r"heme.*biosynthesis",
                                       r"Fe-S cluster", r"ferredoxin", r"flavodoxin",
                                       r"ATP synthase", r"F0F1"],
    "Amino acid metabolism": [r"amino.*acid.*biosynth", r"aminotransferase",
                              r"amino.*acid.*transport", r"glutamine.*synthetas",
                              r"glutamate.*dehydrogenase", r"semialdehyde.*dehydrogenase",
                              r"aspartate.*kinase", r"homoserine", r"diaminopimelate",
                              r"tryptophan", r"histidine.*biosynth", r"branched.chain.*amino",
                              r"chorismate", r"shikimate", r"prephenate", r"anthranilate"],
    "Protease/peptidase": [r"protease", r"peptidase", r"proteinase", r"metallopeptidase",
                           r"aminopeptidase", r"carboxypeptidase", r"oligopeptidase",
                           r"endopeptidase", r"subtilisin", r"bacillopeptidase"],
    "ABC transporter": [r"ABC.*transport", r"ATP.binding.*cassette", r"oligopeptide.*transport",
                        r"substrate.binding.*protein.*transport"],
    "Other transporter": [r"MFS.*transport", r"major.*facilitator", r"permease",
                          r"symporter", r"antiporter", r"cation.*transport",
                          r"phosphate.*transport", r"sulfate.*transport"],
    "Flagella/motility": [r"flagell", r"motility", r"chemotaxis", r"CheA", r"CheB",
                          r"CheW", r"CheY", r"MotA", r"MotB", r"FlgB", r"FliC"],
    "Signal transduction": [r"sensor.*kinase", r"response.*regulator", r"two.component",
                            r"signal.*transduct", r"histidine.*kinase"],
    "Lipid metabolism": [r"fatty.*acid", r"lipase", r"acyl.CoA", r"acetyl.CoA.*carboxylase",
                         r"phospholipase", r"phospholipid", r"glycerophospholipid"],
    "Nucleotide metabolism": [r"nucleotide.*biosynth", r"purine", r"pyrimidine", r"nucleoside",
                              r"ribonucleotide.*reductas", r"thymidylate"],
    "Iron/metal homeostasis": [r"iron.*transport", r"siderophore", r"ferric", r"ferrous",
                               r"metal.*transport", r"zinc.*transport", r"manganese.*transport",
                               r"iron.*storage", r"ferritin", r"iron.*uptake"],
    "Secretion system": [r"secretion", r"SecA", r"SecY", r"SecG", r"signal.*peptidase",
                         r"Tat.*pathway", r"preprotein.*translocase", r"YajC"],
    "Cell division": [r"cell division", r"FtsZ", r"MinC", r"MinD", r"MinE",
                      r"septum", r"ZapA", r"division.*inhibitor"],
    "Cofactor biosynthesis": [r"cobalamin", r"thiamin", r"riboflavin", r"biotin",
                              r"folate", r"tetrahydrofolate", r"NAD.*biosynth",
                              r"pyridoxal", r"pantothenate", r"coenzyme"],
    "Carbohydrate metabolism": [r"xylan", r"cellul", r"glucanase", r"amylase",
                                r"mannosidase", r"galactosidase", r"glycosyl.*hydrolase",
                                r"polysaccharide", r"sugar.*kinase"],
    "Aromatic compound metabolism": [
        r"aromatic", r"phenol", r"catechol", r"vanill", r"protocatechuate",
        r"benzoate", r"gentisate", r"ferul", r"coumar", r"lignin",
        r"phenylacet", r"biphenyl", r"salicylate", r"hydroxybenzoate",
        r"hydroxyphenyl", r"dihydroxy", r"ring.cleav",
        r"dioxygenase",
    ],
}


def load_fasta_descriptions():
    """Load protein descriptions from FASTA file."""
    desc_map = {}
    with open(FASTA_PATH) as f:
        for line in f:
            if line.startswith('>'):
                header = line.strip()[1:]
                parts = header.split(' ', 1)
                pid = parts[0]
                desc = parts[1] if len(parts) > 1 else ''
                # Clean description: remove [strain=...] [gcf=...] and similar tags
                desc_clean = re.sub(r'\[strain=.*?\]', '', desc)
                desc_clean = re.sub(r'\[gcf=.*?\]', '', desc_clean)
                desc_clean = re.sub(r'MULTISPECIES:\s*', '', desc_clean)
                desc_clean = desc_clean.strip().rstrip('[]').strip()
                desc_map[pid] = desc_clean
    return desc_map


def load_uniprot_annotations():
    """Load UniProt annotations from fetch_uniprot_annotations.py output.

    Returns dict: fasta_id → {uniprot_id, gene_names, protein_name, organism,
                               go_ids, ec_number, pfam, kegg}
    Returns empty dict if file does not exist.
    """
    if not os.path.isfile(UNIPROT_ANNOT_FILE):
        print(f"  [INFO] UniProt annotations not found: {UNIPROT_ANNOT_FILE}")
        print("         Run fetch_uniprot_annotations.py to generate.")
        return {}

    df = pd.read_csv(UNIPROT_ANNOT_FILE, sep='\t', dtype=str).fillna('')
    annot = {}
    for _, row in df.iterrows():
        fasta_id = row.get('fasta_id', '')
        if fasta_id:
            annot[fasta_id] = {
                'uniprot_id': row.get('uniprot_id', ''),
                'gene_names': row.get('gene_names', ''),
                'protein_name': row.get('protein_name', ''),
                'organism': row.get('organism', ''),
                'go_ids': row.get('go_ids', ''),
                'ec_number': row.get('ec_number', ''),
                'pfam': row.get('pfam', ''),
                'kegg': row.get('kegg', ''),
            }
    print(f"  UniProt annotations loaded: {len(annot):,} entries")
    n_gene = sum(1 for v in annot.values() if v['gene_names'])
    n_go = sum(1 for v in annot.values() if v['go_ids'])
    n_ec = sum(1 for v in annot.values() if v['ec_number'])
    n_pfam = sum(1 for v in annot.values() if v['pfam'])
    print(f"    Gene names: {n_gene:,}  GO: {n_go:,}  EC: {n_ec:,}  Pfam: {n_pfam:,}")
    return annot


def annotate_de_proteins(de_df, desc_map, pg_desc_map, uniprot_annot=None):
    """Add functional annotation to differentially expressed proteins.

    Merges descriptions from three sources (priority order):
      1. PG matrix 'First.Protein.Description' (DIA-NN output)
      2. FASTA header description (NCBI RefSeq)
      3. UniProt protein name (if uniprot_annotations.tsv available)

    UniProt-sourced GO, EC, Pfam, KEGG annotations are added as separate columns
    when available (from fetch_uniprot_annotations.py output).
    """
    print("\n" + "=" * 60)
    print("[STEP 1] Annotating DE proteins with functional descriptions")
    print("=" * 60)

    if uniprot_annot is None:
        uniprot_annot = {}

    descriptions = []
    uniprot_ids = []
    gene_names_list = []
    go_ids_list = []
    ec_numbers_list = []
    pfam_list = []
    kegg_list = []

    for _, row in de_df.iterrows():
        pg = str(row['protein_group'])
        first_protein = pg.split(';')[0].strip()

        # Description: PG matrix → FASTA → UniProt
        desc = pg_desc_map.get(pg, '')
        if not desc:
            desc = desc_map.get(first_protein, '')
        if not desc and first_protein in uniprot_annot:
            desc = uniprot_annot[first_protein].get('protein_name', '')
        descriptions.append(desc)

        # UniProt annotations (lookup by first protein in group)
        ua = uniprot_annot.get(first_protein, {})
        uniprot_ids.append(ua.get('uniprot_id', ''))
        gene_names_list.append(ua.get('gene_names', ''))
        go_ids_list.append(ua.get('go_ids', ''))
        ec_numbers_list.append(ua.get('ec_number', ''))
        pfam_list.append(ua.get('pfam', ''))
        kegg_list.append(ua.get('kegg', ''))

    de_df = de_df.copy()
    de_df['description'] = descriptions
    de_df['uniprot_id'] = uniprot_ids
    de_df['gene_names'] = gene_names_list
    de_df['go_ids'] = go_ids_list
    de_df['ec_number'] = ec_numbers_list
    de_df['pfam'] = pfam_list
    de_df['kegg'] = kegg_list

    n_annotated = sum(1 for d in descriptions if d and d != 'hypothetical protein')
    n_hyp = sum(1 for d in descriptions if 'hypothetical' in d.lower())
    n_empty = sum(1 for d in descriptions if not d)
    n_uniprot = sum(1 for u in uniprot_ids if u)
    n_gene = sum(1 for g in gene_names_list if g)
    n_go = sum(1 for g in go_ids_list if g)
    n_ec = sum(1 for e in ec_numbers_list if e)
    print(f"  Annotated: {n_annotated:,}")
    print(f"  Hypothetical proteins: {n_hyp:,}")
    print(f"  No description: {n_empty:,}")
    if uniprot_annot:
        print(f"  UniProt mapped: {n_uniprot:,}")
        print(f"  With gene name: {n_gene:,}")
        print(f"  With GO terms: {n_go:,}")
        print(f"  With EC number: {n_ec:,}")

    return de_df


def classify_functional_categories(de_df):
    """Assign DE proteins to functional categories (supplementary heuristic).

    Matches NCBI RefSeq protein descriptions against regex patterns inspired
    by COG functional classes (Galperin et al., 2021). Used for exploratory
    overview only — the primary enrichment analysis uses GO terms.
    """
    print("\n" + "=" * 60)
    print("[STEP 2] Classifying proteins into functional categories (heuristic)")
    print("=" * 60)

    categories = []
    for _, row in de_df.iterrows():
        desc = str(row.get('description', '')).lower()
        assigned = []
        for cat_name, patterns in FUNCTIONAL_CATEGORIES.items():
            for pat in patterns:
                if re.search(pat, desc, re.IGNORECASE):
                    assigned.append(cat_name)
                    break
        categories.append(';'.join(assigned) if assigned else 'Unclassified')

    de_df = de_df.copy()
    de_df['functional_category'] = categories

    # Statistics
    cat_counts = Counter()
    for cats in categories:
        for c in cats.split(';'):
            cat_counts[c] += 1

    print("\n  Functional category distribution (proteins can be in multiple categories):")
    for cat, count in cat_counts.most_common(20):
        pct = 100 * count / len(de_df)
        bar = '#' * int(pct)
        print(f"    {cat:35s}: {count:>5} ({pct:5.1f}%) {bar}")

    return de_df


def identify_lignin_enzymes(de_df):
    """Identify lignin degradation-related enzymes.

    Two complementary identification layers:
      Layer 1 (keyword): Regex matching against NCBI RefSeq protein descriptions.
        Based on Bugg et al. (2011), Masai et al. (2007), Kamimura et al. (2017).
      Layer 2 (EC number): Matching against UniProt-sourced EC numbers.
        Based on BRENDA/KEGG enzyme classification.

    A protein is classified if it matches EITHER layer.
    The 'annotation_source' column records which layer(s) contributed the match.
    """
    print("\n" + "=" * 60)
    print("[STEP 3] Identifying lignin degradation-related enzymes")
    print("=" * 60)

    lignin_records = []
    n_keyword_only = 0
    n_ec_only = 0
    n_both = 0

    for _, row in de_df.iterrows():
        desc = str(row.get('description', ''))
        desc_lower = desc.lower()
        pg = str(row.get('protein_group', ''))
        ec_str = str(row.get('ec_number', ''))

        # Check exclusion patterns first
        excluded = False
        for excl_pat in LIGNIN_EXCLUDE_PATTERNS:
            if re.search(excl_pat, desc_lower, re.IGNORECASE):
                excluded = True
                break
        if excluded:
            continue

        # Layer 1: keyword matching
        keyword_cats = []
        for cat_name, patterns in LIGNIN_KEYWORDS.items():
            for pat in patterns:
                if re.search(pat, desc_lower, re.IGNORECASE):
                    keyword_cats.append(cat_name)
                    break

        # Layer 2: EC number matching (UniProt-sourced)
        ec_cats = []
        if ec_str and ec_str != 'nan':
            for cat_name, ec_list in LIGNIN_EC_NUMBERS.items():
                for ec in ec_list:
                    if ec in ec_str:
                        ec_cats.append(cat_name)
                        break

        # Merge: union of both layers
        all_cats = list(dict.fromkeys(keyword_cats + ec_cats))  # preserve order, deduplicate

        if all_cats:
            # Determine annotation source
            if keyword_cats and ec_cats:
                source = 'keyword+EC'
                n_both += 1
            elif keyword_cats:
                source = 'keyword'
                n_keyword_only += 1
            else:
                source = 'EC'
                n_ec_only += 1

            lignin_records.append({
                'protein_group': pg,
                'description': row.get('description', ''),
                'strain_name': row.get('strain_name', ''),
                'strain_id': row.get('strain_id', ''),
                'direction': row.get('direction', ''),
                'category': row.get('category', ''),
                'log2FC': row.get('log2FC', np.nan),
                'adj_p_value': row.get('adj_p_value', np.nan),
                'mean_log2_M9': row.get('mean_log2_M9', np.nan),
                'mean_log2_lignin': row.get('mean_log2_lignin', np.nan),
                'lignin_enzyme_class': ';'.join(all_cats),
                'annotation_source': source,
                'ec_number': ec_str if ec_str != 'nan' else '',
                'uniprot_id': row.get('uniprot_id', ''),
            })

    # Add manually verified lignin proteins (e.g., mhq cluster genes with generic descriptions)
    existing_pgs = {r['protein_group'] for r in lignin_records}
    n_manual = 0
    for manual_pg, manual_info in MANUAL_LIGNIN_PROTEINS.items():
        if manual_pg in existing_pgs:
            continue
        # Find this protein in de_df
        manual_row = de_df[de_df['protein_group'] == manual_pg]
        if len(manual_row) == 0:
            continue
        r = manual_row.iloc[0]
        lignin_records.append({
            'protein_group': manual_pg,
            'description': r.get('description', ''),
            'strain_name': r.get('strain_name', ''),
            'strain_id': r.get('strain_id', ''),
            'direction': r.get('direction', ''),
            'category': r.get('category', ''),
            'log2FC': r.get('log2FC', np.nan),
            'adj_p_value': r.get('adj_p_value', np.nan),
            'mean_log2_M9': r.get('mean_log2_M9', np.nan),
            'mean_log2_lignin': r.get('mean_log2_lignin', np.nan),
            'lignin_enzyme_class': manual_info['lignin_enzyme_class'],
            'annotation_source': manual_info['annotation_source'],
            'ec_number': '',
            'uniprot_id': r.get('uniprot_id', ''),
        })
        n_manual += 1
        print(f"  [MANUAL] Added {manual_pg} ({manual_info.get('gene_label', '')}): {manual_info.get('note', '')}")

    lignin_df = pd.DataFrame(lignin_records)

    if len(lignin_df) == 0:
        print("  [INFO] No lignin-related enzymes found in DE proteins")
        return lignin_df

    print(f"\n  Total lignin-related enzymes in DE proteins: {len(lignin_df)}")
    if n_manual:
        print(f"    Including {n_manual} manually verified (synteny+homology)")
    print(f"    Identified by keyword only: {n_keyword_only}")
    print(f"    Identified by EC only:      {n_ec_only}")
    print(f"    Identified by both:         {n_both}")

    # Count by enzyme class
    class_counts = Counter()
    for classes in lignin_df['lignin_enzyme_class']:
        for c in classes.split(';'):
            class_counts[c] += 1

    print("\n  Lignin enzyme classes:")
    for cls, count in class_counts.most_common():
        print(f"    {cls:35s}: {count:>4}")

    # Count by DE direction
    print("\n  Lignin enzymes by DE direction:")
    for direction in ['up_in_lignin', 'down_in_lignin', 'ns']:
        n = (lignin_df['direction'] == direction).sum()
        if n > 0:
            print(f"    {direction:20s}: {n:>4}")

    # Count by strain
    print("\n  Lignin enzymes by strain:")
    strain_counts = lignin_df['strain_name'].value_counts()
    for strain, count in strain_counts.items():
        # Number of up-regulated/down-regulated/condition-specific proteins for this strain
        strain_data = lignin_df[lignin_df['strain_name'] == strain]
        up = (strain_data['direction'] == 'up_in_lignin').sum()
        down = (strain_data['direction'] == 'down_in_lignin').sum()
        ns = (strain_data['direction'] == 'ns').sum()
        print(f"    {strain:35s}: {count:>4} (↑{up} ↓{down} ns:{ns})")

    # Print the most important lignin enzymes
    lignin_de = lignin_df[lignin_df['direction'] == 'up_in_lignin']
    if len(lignin_de) > 0:
        print("\n  Top lignin enzymes UP in lignin condition:")
        for _, row in lignin_de.head(20).iterrows():
            fc_str = f"FC={row['log2FC']:+.2f}" if not np.isnan(row['log2FC']) else "specific"
            desc = str(row['description'])[:55]
            print(f"    [{row['direction']:15s}] {fc_str:>12} | {row['strain_name']:20s} | {desc}")

    return lignin_df


def functional_enrichment_analysis(de_df):
    """Keyword-based functional category enrichment (supplementary).

    Tests enrichment of heuristic keyword categories among up- vs down-
    regulated proteins using Fisher's exact test with BH correction.
    This is a supplementary analysis; the primary enrichment uses GO terms.
    """
    print("\n" + "=" * 60)
    print("[STEP 4a] Keyword-based functional enrichment (supplementary)")
    print("=" * 60)

    from scipy.stats import fisher_exact

    # Grouping: lignin direction vs M9 direction
    lignin_up = de_df[de_df['direction'] == 'up_in_lignin']
    m9_up = de_df[de_df['direction'] == 'down_in_lignin']
    all_de = de_df[de_df['direction'] != 'ns']

    if len(lignin_up) == 0 or len(m9_up) == 0:
        print("  [INFO] Not enough DE proteins for enrichment analysis")
        return None

    enrichment_records = []
    for cat_name in sorted(FUNCTIONAL_CATEGORIES.keys()):
        # Count proteins in this category
        n_cat_lignin = sum(1 for _, r in lignin_up.iterrows()
                           if cat_name in str(r.get('functional_category', '')))
        n_cat_m9 = sum(1 for _, r in m9_up.iterrows()
                       if cat_name in str(r.get('functional_category', '')))
        n_cat_total = sum(1 for _, r in all_de.iterrows()
                          if cat_name in str(r.get('functional_category', '')))

        n_other_lignin = len(lignin_up) - n_cat_lignin
        n_other_m9 = len(m9_up) - n_cat_m9

        # Fisher's exact test: enriched in lignin-up vs M9-up?
        if n_cat_lignin + n_cat_m9 >= 3:
            table = [[n_cat_lignin, n_other_lignin],
                     [n_cat_m9, n_other_m9]]
            odds_ratio, p_value = fisher_exact(table, alternative='two-sided')
        else:
            odds_ratio, p_value = np.nan, np.nan

        enrichment_records.append({
            'category': cat_name,
            'n_lignin_up': n_cat_lignin,
            'n_M9_up': n_cat_m9,
            'n_total_DE': n_cat_total,
            'pct_lignin_up': 100 * n_cat_lignin / len(lignin_up) if len(lignin_up) > 0 else 0,
            'pct_M9_up': 100 * n_cat_m9 / len(m9_up) if len(m9_up) > 0 else 0,
            'odds_ratio': odds_ratio,
            'p_value': p_value,
            'direction_enriched': 'lignin' if odds_ratio > 1 else 'M9' if odds_ratio < 1 else 'none',
        })

    enrich_df = pd.DataFrame(enrichment_records)

    # BH FDR correction
    valid_p = enrich_df['p_value'].notna()
    if valid_p.sum() > 0:
        try:
            from statsmodels.stats.multitest import multipletests
            _, adj_p, _, _ = multipletests(enrich_df.loc[valid_p, 'p_value'].values, method='fdr_bh')
        except ImportError:
            _, adj_p, _, _ = multipletests_fdr_bh(enrich_df.loc[valid_p, 'p_value'].values, alpha=0.05)
        enrich_df.loc[valid_p, 'adj_p_value'] = adj_p

    enrich_df = enrich_df.sort_values('p_value')

    print("\n  Functional enrichment (lignin-up vs M9-up):")
    print(f"  {'Category':<35} {'Lignin↑':>8} {'M9↑':>6} {'OR':>7} {'adj.p':>10} {'Enriched':>10}")
    print("  " + "-" * 80)
    for _, row in enrich_df.iterrows():
        adj_p = row.get('adj_p_value', np.nan)
        sig_marker = " *" if (not np.isnan(adj_p) and adj_p < 0.05) else ""
        or_str = f"{row['odds_ratio']:.2f}" if not np.isnan(row['odds_ratio']) else "N/A"
        adj_p_str = f"{adj_p:.3e}" if not np.isnan(adj_p) else "N/A"
        print(f"  {row['category']:<35} {row['n_lignin_up']:>8} {row['n_M9_up']:>6} "
              f"{or_str:>7} {adj_p_str:>10} {row['direction_enriched']:>8}{sig_marker}")

    return enrich_df


def parse_go_obo(obo_path):
    """Parse GO OBO file to extract term ID, name, and namespace.

    Returns dict: GO:XXXXXXX -> {'name': str, 'namespace': str}
    Namespace values: 'biological_process', 'molecular_function', 'cellular_component'

    Reference: Gene Ontology Consortium (2023) Nucleic Acids Res 51:D1038-D1045
    """
    go_terms = {}
    if not os.path.isfile(obo_path):
        print(f"  [WARN] GO OBO file not found: {obo_path}")
        return go_terms

    current_id = None
    current_name = None
    current_ns = None
    is_obsolete = False

    with open(obo_path) as f:
        for line in f:
            line = line.strip()
            if line == '[Term]':
                if current_id and not is_obsolete:
                    go_terms[current_id] = {'name': current_name or '', 'namespace': current_ns or ''}
                current_id = current_name = current_ns = None
                is_obsolete = False
            elif line.startswith('id: GO:'):
                current_id = line[4:]
            elif line.startswith('name: '):
                current_name = line[6:]
            elif line.startswith('namespace: '):
                current_ns = line[11:]
            elif line == 'is_obsolete: true':
                is_obsolete = True

    # Last term
    if current_id and not is_obsolete:
        go_terms[current_id] = {'name': current_name or '', 'namespace': current_ns or ''}

    return go_terms


def go_enrichment_analysis(de_df, go_terms):
    """GO term enrichment analysis using Fisher's exact test.

    For each GO term, tests whether it is over-represented in the test set
    (up- or down-regulated proteins) compared to the background (all
    quantified proteins with GO annotation).

    Method:
      - Fisher's exact test (one-sided, greater)
      - Benjamini-Hochberg FDR correction
      - Minimum 3 annotated proteins per GO term to test

    Background: all proteins in de_df that have GO annotations (both DE and
    non-significant). This ensures the background reflects proteins that were
    actually quantified and could have been detected as DE.

    Reference: Ashburner et al. (2000) Nat Genet 25:25-29 (GO)
               Rivals et al. (2007) BMC Bioinformatics 8:45 (Fisher for GO)
    """
    from scipy.stats import fisher_exact

    print("\n" + "=" * 60)
    print("[STEP 4b] GO term enrichment analysis (primary)")
    print("=" * 60)

    # Parse GO terms for each protein
    def parse_go(go_str):
        if not go_str or go_str == 'nan':
            return set()
        return {g.strip() for g in go_str.replace(';', ' ').split() if g.strip().startswith('GO:')}

    de_df = de_df.copy()
    de_df['_go_set'] = de_df['go_ids'].astype(str).apply(parse_go)

    # Background: all proteins with at least one GO term
    bg_mask = de_df['_go_set'].apply(len) > 0
    bg_df = de_df[bg_mask]
    n_bg = len(bg_df)

    # Build GO→protein count for background
    bg_go_counts = Counter()
    for go_set in bg_df['_go_set']:
        for go_id in go_set:
            bg_go_counts[go_id] += 1

    print(f"  Background: {n_bg} proteins with GO annotation")
    print(f"  Unique GO terms in background: {len(bg_go_counts)}")

    # Test sets: up in lignin and down in lignin (only those with GO)
    up_df = bg_df[bg_df['direction'] == 'up_in_lignin']
    down_df = bg_df[bg_df['direction'] == 'down_in_lignin']
    print(f"  Up in lignin (with GO): {len(up_df)}")
    print(f"  Down in lignin (with GO): {len(down_df)}")

    results_all = []
    min_count = 3  # minimum proteins per GO term to test

    for test_label, test_df in [('up_in_lignin', up_df), ('down_in_lignin', down_df)]:
        # Count GO terms in test set
        test_go_counts = Counter()
        for go_set in test_df['_go_set']:
            for go_id in go_set:
                test_go_counts[go_id] += 1

        n_test = len(test_df)
        records = []

        for go_id, k in test_go_counts.items():
            if k < min_count:
                continue
            K = bg_go_counts.get(go_id, 0)  # total with this GO in background
            n = n_test                       # test set size
            N = n_bg                         # background size

            # Fisher's exact test (2x2 table)
            # [[in_test_with_GO, in_test_without_GO],
            #  [not_test_with_GO, not_test_without_GO]]
            a = k               # test set, has GO
            b = n - k           # test set, no GO
            c = K - k           # not in test, has GO
            d = (N - n) - c     # not in test, no GO

            if d < 0:
                d = 0  # safety

            odds_ratio, p_value = fisher_exact([[a, b], [c, d]], alternative='greater')

            info = go_terms.get(go_id, {})
            records.append({
                'go_id': go_id,
                'go_name': info.get('name', ''),
                'namespace': info.get('namespace', ''),
                'direction': test_label,
                'count_in_set': k,
                'count_in_background': K,
                'set_size': n,
                'background_size': N,
                'fold_enrichment': (k / n) / (K / N) if K > 0 and N > 0 and n > 0 else 0,
                'odds_ratio': odds_ratio,
                'p_value': p_value,
            })

        # BH FDR correction
        if records:
            rec_df = pd.DataFrame(records)
            try:
                from statsmodels.stats.multitest import multipletests
                _, adj_p, _, _ = multipletests(rec_df['p_value'].values, method='fdr_bh')
            except ImportError:
                _, adj_p, _, _ = multipletests_fdr_bh(rec_df['p_value'].values, alpha=0.05)
            rec_df['adj_p_value'] = adj_p
            results_all.append(rec_df)

    if not results_all:
        print("  [INFO] No GO terms tested (insufficient data)")
        de_df.drop('_go_set', axis=1, inplace=True)
        return None

    go_enrich = pd.concat(results_all, ignore_index=True)
    go_enrich = go_enrich.sort_values(['direction', 'p_value'])

    # Short namespace labels
    ns_short = {'biological_process': 'BP', 'molecular_function': 'MF', 'cellular_component': 'CC'}
    go_enrich['ns_short'] = go_enrich['namespace'].map(ns_short).fillna('')

    # Print top enriched terms
    sig = go_enrich[go_enrich['adj_p_value'] < 0.05]
    print(f"\n  Significant GO terms (adj.p < 0.05): {len(sig)}")

    for direction in ['up_in_lignin', 'down_in_lignin']:
        dir_sig = sig[sig['direction'] == direction].head(15)
        if len(dir_sig) > 0:
            label = 'Up in lignin' if direction == 'up_in_lignin' else 'Down in lignin'
            print(f"\n  Top GO terms enriched in [{label}]:")
            print(f"  {'GO ID':<12} {'NS':>3} {'Name':<45} {'n':>4} {'FE':>5} {'adj.p':>10}")
            print("  " + "-" * 85)
            for _, row in dir_sig.iterrows():
                print(f"  {row['go_id']:<12} {row['ns_short']:>3} "
                      f"{row['go_name'][:45]:<45} {row['count_in_set']:>4} "
                      f"{row['fold_enrichment']:>5.1f} {row['adj_p_value']:>10.2e}")

    de_df.drop('_go_set', axis=1, inplace=True)
    return go_enrich


def plot_go_enrichment(go_enrich_df, output_path):
    """Dot plot of top enriched GO terms (publication-style).

    Standard GO enrichment visualization: dot size = gene count,
    color = -log10(adj. p-value), separated by direction and namespace.
    """
    if go_enrich_df is None or len(go_enrich_df) == 0:
        return

    sig = go_enrich_df[go_enrich_df['adj_p_value'] < 0.05].copy()
    if len(sig) == 0:
        print("  [INFO] No significant GO terms for enrichment plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 10))

    for ax_idx, (direction, label) in enumerate([
        ('up_in_lignin', 'Enriched in M9+Lignin'),
        ('down_in_lignin', 'Enriched in M9')
    ]):
        ax = axes[ax_idx]
        dir_df = sig[sig['direction'] == direction].copy()

        if len(dir_df) == 0:
            ax.text(0.5, 0.5, 'No significant GO terms', ha='center', va='center',
                    transform=ax.transAxes, fontsize=12, color='grey')
            ax.set_title(label, fontsize=12, fontweight='bold')
            ax.set_axis_off()
            continue

        # Top 20 per namespace, then combine
        top_terms = []
        for ns in ['biological_process', 'molecular_function', 'cellular_component']:
            ns_df = dir_df[dir_df['namespace'] == ns].head(8)
            top_terms.append(ns_df)
        plot_df = pd.concat(top_terms)

        if len(plot_df) == 0:
            ax.set_axis_off()
            continue

        # Sort by namespace then fold enrichment
        ns_order = {'biological_process': 0, 'molecular_function': 1, 'cellular_component': 2}
        plot_df['ns_rank'] = plot_df['namespace'].map(ns_order)
        plot_df = plot_df.sort_values(['ns_rank', 'fold_enrichment'], ascending=[True, True])

        # Create labels: "GO name (BP/MF/CC)"
        labels = [f"{row['go_name'][:50]} ({row['ns_short']})" for _, row in plot_df.iterrows()]
        y_pos = np.arange(len(labels))

        neg_log_p = -np.log10(plot_df['adj_p_value'].clip(lower=1e-20))
        sizes = plot_df['count_in_set'].values

        # Normalize sizes for scatter
        size_min, size_max = sizes.min(), sizes.max()
        if size_min == size_max:
            scatter_sizes = np.full_like(sizes, 80, dtype=float)
        else:
            scatter_sizes = 30 + 200 * (sizes - size_min) / (size_max - size_min)

        color = '#B36A6A' if direction == 'up_in_lignin' else '#3F6FA0'
        scatter = ax.scatter(plot_df['fold_enrichment'].values, y_pos,
                             s=scatter_sizes, c=neg_log_p, cmap='YlOrRd',
                             edgecolors=color, linewidths=1.0, alpha=0.8,
                             vmin=1.3, vmax=max(neg_log_p.max(), 5))

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel('Fold enrichment', fontsize=10)
        ax.set_title(label, fontsize=12, fontweight='bold')
        ax.axvline(1, color='grey', linestyle='--', linewidth=0.5, alpha=0.5)

        # Add namespace separators
        prev_ns = None
        for i, (_, row) in enumerate(plot_df.iterrows()):
            if prev_ns is not None and row['namespace'] != prev_ns:
                ax.axhline(i - 0.5, color='grey', linestyle=':', linewidth=0.5, alpha=0.5)
            prev_ns = row['namespace']

        cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, pad=0.02)
        cbar.set_label('-log10(adj. p-value)', fontsize=8)

    # Add size legend
    fig.text(0.5, 0.02,
             'Dot size = number of proteins annotated with GO term',
             ha='center', fontsize=9, style='italic', color='grey')

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.suptitle('GO Term Enrichment Analysis (Fisher\'s exact test, BH-corrected)',
                 fontsize=13, fontweight='bold', y=0.98)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


# ==========================================================================
# Visualization (supplementary keyword-based)
# ==========================================================================
def plot_functional_categories(de_df, output_path):
    """Distribution of functional categories by up/down DE direction."""
    all_de = de_df[de_df['direction'] != 'ns'].copy()
    if len(all_de) == 0:
        return

    # Count per category per direction
    cat_dir_counts = defaultdict(lambda: defaultdict(int))
    for _, row in all_de.iterrows():
        cats = str(row.get('functional_category', 'Unclassified')).split(';')
        for cat in cats:
            if row['direction'] == 'up_in_lignin':
                cat_dir_counts[cat]['lignin_up'] += 1
            elif row['direction'] == 'down_in_lignin':
                cat_dir_counts[cat]['M9_up'] += 1

    # Sort by total count
    cats_sorted = sorted(cat_dir_counts.keys(),
                         key=lambda x: cat_dir_counts[x]['lignin_up'] + cat_dir_counts[x]['M9_up'])
    # Remove 'Unclassified' and keep top 20
    cats_sorted = [c for c in cats_sorted if c != 'Unclassified'][-20:]

    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(cats_sorted))
    lignin_counts = [cat_dir_counts[c]['lignin_up'] for c in cats_sorted]
    m9_counts = [cat_dir_counts[c]['M9_up'] for c in cats_sorted]

    ax.barh(y, lignin_counts, color='#B36A6A', label='Up in lignin', height=0.7)
    ax.barh(y, [-x for x in m9_counts], color='#3F6FA0', label='Down in lignin', height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(cats_sorted, fontsize=9)
    ax.set_xlabel('Number of DE proteins', fontsize=11)
    ax.set_title('Functional Category Distribution of DE Proteins', fontsize=13)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.legend(fontsize=10)
    sns.despine()

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_lignin_enzymes_heatmap(lignin_df, pg_matrix_df, output_path):
    """Expression heatmap of lignin-related enzymes."""
    if lignin_df is None or len(lignin_df) == 0 or pg_matrix_df is None:
        return

    # Filter to DE lignin enzymes
    de_lignin = lignin_df[lignin_df['direction'] != 'ns'].copy()
    if len(de_lignin) == 0:
        de_lignin = lignin_df.copy()
    if len(de_lignin) == 0:
        return

    # Limit to max 60 for readability
    if len(de_lignin) > 60:
        # Prioritize by FC
        de_lignin = de_lignin.sort_values('log2FC', key=abs, ascending=False, na_position='last').head(60)

    # Match to PG matrix
    sample_cols = [c for c in pg_matrix_df.columns if any(sid in os.path.basename(str(c)) for sid in SAMPLE_GROUPS)]
    matched_pgs = [pg for pg in de_lignin['protein_group'] if pg in pg_matrix_df.index]

    if len(matched_pgs) < 2:
        print("  [INFO] Too few lignin enzymes matched to PG matrix for heatmap")
        return

    data = pg_matrix_df.loc[matched_pgs, sample_cols].copy().replace(0, np.nan)
    data_log2 = np.log2(data)
    data_z = data_log2.subtract(data_log2.mean(axis=1), axis=0).divide(data_log2.std(axis=1), axis=0)
    data_z = data_z.fillna(0)

    # Create readable labels
    row_labels = []
    for pg in matched_pgs:
        desc_row = de_lignin[de_lignin['protein_group'] == pg].iloc[0]
        desc = str(desc_row['description'])[:45]
        strain = str(desc_row['strain_name'])[:12]
        row_labels.append(f"{strain} | {desc}")

    data_z.index = row_labels

    # Column labels
    col_labels = {}
    for c in sample_cols:
        basename = os.path.basename(str(c)).replace('.d', '')
        for sid, cond in SAMPLE_GROUPS.items():
            if sid in basename:
                m = re.search(r'_Q(\d+)$', sid)
                qlabel = f"Q{m.group(1)}" if m else sid
                col_labels[c] = f"{qlabel}_{cond}"
                break
    data_z = data_z.rename(columns=col_labels)

    col_colors = ['#3F6FA0' if 'M9_lignin' not in str(c) else '#B36A6A' for c in data_z.columns]

    fig_height = max(6, len(matched_pgs) * 0.3)
    try:
        g = sns.clustermap(data_z, cmap=NORD_CMAP, center=0,
                           figsize=(10, fig_height),
                           col_colors=col_colors,
                           row_cluster=True, col_cluster=True,
                           yticklabels=True, xticklabels=True,
                           linewidths=0.2, linecolor='white',
                           cbar_kws={'label': 'Z-score'})
        g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), fontsize=8, rotation=45, ha='right')
        g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=6)
        g.fig.suptitle('Lignin-Related Enzyme Expression', fontsize=14, y=1.02)
        g.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {output_path}")
    except Exception as e:
        print(f"  [WARNING] Could not create heatmap: {e}")


def plot_strain_function_bubble(de_df, output_path):
    """Strain-functional category bubble plot."""
    all_de = de_df[de_df['direction'] != 'ns'].copy()
    if len(all_de) == 0:
        return

    # Build strain x category matrix
    strain_cat = defaultdict(lambda: defaultdict(int))
    for _, row in all_de.iterrows():
        strain = str(row.get('strain_name', 'unknown'))
        cats = str(row.get('functional_category', 'Unclassified')).split(';')
        for cat in cats:
            if cat != 'Unclassified':
                strain_cat[strain][cat] += 1

    if not strain_cat:
        return

    # Build DataFrame
    all_cats = sorted(set(c for s in strain_cat.values() for c in s))
    all_strains = sorted(strain_cat.keys())

    # Keep only categories with >= 5 proteins total
    cat_totals = {c: sum(strain_cat[s].get(c, 0) for s in all_strains) for c in all_cats}
    top_cats = [c for c, t in sorted(cat_totals.items(), key=lambda x: -x[1]) if t >= 5][:15]

    if len(top_cats) < 2:
        return

    matrix = pd.DataFrame(0, index=all_strains, columns=top_cats)
    for s in all_strains:
        for c in top_cats:
            matrix.loc[s, c] = strain_cat[s].get(c, 0)

    fig, ax = plt.subplots(figsize=(14, 8))

    for i, strain in enumerate(matrix.index):
        for j, cat in enumerate(matrix.columns):
            val = matrix.loc[strain, cat]
            if val > 0:
                ax.scatter(j, i, s=val * 8, c='#B36A6A', alpha=0.6, edgecolors='black', linewidths=0.3)
                if val >= 5:
                    ax.text(j, i, str(val), ha='center', va='center', fontsize=6)

    ax.set_xticks(range(len(top_cats)))
    ax.set_xticklabels(top_cats, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(all_strains)))
    ax.set_yticklabels(all_strains, fontsize=9)
    ax.set_title('Strain x Functional Category (DE proteins)', fontsize=13)
    ax.set_xlim(-0.5, len(top_cats) - 0.5)
    ax.set_ylim(-0.5, len(all_strains) - 0.5)
    ax.grid(True, alpha=0.2)
    sns.despine()

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_aromatic_metabolism_detail(de_df, output_path):
    """Strain distribution of lignin/aromatic compound metabolism proteins (detailed)."""
    # Filter to aromatic metabolism category
    aromatic_mask = de_df['functional_category'].str.contains('Aromatic compound metabolism', na=False)
    aromatic_de = de_df[aromatic_mask & (de_df['direction'] != 'ns')].copy()

    if len(aromatic_de) < 3:
        print("  [INFO] Too few aromatic metabolism DE proteins for detail plot")
        return

    # Group by strain and direction
    strain_dir = aromatic_de.groupby(['strain_name', 'direction']).size().unstack(fill_value=0)
    for col in ['up_in_lignin', 'down_in_lignin']:
        if col not in strain_dir.columns:
            strain_dir[col] = 0

    strain_dir = strain_dir.sort_values('up_in_lignin', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    y = np.arange(len(strain_dir))
    bar_h = 0.65

    ax.barh(y, strain_dir['up_in_lignin'], color='#B36A6A', label='Up in lignin', height=bar_h)
    ax.barh(y, -strain_dir['down_in_lignin'], color='#3F6FA0', label='Down in lignin', height=bar_h)

    ax.set_yticks(y)
    ax.set_yticklabels(strain_dir.index, fontsize=9)
    ax.set_xlabel('Number of aromatic metabolism DE proteins', fontsize=11)
    ax.set_title('Aromatic Compound Metabolism: DE Proteins by Strain', fontsize=13)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.legend(fontsize=9, loc='lower right')
    sns.despine()

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


# ==========================================================================
# Main
# ==========================================================================
def main():
    print("=" * 70)
    print("Functional Annotation & Lignin Enzyme Analysis v1.0")
    print("11-Strain Lignin Degradation Consortium")
    print("=" * 70)

    os.makedirs(FIG_DIR, exist_ok=True)

    # Load data
    print("\n[LOAD] Loading data...")
    de_df = pd.read_csv(DE_RESULTS, sep='\t')
    print(f"  DE analysis: {len(de_df):,} protein groups")

    pg_matrix = pd.read_csv(PG_MATRIX, sep='\t', index_col=0)
    print(f"  PG matrix: {len(pg_matrix):,} protein groups")

    # Build description maps
    desc_map = load_fasta_descriptions()
    print(f"  FASTA descriptions: {len(desc_map):,}")

    # PG matrix 'First.Protein.Description' column
    pg_desc_map = {}
    if 'First.Protein.Description' in pg_matrix.columns:
        for idx, row in pg_matrix.iterrows():
            val = row.get('First.Protein.Description', '')
            if pd.notna(val) and str(val) not in ('nan', 'NaN', ''):
                pg_desc_map[str(idx)] = str(val)
        print(f"  PG matrix descriptions: {len(pg_desc_map):,} (non-empty)")

    # Load UniProt annotations (if available)
    uniprot_annot = load_uniprot_annotations()

    # Step 1: Annotate (merge FASTA + PG matrix + UniProt)
    de_df = annotate_de_proteins(de_df, desc_map, pg_desc_map, uniprot_annot)

    # Step 2: Functional classification
    de_df = classify_functional_categories(de_df)

    # Step 3: Lignin enzyme identification
    lignin_df = identify_lignin_enzymes(de_df)

    # Step 4a: Keyword-based enrichment (supplementary)
    enrich_df = functional_enrichment_analysis(de_df)

    # Step 4b: GO enrichment analysis (primary)
    go_terms = parse_go_obo(GO_OBO_FILE)
    if go_terms:
        print(f"  GO OBO loaded: {len(go_terms):,} terms")
    go_enrich_df = go_enrichment_analysis(de_df, go_terms)

    # Save results
    print("\n" + "=" * 60)
    print("[SAVE] Saving results")
    print("=" * 60)
    de_df.to_csv(os.path.join(RESULTS_DIR, "functional_annotation.tsv"), sep='\t', index=False)
    print(f"  Saved: functional_annotation.tsv ({len(de_df):,} rows)")

    if lignin_df is not None and len(lignin_df) > 0:
        lignin_df.to_csv(os.path.join(RESULTS_DIR, "lignin_enzymes.tsv"), sep='\t', index=False)
        print(f"  Saved: lignin_enzymes.tsv ({len(lignin_df):,} rows)")

    if enrich_df is not None:
        enrich_df.to_csv(os.path.join(RESULTS_DIR, "functional_enrichment.tsv"), sep='\t', index=False)
        print(f"  Saved: functional_enrichment.tsv ({len(enrich_df):,} rows)")

    if go_enrich_df is not None:
        go_enrich_df.to_csv(os.path.join(RESULTS_DIR, "go_enrichment.tsv"), sep='\t', index=False)
        print(f"  Saved: go_enrichment.tsv ({len(go_enrich_df):,} rows)")

    # Figures
    print("\n" + "=" * 60)
    print("[PLOT] Generating figures")
    print("=" * 60)
    plot_go_enrichment(go_enrich_df, os.path.join(FIG_DIR, "go_enrichment.pdf"))
    plot_functional_categories(de_df, os.path.join(FIG_DIR, "functional_categories.pdf"))
    plot_lignin_enzymes_heatmap(lignin_df, pg_matrix, os.path.join(FIG_DIR, "lignin_enzymes_heatmap.pdf"))
    plot_strain_function_bubble(de_df, os.path.join(FIG_DIR, "strain_function_bubble.pdf"))
    plot_aromatic_metabolism_detail(de_df, os.path.join(FIG_DIR, "aromatic_metabolism_detail.pdf"))

    # Summary
    print("\n" + "=" * 70)
    print("BIOLOGICAL HIGHLIGHTS")
    print("=" * 70)

    # Key finding 1: Which strains contribute most lignin enzymes
    if lignin_df is not None and len(lignin_df) > 0:
        lignin_up = lignin_df[lignin_df['direction'] == 'up_in_lignin']
        if len(lignin_up) > 0:
            print(f"\n  1. Lignin enzymes upregulated/specific to M9+lignin: {len(lignin_up)}")
            top_strains = lignin_up['strain_name'].value_counts().head(5)
            for s, c in top_strains.items():
                print(f"     {s}: {c} enzymes")

    # Key finding 2: Aromatic metabolism
    aromatic_mask = de_df['functional_category'].str.contains('Aromatic compound metabolism', na=False)
    aromatic_de = de_df[aromatic_mask & (de_df['direction'] != 'ns')]
    if len(aromatic_de) > 0:
        n_up = aromatic_de['direction'].eq('up_in_lignin').sum()
        n_down = aromatic_de['direction'].eq('down_in_lignin').sum()
        print(f"\n  2. Aromatic compound metabolism DE proteins: {len(aromatic_de)}")
        print(f"     Up in lignin: {n_up}, Down in lignin: {n_down}")

    # Key finding 3: Sporulation
    spore_mask = de_df['functional_category'].str.contains('Sporulation', na=False)
    spore_de = de_df[spore_mask & (de_df['direction'] != 'ns')]
    if len(spore_de) > 0:
        n_up = spore_de['direction'].eq('up_in_lignin').sum()
        n_down = spore_de['direction'].eq('down_in_lignin').sum()
        print(f"\n  3. Sporulation-related DE proteins: {len(spore_de)}")
        print(f"     Up in lignin: {n_up}, Down in lignin: {n_down}")

    # Key finding 4: Stress response
    stress_mask = de_df['functional_category'].str.contains('Chaperone|Oxidative stress', na=False)
    stress_de = de_df[stress_mask & (de_df['direction'] != 'ns')]
    if len(stress_de) > 0:
        n_up = stress_de['direction'].eq('up_in_lignin').sum()
        n_down = stress_de['direction'].eq('down_in_lignin').sum()
        print(f"\n  4. Chaperone/Stress response DE proteins: {len(stress_de)}")
        print(f"     Up in lignin: {n_up}, Down in lignin: {n_down}")

    print(f"\n" + "=" * 70)
    print("Functional analysis complete!")
    print(f"Results: {RESULTS_DIR}")
    print(f"=" * 70)


if __name__ == "__main__":
    main()
