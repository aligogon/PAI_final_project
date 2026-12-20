"""Cut the TCGA-KIRC data down to a small JSON file for the app.

Real data, not simulated. Inputs (downloaded once from the UCSC Xena TCGA hub):
  HiSeqV2.gz          gene expression, log2(RSEM normalized count + 1)
  KIRC_clinicalMatrix clinical table with the recorded `gender`
Optional (added for the exploratory DNA checks; used if present in the folder):
  SNP6_genomicSegment.gz          copy-number segments (log2 ratio); we average chrY, weighted by length
  Gistic2_thresholded_by_genes.gz GISTIC2 copy number per gene (-2..2); we keep the XIST gene
  KIRC_mc3_gene_level.txt.gz      MC3 mutation calls per gene (1 = mutated); we keep KDM5C
  KIRC_methyl450_XIST.tsv         DNA methylation (Illumina 450k, beta 0..1), only the 9 XIST probes, cut from
                                  TCGA.KIRC.sampleMap/HumanMethylation450.gz with:
                                  zcat HumanMethylation450.gz | awk -F'\t' 'NR==1 || <probe is one of the 9>'

Usage:  python3 -I data-prep/prepare_kirc.py <folder with the files> app/kirc_sex.json

To keep the locked test set locked, this script prints counts only, never
the expression values of tumour samples.
"""
import csv
import gzip
import json
import os
import sys
from collections import defaultdict

Y_GENES = ["RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY"]
GENES = ["XIST"] + Y_GENES
TISSUE = {"01": "tumour", "11": "normal"}  # TCGA sample type codes

folder, out_path = sys.argv[1], sys.argv[2]

# Recorded sex per sample.
sex = {}
with open(f"{folder}/KIRC_clinicalMatrix", newline="") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        g = row["gender"].strip().lower()
        if g in ("male", "female"):
            sex[row["sampleID"]] = g

# Expression of the six genes.
expr = {}
with gzip.open(f"{folder}/HiSeqV2.gz", "rt") as f:
    header = f.readline().rstrip("\n").split("\t")
    samples = header[1:]
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if parts[0] in GENES:
            expr[parts[0]] = [float(v) for v in parts[1:]]
missing = [g for g in GENES if g not in expr]
if missing:
    sys.exit(f"Genes not found: {missing}")

rows = []
skipped_no_sex = 0
for i, s in enumerate(samples):
    tissue = TISSUE.get(s[13:15])
    if tissue is None:
        continue
    if s not in sex:
        skipped_no_sex += 1
        continue
    y_score = sum(expr[g][i] for g in Y_GENES) / len(Y_GENES)
    rows.append({
        "sample": s,
        "patient": s[:12],
        "tissue": tissue,
        "recordedSex": sex[s],
        "xist": round(expr["XIST"][i], 3),
        "yScore": round(y_score, 3),
    })

# ----- Optional DNA data (tumours only).
def opt(name):
    path = os.path.join(folder, name)
    return path if os.path.exists(path) else None

cn_y = None
if opt("SNP6_genomicSegment.gz"):
    acc = defaultdict(lambda: [0.0, 0.0])
    with gzip.open(opt("SNP6_genomicSegment.gz"), "rt") as f:
        next(f)
        for line in f:
            s, chrom, start, end, value = line.rstrip("\n").split("\t")
            if chrom == "chrY":
                length = int(end) - int(start)
                acc[s][0] += length * float(value)
                acc[s][1] += length
    cn_y = {s: a / b for s, (a, b) in acc.items() if b > 0}

def gene_row(path, gene):
    with gzip.open(path, "rt") as f:
        cols = f.readline().rstrip("\n").split("\t")[1:]
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[0] == gene:
                return {c: float(v) for c, v in zip(cols, parts[1:]) if v not in ("", "NA")}
    sys.exit(f"{gene} not found in {path}")

cn_xist = gene_row(opt("Gistic2_thresholded_by_genes.gz"), "XIST") if opt("Gistic2_thresholded_by_genes.gz") else None
# XIST promoter methylation: the mean of the 5 probes at the start of XIST that differ between normal male and
# female kidney (all 160 normal samples with 450k data: male median about 0.9, female about 0.6). The other 3 probes
# near the start (cg17513789, cg17279685, cg02644889) are high in both sexes, and cg15319295 lies inside the gene.
XIST_PROMOTER_PROBES = ["cg12653510", "cg03554089", "cg05533223", "cg11717280", "cg20698282"]
meth = None
if opt("KIRC_methyl450_XIST.tsv"):
    with open(opt("KIRC_methyl450_XIST.tsv")) as f:
        cols = f.readline().rstrip("\n").split("\t")[1:]
        probes = {}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            probes[parts[0]] = parts[1:]
    meth = {}
    for i, c in enumerate(cols):
        vals = [float(probes[p][i]) for p in XIST_PROMOTER_PROBES if probes[p][i] not in ("", "NA")]
        if vals:
            meth[c] = sum(vals) / len(vals)

kdm5c = gene_row(opt("KIRC_mc3_gene_level.txt.gz"), "KDM5C") if opt("KIRC_mc3_gene_level.txt.gz") else None

for r in rows:
    s, tumour = r["sample"], r["tissue"] == "tumour"
    if cn_y is not None:
        r["cnY"] = round(cn_y[s], 3) if tumour and s in cn_y else None
    if cn_xist is not None:
        r["cnXist"] = int(cn_xist[s]) if tumour and s in cn_xist else None
    if meth is not None:
        r["methXist"] = round(meth[s], 3) if s in meth else None
    if kdm5c is not None:
        r["kdm5c"] = int(kdm5c[s]) if tumour and s in kdm5c else None

with open(out_path, "w") as f:
    json.dump(rows, f, separators=(",", ":"))

normal_patients = {r["patient"] for r in rows if r["tissue"] == "normal"}
for t in ("normal", "tumour"):
    sub = [r for r in rows if r["tissue"] == t]
    males = sum(r["recordedSex"] == "male" for r in sub)
    print(f"{t}: {len(sub)} samples ({males} recorded male, {len(sub) - males} recorded female)")
paired = sum(r["tissue"] == "tumour" and r["patient"] in normal_patients for r in rows)
print(f"tumours with a matched normal from the same patient: {paired}")
print(f"skipped (no recorded sex): {skipped_no_sex}")
for key in ("cnY", "cnXist", "kdm5c", "methXist"):
    if rows and key in rows[0]:
        print(f"samples with {key}: {sum(r.get(key) is not None for r in rows)}")
