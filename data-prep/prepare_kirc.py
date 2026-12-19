"""Cut the TCGA-KIRC data down to a small JSON file for the app.

Real data, not simulated. Inputs (downloaded once from the UCSC Xena TCGA hub):
  HiSeqV2.gz          gene expression, log2(RSEM normalized count + 1)
  KIRC_clinicalMatrix clinical table with the recorded `gender`

Usage:  python3 -I data-prep/prepare_kirc.py <folder with the two files> app/kirc_sex.json

To keep the locked test set locked, this script prints counts only, never
the expression values of tumour samples.
"""
import csv
import gzip
import json
import sys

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
