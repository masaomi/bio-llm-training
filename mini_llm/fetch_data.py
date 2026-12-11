"""Download the pretraining corpus from UniProt (standard library only).

Reviewed bacterial proteins, 50-300 residues, annotated as either cytoplasmic
or membrane-associated (same location terms as ../cytoplasm_membrane_data).
The 120 proteins of the course dataset are removed so they stay held out.

    python fetch_data.py            # writes data/corpus.tsv  (label <TAB> sequence)
"""
import csv
import gzip
import pathlib
import random
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).parent
OUT = HERE / "data" / "corpus.tsv"
COURSE = HERE.parent / "cytoplasm_membrane_data" / "proteins.csv"
LOCATIONS = {"cyto": ("SL-0086", "SL-0162"), "memb": ("SL-0162", "SL-0086")}
MAX_PER_CLASS = 60_000
AMINO = set("ACDEFGHIKLMNPQRSTVWY")


def fetch(include, exclude):
    query = (
        f"(taxonomy_id:2) AND (reviewed:true) AND (length:[50 TO 300]) "
        f"AND (cc_scl_term:{include}) AND NOT (cc_scl_term:{exclude})"
    )
    url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(
        {"query": query, "format": "tsv", "fields": "accession,sequence", "compressed": "true"}
    )
    with urllib.request.urlopen(url, timeout=600) as r:
        text = gzip.decompress(r.read()).decode()
    rows = [line.split("\t") for line in text.splitlines()[1:]]
    return [(a, s) for a, s in rows if set(s) <= AMINO]


def main():
    held_out = {r["accession"] for r in csv.DictReader(open(COURSE))}
    held_out_seqs = {r["sequence"] for r in csv.DictReader(open(COURSE))}
    rng = random.Random(42)
    seen, out = set(), []
    for label, (inc, exc) in LOCATIONS.items():
        rows = fetch(inc, exc)
        print(label, "downloaded", len(rows))
        rng.shuffle(rows)
        kept = 0
        for acc, seq in rows:
            if acc in held_out or seq in held_out_seqs or seq in seen:
                continue
            seen.add(seq)
            out.append((label, seq))
            kept += 1
            if kept == MAX_PER_CLASS:
                break
        print(label, "kept", kept)
    rng.shuffle(out)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(f"{l}\t{s}\n" for l, s in out))
    print("wrote", OUT, len(out), "sequences,", sum(len(s) for _, s in out), "residues")


if __name__ == "__main__":
    main()
