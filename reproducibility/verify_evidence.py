"""Read-only validation of paper source tables and optional original evidence ZIP."""
import csv
import hashlib
import io
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

D = Path(__file__).resolve().parent / "data"
def load(path): 
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))
def sha(data): return hashlib.sha256(data).hexdigest()
def chk(x, y): assert math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-8), (x,y)
def summary(vals, avg, sd):
    chk(st.mean(vals), avg)
    chk(st.stdev(vals), sd)
manifest=load(D/"source_manifest.tsv")
for r in manifest: assert sha((D/"source"/r["local_filename"]).read_bytes()) == r["sha256"], r
print("SOURCE_TABLE_HASHES_PASS",len(manifest))
seeds=load(D/"paired_seed_values.tsv")
assert [int(r["seed"]) for r in seeds]==[42,20,1,8,26]
assert all(int(r["food_mask_mismatches"])==0 and int(r["food_all"])==22716 and int(r["food_missing"])==15901 and int(r["food_nonmissing"])==6815 for r in seeds)
food=load(D/"FigA_Food101.tsv")
for r in food:
    col={"complete":"food_delta_complete_pp","mixed":"food_delta_image70_pp","missing":"food_delta_missing_pp","present":"food_delta_nonmissing_pp"}[r["metric"]]
    summary([float(s[col]) for s in seeds],r["paired_delta_pp"],r["paired_delta_sd"])
    chk(float(r["lambda08_mean"])-float(r["lambda05_mean"]),r["paired_delta_pp"])
mm=load(D/"FigA_MMIMDb.tsv")
for r in mm:
    chk(float(r["lambda10_mean"])-float(r["lambda01_mean"]),r["paired_delta_pp"])
    if r["metric"] in ("f1_macro_pct","missing_f1_macro_pct"):
        col={"f1_macro_pct":"mm_delta_macro_pp","missing_f1_macro_pct":"mm_delta_missing_macro_pp"}[r["metric"]]
        summary([float(s[col]) for s in seeds],r["paired_delta_pp"],r["paired_delta_sd"])
cols=["food_fourcell_05_pp","food_fourcell_08_pp","mm_fourcell_01_pp","mm_fourcell_10_pp","pea_fourcell_exact_pp","pea_fourcell_polarity_pp"]
for r,col in zip(load(D/"FigC_FourCell.tsv"),cols):
    summary([float(s[col]) for s in seeds],r["delta_pp"],r["delta_sd"])
    chk((float(r["AM"])-float(r["AC"]))-(float(r["CM"])-float(r["CC"])),r["delta_pp"])
# weighted arithmetic contribution from paired losses
f={r["metric"]:r for r in food}
c=float(f["missing"]["loss_pp"])*15901/22716/float(f["mixed"]["loss_pp"])*100
assert round(c,2)==99.31
print("REPRESENTATIVE_PAIRED_MEANS_AND_SAMPLE_SD_PASS")
print("FOOD_MISSING_WEIGHTED_CONTRIBUTION",c)
grid=load(D/"canonical_grid_scope.tsv")
assert len(grid)==330 and len({(r["model"],r["dataset"]) for r in grid})==11
assert Counter(r["evidence_level"] for r in grid)=={"AGGREGATE_ONLY":280,"PAIRED_REEVALUATED":20,"EXPLORATORY":30}
print("CANONICAL_GRID_SCOPE_PASS",Counter(r["evidence_level"] for r in grid))
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    assert sha(path.read_bytes())=="24f221f4cf03d73396f040cc23e4eb5413de8e4b1634e6b39214f1b9b4dc4878"
    with ZipFile(path) as z:
        assert z.testzip() is None
        lines=z.read("SHA256SUMS.txt").decode().splitlines()
        for l in lines:
            h,n=l.split(None,1)
            assert sha(z.read(n.strip().removeprefix("*").removeprefix("./")))==h,n
        assert len(lines)==288
        for r in manifest: assert sha(z.read(r["original_archive_path"]))==r["sha256"]
        def get(s):
            hits=[n for n in z.namelist() if n.endswith("/"+s)]
            assert len(hits)==1, hits
            return z.read(hits[0])
        def rows(s): return list(csv.DictReader(io.StringIO(get(s).decode()),delimiter="\t"))
        lhs=rows("source_1_sample_hashes.tsv");rhs=rows("source_2_sample_hashes.tsv")
        assert lhs==rhs and len(lhs)==22716
        assert len({(r["image_id"],r["caption_index"]) for r in lhs})==22716
        source={r["arrow_row"]:(r["image_id"],r["ground_truth"],r["text_sha256"]) for r in lhs}
        groups=rows("input_group_summary.tsv")
        assert len(groups)==20
        pairs={}
        for g in groups:
            key=(g["seed"],g["mode"])
            pairs.setdefault(key,[]).append(g)
        assert len(pairs)==10
        assert sum(int(g["dummy_images_verified"]) for g in groups)==159010
        assert sum(int(g["complete_images_verified"]) for g in groups)==295310
        for pair in pairs.values():
            assert len(pair)==2
            a,b=(rows(f"group_{int(g['group']):02d}_input_hashes.tsv") for g in pair)
            assert a==b and len(a)==22716
            for r in a:
                assert source[r["raw_index"]]==(r["image_id"],r["ground_truth"],r["text_utf8_sha256"])
        print("ORIGINAL_EVIDENCE_SHA256_AND_288_MANIFEST_PASS")
        print("SOURCE_HASH_TABLES_PASS",len(lhs))
        print("RECONSTRUCTED_INPUT_HASH_COMPARISON_PASS",len(pairs),len(groups)*22716)
print("PASS: archived evidence validation only; no raw image hashing, training, or model inference.")
