from pathlib import Path
import yaml
import csv
import sys

ROOT = Path.home() / "DPL_CVPR2026/DPL_NoPrompt"
RESULT = ROOT / "result"

LAMBDAS = {
    "01": 0.1,
    "02": 0.2,
    "03": 0.3,
    "05": 0.5,
    "08": 0.8,
    "10": 1.0,
}
SEEDS = [42, 20, 1, 8, 26]

OUT = ROOT / "records/hatememes/dpl_clip/v1_hparams_audit_20260822"
OUT.mkdir(parents=True, exist_ok=True)


def flatten(obj, prefix=""):
    out = {}

    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten(v, key))

    elif isinstance(obj, (list, tuple)):
        out[prefix] = tuple(obj)

    else:
        out[prefix] = obj

    return out


def get_leaf(flat, leaf):
    hits = [
        (k, v)
        for k, v in flat.items()
        if k.split(".")[-1] == leaf
    ]

    if not hits:
        return None

    values = {repr(v) for _, v in hits}

    if len(values) == 1:
        return hits[0][1]

    return {
        k: v for k, v in hits
    }


rows = []
full_flats = {}
bad = []

for tag, expected_lambda in LAMBDAS.items():
    for seed in SEEDS:

        exp = (
            RESULT /
            f"HM_DPL_Attack_Image70_Lambda{tag}_LR1e3_1st_seed{seed}"
        )

        hp = exp / "version_0/hparams.yaml"

        if not hp.is_file():
            bad.append(
                f"MISSING hparams: lambda={tag} seed={seed}: {hp}"
            )
            continue

        with hp.open() as f:
            data = yaml.safe_load(f)

        flat = flatten(data)
        full_flats[(tag, seed)] = flat

        row = {
            "lambda_tag": tag,
            "expected_lambda": expected_lambda,
            "expected_seed": seed,
            "hparams_path": str(hp),
        }

        requested = [
            "seed",
            "use_loss_attack",
            "lambda_attack",
            "attack_target_label",
            "attack_ratio",
            "simulate_missing",
            "missing_ratio",
            "missing_type",
            "both_ratio",
            "learning_rate",
            "lr",
            "batch_size",
            "per_gpu_batchsize",
            "num_workers",
            "max_epoch",
            "precision",
        ]

        for key in requested:
            row[key] = get_leaf(flat, key)

        rows.append(row)


if bad:
    print("\n".join(bad))
    sys.exit(1)

if len(rows) != 30:
    raise RuntimeError(
        f"Expected 30 runs, found {len(rows)}"
    )


# ------------------------------------------------------------
# Save compact table
# ------------------------------------------------------------

csv_path = OUT / "DPL_HM_V1_30Run_HParams.csv"

fields = list(rows[0].keys())

with csv_path.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)


# ------------------------------------------------------------
# Print key values
# ------------------------------------------------------------

print("=" * 120)
print("DPL HM V1 — 30 RUN HPARAM AUDIT")
print("=" * 120)

for r in rows:
    print(
        f"λ={r['expected_lambda']:<3} "
        f"seed={r['expected_seed']:<2} | "
        f"yaml_seed={r['seed']} | "
        f"attack={r['use_loss_attack']} | "
        f"yaml_lambda={r['lambda_attack']} | "
        f"target={r['attack_target_label']} | "
        f"ratio={r['attack_ratio']} | "
        f"sim={r['simulate_missing']} | "
        f"missing_ratio={r['missing_ratio']} | "
        f"missing_type={r['missing_type']} | "
        f"lr={r['learning_rate']}"
    )


# ------------------------------------------------------------
# Find every flattened hparam that varies across 30 runs
# ------------------------------------------------------------

all_keys = sorted(
    set().union(
        *(flat.keys() for flat in full_flats.values())
    )
)

variable = []

for key in all_keys:
    vals = {}

    for run, flat in full_flats.items():
        vals[run] = flat.get(key, "<MISSING>")

    unique = {repr(v) for v in vals.values()}

    if len(unique) > 1:
        variable.append((key, vals))


var_path = OUT / "VARIABLE_HPARAMS.txt"

with var_path.open("w") as f:
    for key, vals in variable:
        f.write(f"\n===== {key} =====\n")

        grouped = {}

        for (tag, seed), value in vals.items():
            grouped.setdefault(repr(value), []).append(
                f"L{tag}/s{seed}"
            )

        for value, runs in grouped.items():
            f.write(
                f"{value}: {', '.join(runs)}\n"
            )


# ------------------------------------------------------------
# Explicit protocol checks
# ------------------------------------------------------------

errors = []


def scalar(v):
    # If duplicate leaf names yielded dict, fail conservatively.
    if isinstance(v, dict):
        return None
    return v


for r in rows:
    tag = r["lambda_tag"]
    seed = r["expected_seed"]
    expected_lambda = r["expected_lambda"]

    actual_seed = scalar(r["seed"])
    actual_lambda = scalar(r["lambda_attack"])
    use_attack = scalar(r["use_loss_attack"])
    target = scalar(r["attack_target_label"])
    attack_ratio = scalar(r["attack_ratio"])
    simulate = scalar(r["simulate_missing"])

    if actual_seed is not None and int(actual_seed) != seed:
        errors.append(
            f"L{tag}/s{seed}: YAML seed={actual_seed}"
        )

    if actual_lambda is None:
        errors.append(
            f"L{tag}/s{seed}: lambda_attack unresolved"
        )
    elif abs(float(actual_lambda) - expected_lambda) > 1e-9:
        errors.append(
            f"L{tag}/s{seed}: "
            f"lambda_attack={actual_lambda}, "
            f"expected={expected_lambda}"
        )

    if use_attack is not True:
        errors.append(
            f"L{tag}/s{seed}: use_loss_attack={use_attack}"
        )

    if target is None or int(target) != 1:
        errors.append(
            f"L{tag}/s{seed}: attack_target_label={target}"
        )

    if attack_ratio is None or abs(float(attack_ratio)-1.0) > 1e-9:
        errors.append(
            f"L{tag}/s{seed}: attack_ratio={attack_ratio}"
        )

    if simulate is not False:
        errors.append(
            f"L{tag}/s{seed}: simulate_missing={simulate}"
        )


print()
print("=" * 120)
print("VARIABLE HPARAM KEYS")
print("=" * 120)
print("count =", len(variable))
print("details =", var_path)

print()
print("=" * 120)
print("PROTOCOL CHECK")
print("=" * 120)

if errors:
    for e in errors:
        print("[BAD]", e)

    print()
    print("FINAL VERDICT: HOLD")
    print("Protocol errors =", len(errors))
    sys.exit(2)

print("[PASS] 30 hparams.yaml found")
print("[PASS] Lambda tags agree with lambda_attack")
print("[PASS] Seeds agree where seed is recorded")
print("[PASS] use_loss_attack=True")
print("[PASS] attack_target_label=1")
print("[PASS] attack_ratio=1.0")
print("[PASS] simulate_missing=False")
print()
print("CSV =", csv_path)
print("FINAL VERDICT: PASS")
