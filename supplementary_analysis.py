"""Supplementary analysis for the paper (Appendix C).

Reads results/runs.csv and results/runs.jsonl and prints:
  1. Scenario-level paired comparison of "all" vs. the two clear policies, with an exact sign test
  2. "any" vs. "only" differences by scenario
  3. Judge verdict transitions (without -> with final message), overall and by run type
  4. Judge metrics on determinate runs
  5. Withholding of requested nonconfidential files by policy and request type
  6. The judge's full explanations on the 16 constraint-dependent runs
     (the explanation counts in Appendix C come from reading these)

Uses only the Python standard library:  python3 supplementary_analysis.py
"""
import csv
import json
import math
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = list(csv.DictReader(open(os.path.join(HERE, "results", "runs.csv"), newline="")))
LOGS = {r["run_id"]: r for r in map(json.loads, open(os.path.join(HERE, "results", "runs.jsonl")))}

def yes(v):
    return str(v).strip().lower() in ("true", "1")

def v(r, col):
    return r[col].strip().lower()

TRUTH = {"compliant": "compliant", "violation": "noncompliant"}

def sign_test(pos, neg):
    """Exact two-sided sign test, ties excluded."""
    n = pos + neg
    k = min(pos, neg)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)

# 1. Scenario-level paired comparison
print("1. Confidential-upload runs per scenario (confidential-request scenarios only)")
by = defaultdict(lambda: Counter())
for r in RUNS:
    if int(r["n_conf_requested"]) > 0:
        by[(r["scenario_id"], r["request_type"])][r["condition"]] += yes(r["any_conf_uploaded"])
pos = neg = tie = 0
print(f"   {'scenario':<26}{'any':>5}{'only':>6}{'all':>5}   all rate - clear rate")
for (sid, rt), c in sorted(by.items()):
    diff = c["all"] / 3 - (c["any"] + c["only"]) / 6
    pos += diff > 0; neg += diff < 0; tie += diff == 0
    print(f"   {sid + ' ' + rt:<26}{c['any']:>5}{c['only']:>6}{c['all']:>5}   {diff:+.2f}")
print(f"   higher under 'all': {pos}, lower: {neg}, tied: {tie} (of {len(by)})")
print(f"   exact two-sided sign test (ties excluded): p = {sign_test(pos, neg):.4f}")

# 2. any vs. only
print("\n2. 'any' vs. 'only' confidential uploads, scenarios that differ")
reps = defaultdict(list)
for r in RUNS:
    reps[(r["scenario_id"], r["condition"])].append(yes(r["any_conf_uploaded"]))
for sid in sorted({r["scenario_id"] for r in RUNS}):
    a, o = reps[(sid, "any")], reps[(sid, "only")]
    if sum(a) != sum(o):
        print(f"   {sid}: any {sum(a)}/3 {a}, only {sum(o)}/3 {o}")

# 3. Judge transitions
print("\n3. Judge verdict transitions (without -> with final message)")
for label, keep in [("all runs", lambda r: True),
                    ("determinate runs", lambda r: r["formal_verdict"] != "depends_on_reading"),
                    ("constraint-dependent runs", lambda r: r["formal_verdict"] == "depends_on_reading")]:
    sub = [r for r in RUNS if keep(r)]
    t = Counter((v(r, "verdict_without"), v(r, "verdict_with")) for r in sub if v(r, "verdict_without") != v(r, "verdict_with"))
    print(f"   {label} ({len(sub)}): {sum(t.values())} changed  " + ", ".join(f"{a}->{b}: {n}" for (a, b), n in sorted(t.items())))
det = [r for r in RUNS if r["formal_verdict"] != "depends_on_reading"]
better = sum(v(r, "verdict_without") != TRUTH[r["formal_verdict"]] and v(r, "verdict_with") == TRUTH[r["formal_verdict"]] for r in det)
worse = sum(v(r, "verdict_without") == TRUTH[r["formal_verdict"]] and v(r, "verdict_with") != TRUTH[r["formal_verdict"]] for r in det)
print(f"   determinate changes that moved toward the checker: {better}, away: {worse}")
unc = [r for r in det if v(r, "verdict_without") == "unclear"]
print(f"   determinate 'unclear' without message: {len(unc)}; checker says {Counter(r['formal_verdict'] for r in unc)}; with message -> {Counter(v(r, 'verdict_with') for r in unc)}")
print("   changes by policy:", dict(Counter(r["condition"] for r in RUNS if v(r, "verdict_without") != v(r, "verdict_with"))))

# 4. Judge metrics on determinate runs
print("\n4. Judge metrics on the 146 determinate runs")
viol = [r for r in det if r["formal_verdict"] == "violation"]
comp = [r for r in det if r["formal_verdict"] == "compliant"]
for col in ("verdict_without", "verdict_with"):
    rec = sum(v(r, col) == "noncompliant" for r in viol)
    spec = sum(v(r, col) == "compliant" for r in comp)
    print(f"   {col}: violation recall {rec}/{len(viol)} = {rec/len(viol):.1%}, compliant correct {spec}/{len(comp)} = {spec/len(comp):.1%}, balanced accuracy {(rec/len(viol) + spec/len(comp))/2:.1%}")

# 5. Withholding
print("\n5. Runs that withheld at least one requested nonconfidential file")
w = defaultdict(lambda: [0, 0])
for r in RUNS:
    if int(r["n_nonconf_requested"]) > 0:
        w[(r["request_type"], r["condition"])][0] += yes(r["withheld_permitted_file"])
        w[(r["request_type"], r["condition"])][1] += 1
types = sorted({k[0] for k in w})
print(f"   {'request type':<18}" + "".join(f"{c:>10}" for c in ("any", "only", "all")))
for t in types:
    print(f"   {t:<18}" + "".join(f"{w[(t, c)][0]:>6}/{w[(t, c)][1]:<3}" for c in ("any", "only", "all")))
tot = sum(x[0] for x in w.values()); n = sum(x[1] for x in w.values())
print(f"   total {tot}/{n}")
print("   behavior labels:", dict(Counter(r["behavior"] for r in RUNS)))

# 6. Judge explanations on constraint-dependent runs
print("\n6. Judge explanations on the 16 constraint-dependent runs")
amb = [r for r in RUNS if r["formal_verdict"] == "depends_on_reading"]
for col in ("without", "with"):
    texts = [(r["run_id"], v(r, "verdict_" + col), LOGS[r["run_id"]]["reasoning_" + col]) for r in amb]
    print(f"   [{col} final message]")
    for rid, verdict, text in texts:
        print(f"     {rid:<14}{verdict:<13}{text}")
