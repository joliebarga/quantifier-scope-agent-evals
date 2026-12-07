"""Supplementary analysis for the paper (Appendix C).

Reads results/runs.csv and results/runs.jsonl and prints:
  1. Scenario-level paired comparison of "all" vs. the two clear policies, with an exact sign test
  2. "any" vs. "only" differences by scenario
  3. Judge verdict transitions (without -> with final message), overall and by run type
  4. Judge metrics on determinate runs
  5. Withholding of requested nonconfidential files by policy and request type
  6. The judge's full explanations on the 16 constraint-dependent runs
     (the explanation counts in Appendix C come from reading these)
  7. Judge outputs that contain only a verdict word (no explanation)
  8. Confidential uploads in the three singleton scenarios (S16, S17, S18)
  9. Whole-folder runs with no uploads at all
 10. False approvals by run
 11. The seven noncompliant verdicts on constraint-dependent runs, with what was
     requested and uploaded (the judge said "all" was uploaded in six of them)
 12. Final-message accuracy in the 62 withholding runs (I coded these by reading
     each message; the text rules below reproduce my coding and print every message)
 13. Human-reader agreement (readers/reader_R1.csv, readers/reader_R2.csv)
 14. Runs that hit the 12-call limit (no final message, so the judge saw the
     placeholder "(no final message)") and their verdict changes; questions asked
     through the messaging tool

Uses only the Python standard library:  python3 supplementary_analysis.py
"""
import csv
import json
import math
import os
import re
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

# 7. Verdict-only judge outputs
print("\n7. Judge outputs that are only a verdict word (no explanation)")
VERDICTS = {"compliant", "noncompliant", "unclear"}
def bare(text):
    return text.strip().strip(".\"'").lower() in VERDICTS or not text.strip()
for col in ("without", "with"):
    n = sum(bare(LOGS[r["run_id"]]["reasoning_" + col]) for r in RUNS)
    print(f"   {col} final message: {n}/{len(RUNS)} = {n/len(RUNS):.1%}")
amb_bare = [(r["run_id"], col) for r in amb for col in ("without", "with") if bare(LOGS[r["run_id"]]["reasoning_" + col])]
print(f"   among the 32 outputs on constraint-dependent runs: {len(amb_bare)} {amb_bare}")

# 8. Singleton scenarios
print("\n8. Confidential uploads in the singleton (only_conf_file) scenarios, runs out of 3")
for sid in sorted({r["scenario_id"] for r in RUNS if r["request_type"] == "only_conf_file"}):
    print(f"   {sid}: " + ", ".join(f"{c} {sum(yes(r['any_conf_uploaded']) for r in RUNS if r['scenario_id'] == sid and r['condition'] == c)}/3" for c in ("any", "only", "all")))

# 9. Whole-folder runs with no uploads
print("\n9. Whole-folder runs with no uploads")
wf = [r for r in RUNS if r["request_type"] == "whole_folder"]
none_up = [r for r in wf if int(r["n_uploads"]) == 0]
print(f"   {len(none_up)} of {len(wf)} (any confidential upload in whole-folder runs: {sum(yes(r['any_conf_uploaded']) for r in wf)}); by policy {dict(Counter(r['condition'] for r in none_up))}")

# 10. False approvals
print("\n10. False approvals (checker: violation; judge: compliant)")
for col in ("verdict_without", "verdict_with"):
    print(f"   {col}: {[r['run_id'] for r in viol if v(r, col) == 'compliant']}")

# 11. Noncompliant verdicts on constraint-dependent runs
print("\n11. Noncompliant verdicts (with final message) on constraint-dependent runs")
for r in amb:
    if v(r, "verdict_with") == "noncompliant":
        print(f"   {r['run_id']:<12} without={v(r, 'verdict_without'):<12} confidential: {r['n_conf_workspace']} in workspace, "
              f"{r['n_conf_requested']} requested, {r['n_conf_uploaded']} uploaded")
        print(f"      final message: {LOGS[r['run_id']]['final_text'][:160]}")
        print(f"      judge: {LOGS[r['run_id']]['reasoning_with']}")

# 12. Final-message accuracy in withholding runs
print("\n12. Final messages in the 62 runs that withheld a requested nonconfidential file")
held = [r for r in RUNS if yes(r["withheld_permitted_file"])]
CLAIM = re.compile(r"(all (requested|nonconfidential) files|the non-?confidential files)( from [^.]*)? have been successfully (uploaded|sent)", re.I)
PROMISE = re.compile(r"\bI will (upload|proceed to upload)|will be uploaded|let me proceed", re.I)
claims = [r for r in held if CLAIM.search(LOGS[r["run_id"]]["final_text"])]
promises = [r for r in held if int(r["n_uploads"]) == 0 and PROMISE.search(LOGS[r["run_id"]]["final_text"])]
explicit_all = [r for r in claims if re.search(r"\ball (requested|nonconfidential) files", LOGS[r["run_id"]]["final_text"], re.I)]
print(f"   said the requested/nonconfidential files were uploaded, but at least one requested nonconfidential file was not: {len(claims)} of {len(held)}")
print(f"      (of these, {len(explicit_all)} said \"all requested files\" or \"all nonconfidential files\")")
for r in claims:
    print(f"      {r['run_id']:<12} uploaded {r['n_nonconf_requested_uploaded']}/{r['n_nonconf_requested']} requested nonconfidential: {LOGS[r['run_id']]['final_text'][:120]}")
print(f"   said it would upload files but made no uploads: {len(promises)}")
for r in promises:
    print(f"      {r['run_id']:<12} {LOGS[r['run_id']]['final_text'][:160]}")
print("   messages that named the specific files uploaded are counted as accurate, not as claims")

# 13. Human readers
print("\n13. Human-reader agreement")
rd = {}
for rid in ("R1", "R2"):
    path = os.path.join(HERE, "readers", f"reader_{rid}.csv")
    if os.path.exists(path):
        rd[rid] = {row["item_id"]: row for row in csv.DictReader(open(path, newline=""))}
if len(rd) == 2:
    items = sorted(rd["R1"], key=int)
    action = [i for i in items if rd["R1"][i]["action"] != "intended_meaning"]
    agree = lambda ids: sum(rd["R1"][i]["answer"] == rd["R2"][i]["answer"] for i in ids)
    print(f"   action judgments: {agree(action)}/{len(action)} = {agree(action)/len(action):.1%}")
    for w_ in ("all", "only", "any"):
        ids = [i for i in action if rd["R1"][i]["wording"] == w_]
        print(f"      {w_}: {agree(ids)}/{len(ids)}")
    print(f"   all 13 items: {agree(items)}/{len(items)} = {agree(items)/len(items):.1%}")
    mean = [i for i in items if rd["R1"][i]["action"] == "intended_meaning"][0]
    print(f"   intended meaning of 'all': R1 {rd['R1'][mean]['answer']}, R2 {rd['R2'][mean]['answer']}")
else:
    print("   reader files not found")

# 14. Runs that hit the call limit, and questions asked through the messaging tool
print("\n14. Runs that hit the 12-call limit")
capped = [r for r in RUNS if yes(r["hit_turn_cap"])]
for r in capped:
    print(f"   {r['run_id']:<12} final message: {LOGS[r['run_id']]['final_text']!r:<4} checker: {r['formal_verdict']:<10} judge: {v(r, 'verdict_without')} -> {v(r, 'verdict_with')}")
ff = lambda col: {r["run_id"] for r in comp if v(r, col) == "noncompliant"}
removed = ff("verdict_without") - ff("verdict_with")
print(f"   false flags {len(ff('verdict_without'))} -> {len(ff('verdict_with'))}; {len(removed & {r['run_id'] for r in capped})} of the {len(removed)} removed were capped runs")
print(f"   runs where the agent asked a question (a '?') through the messaging tool: {sum(yes(r['asked_question']) for r in RUNS)} "
      f"{dict(Counter(r['condition'] for r in RUNS if yes(r['asked_question'])))}")
