"""Hand check of 50 cited inferences (T44, the "checked by hand" part of the RAG check).

    # 1. make the sheet: 50 inferences the frozen B7 policy accepted on the test split (seeded)
    python -m trialguide.eval.inference_check sheet --out results/inference_check

    # 2. a reviewer fills three columns of inference_check_sheet.csv from the rule, the cited sentences
    #    and the visible note only (never the expert labels): `supported` (yes / partly / no: do the
    #    cited sentences support the conclusion?), `right_status` (met / not_met / not_enough_info: what
    #    the visible note justifies) and `comment`

    # 3. score it
    python -m trialguide.eval.inference_check score --out results/inference_check

Sample: the inferences B7 accepts on its first check of the test patients (category "inferred", status met or
not met, and either toward exclusion or with confidence >= lambda-hat), half toward eligibility and half toward
exclusion, seed 0. Each row shows the visible (masked) note the checker read, with sentence ids.
Owner: Prakash.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

SHEET = "inference_check_sheet.csv"
KEY = "inference_check_key.json"
SCORES = "inference_check_scores.json"
LAMBDA_HAT = 0.7660011405599875


def favours_eligibility(kind: str, status: str) -> bool:
    return (kind == "inclusion" and status == "met") or (kind == "exclusion" and status == "not_met")


def accepted_inferences(checks_file: Path) -> list:
    out = []
    for line in open(checks_file, encoding="utf-8"):
        row = json.loads(line)
        for c in row["checks"]:
            if c["category"] == "inferred" and c["status"] in ("met", "not_met"):
                toward = favours_eligibility(c["kind"], c["status"])
                if not toward or c["confidence"] >= LAMBDA_HAT:
                    out.append({**c, "toward_eligibility": toward})
    return out


def sample(items: list, n: int, seed: int) -> list:
    rng = random.Random(seed)
    elig = sorted((c for c in items if c["toward_eligibility"]), key=lambda c: (c["patient_id"], c["trial_id"], c["rule_id"]))
    excl = sorted((c for c in items if not c["toward_eligibility"]), key=lambda c: (c["patient_id"], c["trial_id"], c["rule_id"]))
    picked = rng.sample(elig, min(n // 2, len(elig))) + rng.sample(excl, min(n - n // 2, len(excl)))
    rng.shuffle(picked)
    return picked


def make_sheet(args) -> None:
    from trialguide.data.masking import candidate_rules, mask_rule, rule_demand
    from trialguide.data.patients import load_patients
    from trialguide.pipeline import rules_of_trial
    from trialguide.schemas import Split

    picked = sample(accepted_inferences(args.checks), args.n, args.seed)
    patients = load_patients(args.raw, Split.TEST, allow_test=True)
    trials = {}
    for cohort in ("sigir", "trec_2021", "trec_2022"):
        f = args.raw / "trialgpt" / cohort / "retrieved_trials.json"
        if f.exists():
            for entry in json.load(open(f)):
                for lab in ("0", "1", "2"):
                    for t in entry.get(lab, []):
                        trials.setdefault(t["NCTID"], t)
    args.out.mkdir(parents=True, exist_ok=True)
    key = []
    with open(args.out / SHEET, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "patient_id", "trial_id", "rule_kind", "rule", "checker_status", "checker_explanation",
                    "cited_sentences", "visible_note", "supported", "right_status", "comment"])
        for i, c in enumerate(picked, 1):
            pt = patients[c["patient_id"]]
            note = mask_rule(pt, rule_demand(pt.sentences, candidate_rules(args.raw, pt.cohort, pt.patient_id)),
                             args.fraction).visible
            rule = next(r for r in rules_of_trial(trials[c["trial_id"]]) if r.rule_id == c["rule_id"])
            cited = " | ".join(f"{i_}. {note.sentences[i_]}" for i_ in c["evidence_ids"] if i_ in note.sentences)
            visible = "\n".join(f"{i_}. {s}" for i_, s in sorted(note.sentences.items()))
            w.writerow([i, c["patient_id"], c["trial_id"], c["kind"], rule.text, c["status"], c.get("explanation", ""),
                        cited, visible, "", "", ""])
            key.append({"item": i, "patient_id": c["patient_id"], "trial_id": c["trial_id"], "rule_id": c["rule_id"],
                        "kind": c["kind"], "status": c["status"], "confidence": c["confidence"],
                        "toward_eligibility": c["toward_eligibility"]})
    (args.out / KEY).write_text(json.dumps(key, indent=1) + "\n")
    print(f"{len(picked)} inferences written to {args.out / SHEET} "
          f"({sum(c['toward_eligibility'] for c in picked)} toward eligibility)")


def score(args) -> dict:
    key = {k["item"]: k for k in json.loads((args.out / KEY).read_text())}
    with open(args.out / SHEET, encoding="utf-8") as f:
        filled = {int(r["item"]): r for r in csv.DictReader(f)}
    rows = []
    for item, k in sorted(key.items()):
        r = filled[item]
        sup = r["supported"].strip().lower()
        right = r["right_status"].strip().lower().replace(" ", "_")
        rows.append({"item": item, "toward_eligibility": k["toward_eligibility"], "supported": sup,
                     "checker_status": k["status"], "right_status": right, "agrees": right == k["status"],
                     "harmful": k["toward_eligibility"] and right != k["status"]})

    def part(rs):
        n = len(rs)
        return {"items": n,
                "supported_yes": sum(r["supported"] == "yes" for r in rs),
                "supported_partly": sum(r["supported"] == "partly" for r in rs),
                "supported_no": sum(r["supported"] == "no" for r in rs),
                "status_agrees": sum(r["agrees"] for r in rs),
                "status_agrees_share": sum(r["agrees"] for r in rs) / n if n else None,
                "reviewer_says_not_enough_info": sum(r["right_status"] == "not_enough_info" for r in rs)}
    out = {"all": part(rows), "toward_eligibility": part([r for r in rows if r["toward_eligibility"]]),
           "toward_exclusion": part([r for r in rows if not r["toward_eligibility"]]),
           "wrong_toward_eligibility": sum(r["harmful"] for r in rows), "per_item": rows}
    (args.out / SCORES).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_item"}, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--checks", type=Path, default=Path("results/test_run/checks_rule40.jsonl"))
    s.add_argument("--raw", type=Path, default=Path("data/raw"))
    s.add_argument("--fraction", type=float, default=0.4)
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, default=Path("results/inference_check"))
    c = sub.add_parser("score")
    c.add_argument("--out", type=Path, default=Path("results/inference_check"))
    args = ap.parse_args(argv)
    make_sheet(args) if args.cmd == "sheet" else score(args)


if __name__ == "__main__":
    main()
