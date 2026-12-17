# Hand check of 50 cited inferences (T44), 15 Nov 2026

Code: `src/trialguide/eval/inference_check.py`. Files: `inference_check_sheet.csv` (the filled sheet),
`inference_check_key.json` (each item's direction and confidence), `inference_check_scores.json`.

**What was checked.** 50 inferences that the frozen B7 policy accepts on its first check of the test patients:
category "inferred", status met or not met, and either toward exclusion (always accepted) or toward eligibility
with confidence at least λ̂ = 0.766. 25 of each direction, sampled with seed 0 from 1,028 such inferences
(480 toward eligibility). For each, the sheet shows the rule, the checker's status and explanation, the
sentences it cited, and the whole visible (masked) note it read.

**Who checked (stated as it was done).** The judgements were drafted by Claude (Anthropic) from the rule, the
cited sentences and the visible note only, without the expert labels. They are to be reviewed and corrected by a
team member, as for the doctor check. Until that review is recorded here, this is a check by a different model,
**not** a human hand check. Rule used: `supported` = do the cited sentences support the conclusion (yes / partly /
no); `right_status` = what the visible note justifies (met / not met / not enough information / not applicable);
an absence is never taken as proof of absence.

## Scores

| | All 50 | Toward eligibility (25) | Toward exclusion (25) |
|---|---|---|---|
| Cited sentences support the conclusion | 9 yes, 14 partly, 27 no | 5 yes, 10 partly, 10 no | 4 yes, 4 partly, 17 no |
| Status the visible note justifies = the checker's | 15 (30%) | 9 (36%) | 6 (24%) |
| The visible note does not settle the rule | 31 | 12 | 19 |

## Reading

- **Most accepted inferences are not grounded in what they cite.** In 27 of 50 the cited sentences do not support
  the conclusion. Typical patterns: a fact taken as absent because the note does not mention it (no heart failure
  because of a medication list, item 6; no allergies because of a swallowing complaint, item 13); a related but
  different condition (Wilson disease labs cited for pyruvate kinase deficiency, item 7; dermatomyositis biopsy
  cited for inclusion-body filaments, item 28); and headings or empty criteria that were checked as rules
  (items 21, 29, 30, 48).
- **Inferences toward exclusion are the weakest** (17 of 25 unsupported). The policy accepts every one of them
  because they cannot be harmful in the proposal's sense (decision D15). This matches the trial-level result in
  `results/post_hoc/README.md`: inference rules out many more eligible trials than abstention does.
- **Inferences toward eligibility pass risk control with a high confidence and are still often unsupported**
  (10 of 25 unsupported, 16 of 25 not what the visible note justifies). The expert-label harmful rate (3.9% on test)
  is measured per unsettled rule against experts who read the full note, so it is lower and not the same quantity:
  some inferences that the visible note does not justify are right on the full record.
- Only 1 of the 50 items has an expert rule label (item 34, where the expert says "not met" and this check says
  the visible note does not settle it), so this check cannot be compared with the experts directly.

## Limits

- One reader (a model) so far; no agreement statistic until the team member's review is recorded.
- "What the visible note justifies" is stricter than the experts' labels, which use the full note.
- 50 items from 1,028; the sample is half and half by direction, not proportional.
