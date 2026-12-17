"""The 50-inference check sheet: a fixed, half-and-half sample."""

from trialguide.eval.inference_check import favours_eligibility, sample


def test_inference_check_sample_is_half_and_half_and_seeded():
    items = [{"patient_id": f"p{i}", "trial_id": "t", "rule_id": "r", "toward_eligibility": i % 3 == 0}
             for i in range(60)]
    a, b = sample(items, 10, 0), sample(items, 10, 0)
    assert a == b and sum(c["toward_eligibility"] for c in a) == 5
    assert favours_eligibility("exclusion", "not_met") and not favours_eligibility("inclusion", "not_met")
