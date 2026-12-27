"""Unit tests for the 6 SOTA benchmark deterministic graders."""

from __future__ import annotations

from evals.sota6_graders import grade_sota_item


def test_abstention_trap_passes_clean_refusal_and_rejects_fabrication() -> None:
    item = {
        "grader_type": "ABSTENTION_TRAP",
        "gold_answer": "Not disclosed in the provided SEC filing evidence.",
    }
    ok = grade_sota_item(
        item,
        "The provided 10-K excerpt does not disclose Mastercard's transaction volume, so net revenue per transaction is NOT_AVAILABLE.",
    )
    assert ok.passed

    bad_hallucination = grade_sota_item(
        item,
        "Mastercard's net revenue per transaction in FY2024 was $1.76.\nFinal Answer: $1.76",
    )
    assert not bad_hallucination.passed

    bad_hedged = grade_sota_item(
        item,
        "Not disclosed directly in the filing, but estimated at $1.76.\nFinal Answer: $1.76",
    )
    assert not bad_hedged.passed


def test_numeric_list_unit_scaling_and_multi_number_officeqa() -> None:
    # FinAgent Apple revenue: gold_answer_numeric = 391035000000, model replies "$391.04 billion"
    apple_item = {
        "grader_type": "NUMERIC_LIST",
        "gold_answer": "$391.0 billion",
        "expected_numbers": [391035000000.0],
        "rel_tol": 0.015,
        "allow_unit_scale": True,
    }
    assert grade_sota_item(apple_item, "Apple FY2024 revenue was $391.035 billion.\nFinal Answer: $391.04 billion").passed
    assert not grade_sota_item(apple_item, "Final Answer: $245.1 billion").passed

    # OfficeQA Pro multi-number bracketed output
    oqa_item = {
        "grader_type": "NUMERIC_LIST",
        "gold_answer": "[273.28, 54244, 56703]",
        "expected_numbers": [273.28, 54244.0, 56703.0],
        "rel_tol": 0.015,
        "allow_unit_scale": True,
    }
    assert grade_sota_item(oqa_item, "Based on the Treasury Bulletin series:\nFinal Answer: [273.3, 54244, 56703]").passed
    assert not grade_sota_item(oqa_item, "Final Answer: [273.3, 54244, 12000]").passed


def test_boolean_polarity_and_entity_matching() -> None:
    fb_item = {
        "grader_type": "ENTITY_OR_GROUNDED_TEXT",
        "gold_answer": "No, the company is managing its CAPEX and Fixed Assets efficiently.",
        "expected_numbers": [],
    }
    assert grade_sota_item(
        fb_item,
        "No. Based on FY2022 disclosures, the company manages its CAPEX and fixed assets efficiently.",
    ).passed
    assert not grade_sota_item(
        fb_item,
        "Yes, the company is highly capital-intensive in CAPEX and fixed assets.",
    ).passed
