import networkx as nx
from types import SimpleNamespace

from fedkg.explain import verify_claim


def make_empty_kg():
    return SimpleNamespace(g=nx.DiGraph())


def test_matching_cmapss_prediction_is_supported():
    kg = make_empty_kg()
    instance = {
        "dataset": "cmapss",
        "pred_rul": 50.0,
    }
    claim = {
        "type": "prediction",
        "value": 50.0,
    }

    outcome, reason = verify_claim(claim, instance, kg)

    assert outcome == "supported"
    assert "matches" in reason.lower()


def test_prediction_outside_tolerance_is_contradicted():
    kg = make_empty_kg()
    instance = {
        "dataset": "cmapss",
        "pred_rul": 50.0,
    }
    claim = {
        "type": "prediction",
        "value": 100.0,
    }

    outcome, reason = verify_claim(claim, instance, kg)

    assert outcome == "contradicted"


def test_prediction_without_numeric_value_is_unsupported():
    kg = make_empty_kg()
    instance = {
        "dataset": "cmapss",
        "pred_rul": 50.0,
    }
    claim = {
        "type": "prediction",
        "value": "not-a-number",
    }

    outcome, reason = verify_claim(claim, instance, kg)

    assert outcome == "unsupported"


def test_unknown_claim_type_is_unsupported():
    kg = make_empty_kg()
    instance = {"dataset": "cmapss", "pred_rul": 50.0}
    claim = {"type": "unknown_claim"}

    outcome, reason = verify_claim(claim, instance, kg)

    assert outcome == "unsupported"
    assert "unknown" in reason.lower()