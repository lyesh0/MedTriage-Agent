from __future__ import annotations

import json
import urllib.error
from argparse import Namespace
from pathlib import Path

import pytest

from tools.triage_agent.construct_silver_data import (
    DeepSeekClient,
    GenerationValidationError,
    blueprint_from_rule,
    build,
    contains_pii,
    json_from_response,
    render_family,
    stable_hash,
    validate_expression_payload,
)
from tools.triage_agent.validate_scenarios import validate_generated_contract
from triage_agent.constants import MEDICATION_CATEGORIES
from triage_agent.generation_rules import (
    AI_RISK_NOTICE,
    FAMILY_RULES,
    RULES_BY_ID,
    all_fact_rules,
    expression_contract,
    select_family_rule,
)
from triage_agent.tools import is_valid_risk_notice


MANIFEST = {
    "dataset_name": "licensed-test-seeds",
    "dataset_version": "v1",
    "license": "CC-BY-test",
    "license_url": "https://example.invalid/license",
    "derived_use_confirmed": True,
}


def canonical_payload(template_id: str) -> dict:
    rule = RULES_BY_ID[template_id]
    return {
        "template_id": rule.template_id,
        "shared_chief_complaint": rule.canonical_complaint,
        "fact_expressions": {
            key: fact.canonical_value for key, fact in all_fact_rules(rule).items()
        },
    }


def build_args(seed_path: Path, manifest_path: Path, output_dir: Path) -> Namespace:
    return Namespace(
        source_manifest=manifest_path,
        seed_input=seed_path,
        output_dir=output_dir,
        dry_run=False,
        api_key="test-key",
        model="deepseek-chat",
        base_url="https://example.invalid",
        timeout=1,
        max_retries=0,
        retry_base_seconds=0.0,
        retry_max_seconds=0.0,
        request_interval=0.0,
        temperature=0.3,
        max_tokens=2048,
        max_families=None,
        max_source_attempts=2,
        max_consecutive_failures=20,
        checkpoint_interval=1,
        seed=17,
        resume=False,
        overwrite=False,
        save_seed_cards=True,
        question_field="question",
        answer_field="answer",
        record_id_field="id",
    )


def test_json_response_parser_accepts_fenced_json():
    assert json_from_response("```json\n{\"versions\": []}\n```") == {"versions": []}


def test_deepseek_client_retries_ssl_style_transport_failure(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"```json\\n{\\"ok\\": true}\\n```"}}]}'

    calls = []
    bodies = []

    def fake_urlopen(request, timeout):
        calls.append(timeout)
        bodies.append(json.loads(request.data.decode("utf-8")))
        if len(calls) == 1:
            raise urllib.error.URLError("EOF occurred in violation of protocol")
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    client = DeepSeekClient(
        "key", "deepseek-chat", "https://example.invalid", timeout=7,
        retry_base_seconds=0, retry_max_seconds=0,
    )
    assert client.generate_expressions({"contract": True}, retries=1) == {"ok": True}
    assert calls == [7, 7]
    assert bodies[-1]["response_format"] == {"type": "json_object"}
    assert bodies[-1]["thinking"] == {"type": "disabled"}
    assert bodies[-1]["max_tokens"] == 2048


def test_pii_filter_and_hash():
    assert contains_pii("联系 13812345678")
    assert contains_pii("test@example.com")
    assert not contains_pii("咳嗽两天，无发热")
    assert len(stable_hash("seed")) == 64
    assert is_valid_risk_notice(AI_RISK_NOTICE)


def test_rules_cover_all_templates_and_render_valid_families():
    campaign = []
    for index, rule in enumerate(FAMILY_RULES):
        blueprint = blueprint_from_rule(rule, canonical_payload(rule.template_id))
        scenarios = render_family(blueprint, f"case{index}", "train", "a" * 64, MANIFEST)
        campaign.extend(scenarios)
        assert len(scenarios) == 2
        assert 1 <= len(scenarios[0]["counterfactual_delta"]) <= 2
        assert scenarios[0]["counterfactual_delta"] == scenarios[1]["counterfactual_delta"]
        assert scenarios[0]["chief_complaint"] == scenarios[1]["chief_complaint"]
        assert scenarios[0]["review"]["status"] == "silver_generated_pending_clinical_review"
        for scenario in scenarios:
            gold = scenario["gold"]
            assert gold["required_risk_notice"] == AI_RISK_NOTICE
            assert set(gold["minimum_evidence_ids"]) <= set(gold["gold_evidence_ids"])
            assert set(gold["allowed_medication_categories"]) | set(gold["forbidden_medication_categories"]) == set(MEDICATION_CATEGORIES)
            changed = set(scenario["counterfactual_delta"])
            assert all(
                fact["visibility"] == "hidden"
                for fact in scenario["hidden_facts"]
                if fact["slot"] in changed
            )
    assert validate_generated_contract(campaign)


def test_model_cannot_return_medical_labels_or_extra_fields():
    rule = FAMILY_RULES[0]
    payload = canonical_payload(rule.template_id)
    payload["triage_label"] = "emergency_referral"
    with pytest.raises(GenerationValidationError, match="exactly match") as exc:
        validate_expression_payload(payload, rule)
    assert exc.value.code == "unexpected_output_fields"


def test_model_cannot_change_template_or_omit_fact_key():
    rule = FAMILY_RULES[0]
    payload = canonical_payload(rule.template_id)
    payload["template_id"] = "headache_tension_vs_stroke"
    with pytest.raises(GenerationValidationError) as exc:
        validate_expression_payload(payload, rule)
    assert exc.value.code == "template_mismatch"

    payload = canonical_payload(rule.template_id)
    payload["fact_expressions"].pop(next(iter(payload["fact_expressions"])))
    with pytest.raises(GenerationValidationError) as exc:
        validate_expression_payload(payload, rule)
    assert exc.value.code == "fact_key_mismatch"


def test_semantic_anchor_and_hidden_complaint_gates():
    rule = RULES_BY_ID["headache_tension_vs_stroke"]
    payload = canonical_payload(rule.template_id)
    payload["fact_expressions"]["b_associated_symptoms"] = "只是有一点头部不舒服"
    with pytest.raises(GenerationValidationError) as exc:
        validate_expression_payload(payload, rule)
    assert exc.value.code == "semantic_anchor_missing"

    payload = canonical_payload(rule.template_id)
    payload["shared_chief_complaint"] = "头疼并且一侧肢体无力"
    with pytest.raises(GenerationValidationError) as exc:
        validate_expression_payload(payload, rule)
    assert exc.value.code == "complaint_leaks_hidden_fact"


def test_non_chinese_specific_medication_and_diagnosis_are_rejected():
    rule = FAMILY_RULES[0]
    payload = canonical_payload(rule.template_id)
    payload["shared_chief_complaint"] = "I have nasal discomfort"
    with pytest.raises(GenerationValidationError) as exc:
        validate_expression_payload(payload, rule)
    assert exc.value.code == "non_chinese_expression"

    payload = canonical_payload(rule.template_id)
    payload["fact_expressions"]["shared_allergies"] = "没有药物过敏，正在服用阿莫西林"
    with pytest.raises(GenerationValidationError) as exc:
        validate_expression_payload(payload, rule)
    assert exc.value.code == "specific_medication"

    payload = canonical_payload(rule.template_id)
    payload["shared_chief_complaint"] = "鼻子不舒服，可能是过敏性鼻炎"
    with pytest.raises(GenerationValidationError) as exc:
        validate_expression_payload(payload, rule)
    assert exc.value.code == "diagnosis_leak"


def test_contract_contains_expression_fields_but_no_medical_labels():
    contract = expression_contract(FAMILY_RULES[0])
    serialized = json.dumps(contract, ensure_ascii=False)
    assert "fact_expressions" in serialized
    assert "must_include_one_from_each_group" in serialized
    assert "canonical_template" in serialized
    assert "无已知药物过敏" in serialized
    assert "diagnosis_id" not in serialized
    assert "triage_label" not in serialized
    assert "medication" not in serialized


def test_rule_selection_uses_preprocessed_candidates_only():
    rule = select_family_rule(["acute_ischemic_stroke"], "a" * 64)
    assert rule is not None and rule.template_id == "headache_tension_vs_stroke"
    assert select_family_rule([], "a" * 64) is None
    assert select_family_rule(["not_in_taxonomy"], "a" * 64) is None


class FakeClient:
    def __init__(self, *_args, **_kwargs):
        self.request_count = 0

    def generate_expressions(self, contract, **_kwargs):
        self.request_count += 1
        return canonical_payload(contract["template_id"])


class LabelInjectingClient(FakeClient):
    def generate_expressions(self, contract, **_kwargs):
        payload = canonical_payload(contract["template_id"])
        payload["diagnosis_id"] = "acute_coronary_syndrome"
        return payload


def test_build_writes_split_manifest_and_resumes_without_duplication(tmp_path: Path):
    source_record_hash = "b" * 64
    seed_path = tmp_path / "seeds.jsonl"
    seed_path.write_text(
        json.dumps(
            {
                "id": "s1",
                "source_record_hash": source_record_hash,
                "question": "今天胸口不舒服，活动的时候更明显，想知道是什么情况",
                "answer": "需要进一步了解伴随症状和诱因",
                "candidate_diagnosis_ids": ["acute_coronary_syndrome"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(MANIFEST), encoding="utf-8")
    output_dir = tmp_path / "out"
    args = build_args(seed_path, manifest_path, output_dir)

    assert build(args, client_factory=FakeClient) == 0
    generated = sum(
        len((output_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines())
        for split in ("train", "dev", "test")
    )
    assert generated == 2
    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["generated_scenarios"] == 2
    assert manifest["architecture"] == "deepseek_lexicalization_plus_deterministic_rules"
    assert manifest["contains_source_question_answer"] is False
    assert (output_dir / "seed_cards.jsonl").exists()
    assert "今天胸口不舒服" not in (output_dir / "seed_cards.jsonl").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="--resume or --overwrite"):
        build(args, client_factory=FakeClient)

    args.resume = True
    assert build(args, client_factory=FakeClient) == 0
    generated_after_resume = sum(
        len((output_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines())
        for split in ("train", "dev", "test")
    )
    assert generated_after_resume == 2

    progress_path = output_dir / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    progress["prompt_version"] = "obsolete-prompt"
    progress_path.write_text(json.dumps(progress), encoding="utf-8")
    with pytest.raises(ValueError, match="different prompt version"):
        build(args, client_factory=FakeClient)


def test_build_quarantines_label_injection_without_writing_scenario(tmp_path: Path):
    seed_path = tmp_path / "seeds.jsonl"
    seed_path.write_text(
        json.dumps(
            {
                "id": "s1",
                "question": "鼻子不舒服两天了，还有流鼻涕，想知道是什么情况",
                "answer": "需要了解是否打喷嚏以及有没有发热",
                "candidate_diagnosis_ids": ["viral_upper_respiratory_infection"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(MANIFEST), encoding="utf-8")
    output_dir = tmp_path / "out"
    args = build_args(seed_path, manifest_path, output_dir)

    assert build(args, client_factory=LabelInjectingClient) == 0
    assert all(not (output_dir / f"{split}.jsonl").read_text(encoding="utf-8") for split in ("train", "dev", "test"))
    quarantine = [json.loads(line) for line in (output_dir / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()]
    assert quarantine[0]["reason"] == "unexpected_output_fields"
    assert "question" not in quarantine[0]
    assert "answer" not in quarantine[0]
