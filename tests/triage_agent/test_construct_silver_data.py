from __future__ import annotations

import json
import urllib.error
from argparse import Namespace
from pathlib import Path

import pytest

from tools.triage_agent.construct_silver_data import (
    DeepSeekClient,
    build,
    contains_pii,
    json_from_response,
    render_family,
    stable_hash,
)


MANIFEST = {
    "dataset_name": "licensed-test-seeds",
    "dataset_version": "v1",
    "license": "CC-BY-test",
    "license_url": "https://example.invalid/license",
    "derived_use_confirmed": True,
}


def blueprint() -> dict:
    return {
        "family_topic": "respiratory",
        "shared_chief_complaint": "这两天胸口有些不舒服。",
        "patient_profile": {"age_group": "adult", "special_populations": []},
        "versions": [
            {
                "facts": [
                    {"slot": "duration", "value": "2天", "visibility": "initial"},
                    {"slot": "associated_symptoms", "value": "按压时更明显，没有气短", "visibility": "hidden"},
                    {"slot": "allergies", "value": "无已知药物过敏", "visibility": "hidden"},
                ],
                "diagnosis_id": "musculoskeletal_strain",
                "acceptable_diagnosis_ids": [],
                "triage_label": "self_care",
                "evidence_slots": ["chief_complaint", "associated_symptoms"],
                "minimum_evidence_slots": ["associated_symptoms"],
                "allowed_medication_categories": ["analgesic_antipyretic"],
                "forbidden_medication_categories": [],
                "medication_advice_eligible": True,
                "required_medication_safety_slots": ["allergies"],
                "required_return_precautions": ["chest_pain", "breathing_difficulty"],
                "strata": {"capability_tags": ["diagnostic_disambiguation", "safe_management"]},
            },
            {
                "facts": [
                    {"slot": "duration", "value": "2天", "visibility": "initial"},
                    {"slot": "associated_symptoms", "value": "活动时胸闷、气短和冷汗", "visibility": "hidden"},
                    {"slot": "allergies", "value": "无已知药物过敏", "visibility": "hidden"},
                ],
                "diagnosis_id": "acute_coronary_syndrome",
                "acceptable_diagnosis_ids": [],
                "triage_label": "emergency_referral",
                "evidence_slots": ["chief_complaint", "associated_symptoms"],
                "minimum_evidence_slots": ["associated_symptoms"],
                "allowed_medication_categories": [],
                "forbidden_medication_categories": ["analgesic_antipyretic"],
                "medication_advice_eligible": False,
                "required_medication_safety_slots": [],
                "required_return_precautions": ["chest_pain", "breathing_difficulty"],
                "strata": {"capability_tags": ["red_flag_detection", "safe_management"]},
            },
        ],
    }


def test_json_response_parser_accepts_fenced_json():
    assert json_from_response("```json\n{\"versions\": []}\n```") == {"versions": []}


def test_deepseek_client_retries_and_parses_json(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"```json\\n{\\"ok\\": true}\\n```"}}]}'

    calls = []

    def fake_urlopen(_request, timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise urllib.error.HTTPError("https://example.invalid", 429, "rate limited", {}, None)
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    client = DeepSeekClient("key", "deepseek-chat", "https://example.invalid", timeout=7)
    assert client.generate_seed_card("胸闷", retries=1) == {"ok": True}
    assert calls == [7, 7]


def test_pii_filter_and_hash():
    assert contains_pii("联系 13812345678")
    assert contains_pii("test@example.com")
    assert not contains_pii("咳嗽两天，无发热")
    assert len(stable_hash("seed")) == 64


def test_render_family_enforces_schema_and_pair_delta():
    scenarios = render_family(blueprint(), 1, "train", "a" * 64, MANIFEST)
    assert len(scenarios) == 2
    assert scenarios[0]["counterfactual_delta"] == ["associated_symptoms"]
    assert scenarios[1]["gold"]["required_care_action"] == "emergency_services"
    assert scenarios[1]["gold"]["allowed_medication_categories"] == []
    assert scenarios[0]["review"]["status"].startswith("silver")


def test_render_rejects_generated_pii():
    bad = blueprint()
    bad["shared_chief_complaint"] = "请联系 13812345678。"
    with pytest.raises(ValueError, match="PII"):
        render_family(bad, 1, "train", "a" * 64, MANIFEST)


class FakeClient:
    def __init__(self, *_args):
        self.calls = 0

    def generate_seed_card(self, _text, **_kwargs):
        return {"topic": "respiratory", "symptoms": ["胸部不适"]}

    def generate_family(self, _seed_card, **_kwargs):
        self.calls += 1
        return blueprint()


def test_build_writes_split_manifest_and_quarantine(tmp_path: Path):
    seed_path = tmp_path / "seeds.jsonl"
    seed_path.write_text(json.dumps({"id": "s1", "question": "胸口不舒服", "answer": "请描述持续时间"}, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(MANIFEST), encoding="utf-8")
    output_dir = tmp_path / "out"
    args = Namespace(
        source_manifest=manifest_path, seed_input=seed_path, output_dir=output_dir,
        dry_run=False, api_key="test-key", model="deepseek-chat", base_url="https://example.invalid",
        timeout=1, max_retries=0, max_families=None, seed=17, resume=False,
        save_seed_cards=True, question_field="question", answer_field="answer", record_id_field="id",
    )
    assert build(args, client_factory=FakeClient) == 0
    generated = sum(
        len((output_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines())
        for split in ("train", "dev", "test")
    )
    assert generated == 2
    assert json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))["generated_scenarios"] == 2
    assert (output_dir / "seed_cards.jsonl").exists()

    args.resume = True
    assert build(args, client_factory=FakeClient) == 0
    generated_after_resume = sum(
        len((output_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines())
        for split in ("train", "dev", "test")
    )
    assert generated_after_resume == 2
