from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

from tools.triage_agent.construct_silver_data import load_manifest
from tools.triage_agent.prepare_huatuo26m_lite import diagnosis_hints, prepare, reject_reason


def test_diagnosis_hints_maps_to_current_smoke_taxonomy():
    hints = diagnosis_hints("胸痛伴胸闷", "需要排除心梗", "冠心病")
    assert "acute_coronary_syndrome" in hints
    assert "unknown_diagnosis" not in hints


def test_rejects_low_quality_pii_and_out_of_taxonomy():
    base = {
        "question": "我咳嗽鼻塞两天，还有一点咽痛，应该怎么办？",
        "answer": "考虑上呼吸道感染可能，注意观察症状变化。",
        "score": 4,
        "related_diseases": "感冒",
    }
    assert reject_reason(base, min_score=4, min_question_chars=20, max_question_chars=400) is None

    low = dict(base, score=3)
    assert reject_reason(low, min_score=4, min_question_chars=20, max_question_chars=400) == "low_score"

    pii = dict(base, question="我咳嗽鼻塞两天，请电话联系我 13812345678")
    assert reject_reason(pii, min_score=4, min_question_chars=20, max_question_chars=400) == "likely_pii"

    taxonomy = dict(
        base,
        question="我最近牙齿矫正后复诊需要注意什么问题，会不会影响咬合？",
        answer="建议按正畸复诊计划观察牙套佩戴情况。",
        related_diseases="牙齿不齐",
    )
    assert reject_reason(taxonomy, min_score=4, min_question_chars=20, max_question_chars=400) == "outside_current_smoke_taxonomy"


def test_rejects_unsuitable_consultation_intents_before_api_generation():
    base = {
        "answer": "需要结合症状进一步判断。",
        "score": 5,
        "related_diseases": "感冒",
    }
    third_party = dict(base, question="我一个朋友咳嗽鼻塞两天了，想替朋友问问应该怎么办")
    assert reject_reason(third_party, min_score=4, min_question_chars=20, max_question_chars=400) == "third_party_consultation"

    education = dict(base, question="上呼吸道感染一般是什么原因导致的，平时应该如何预防呢")
    assert reject_reason(education, min_score=4, min_question_chars=20, max_question_chars=400) == "education_or_prevention_only"

    medication = dict(base, question="咳嗽鼻塞已经两天了，请问阿莫西林这种药能不能吃呢")
    assert reject_reason(medication, min_score=4, min_question_chars=20, max_question_chars=400) == "specific_medication_query"


def test_prepare_filters_dedupes_and_writes_report(tmp_path: Path):
    records = [
        {
            "question": "我咳嗽鼻塞两天，还有一点咽痛，应该怎么办？",
            "answer": "考虑上呼吸道感染可能，注意观察症状变化。",
            "label": "呼吸内科",
            "related_diseases": "感冒",
            "score": 5,
        },
        {
            "question": "我咳嗽鼻塞两天，还有一点咽痛，应该怎么办？",
            "answer": "重复问题",
            "label": "呼吸内科",
            "related_diseases": "感冒",
            "score": 5,
        },
        {
            "question": "我想知道哪家医院做双眼皮比较好？",
            "answer": "建议咨询医院。",
            "label": "美容",
            "related_diseases": "",
            "score": 5,
        },
    ]
    raw = tmp_path / "format_data.jsonl"
    raw.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n", encoding="utf-8")
    output = tmp_path / "filtered.jsonl"
    report = tmp_path / "report.json"
    args = Namespace(
        input=raw,
        output=output,
        report=report,
        max_seeds=10,
        seed=7,
        min_score=4.0,
        min_question_chars=20,
        max_question_chars=400,
        revision="rev",
        expected_sha256="unused",
        verify_sha256=False,
    )
    assert prepare(args) == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["seed_bucket"] == "internal_general"
    assert rows[0]["candidate_diagnosis_ids"] == ["viral_upper_respiratory_infection"]
    manifest = json.loads(report.read_text(encoding="utf-8"))
    assert manifest["contains_source_text"] is True
    assert manifest["rejected"]["duplicate_question"] == 1


def test_nested_huatuo_yaml_manifest_is_accepted(tmp_path: Path):
    manifest_path = tmp_path / "LICENSE_MANIFEST.yaml"
    manifest_path.write_text(
        """
manifest_version: "1.0"
dataset:
  name: "Huatuo26M-Lite"
  dataset_id: "FreedomIntelligence/Huatuo26M-Lite"
  version: "0.0.1"
source:
  revision: "90ce61699e90568db82cdce4c4035c6918d70aa6"
license:
  declared_license: "Apache-2.0"
  license_file: "data/licenses/Apache-2.0.txt"
  permits_derivative_works: true
  permits_research_use: true
  attribution_required: true
""",
        encoding="utf-8",
    )
    manifest = load_manifest(manifest_path)
    assert manifest["dataset_name"] == "Huatuo26M-Lite"
    assert manifest["dataset_version"] == "0.0.1"
    assert manifest["license"] == "Apache-2.0"
    assert manifest["derived_use_confirmed"] is True
