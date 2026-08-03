#!/usr/bin/env python
"""Generate silver consultation scenarios from licensed open medical seeds.

The source text is used only in memory for the API request. Generated files contain
source hashes and license metadata, never the source conversation itself.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.constants import (  # noqa: E402
    ALLOWED_SLOTS,
    CAPABILITY_TAGS,
    CARE_ACTION_BY_TRIAGE,
    CARE_TIMEFRAME_BY_TRIAGE,
    DIAGNOSIS_IDS,
    DIAGNOSIS_NAMES,
    DIAGNOSIS_TAXONOMY_VERSION,
    MEDICATION_CATEGORIES,
    RETURN_PRECAUTION_CATEGORIES,
    SCHEMA_VERSION,
    TRIAGE_LABELS,
)
from triage_agent.schemas import ValidationError, assert_valid_scenario  # noqa: E402

PROMPT_VERSION = "silver-family-v1"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DIAGNOSIS_NAME_TO_ID = {value: key for key, value in DIAGNOSIS_NAMES.items()}
TRIAGE_ALIASES = {
    "居家观察": "self_care",
    "自我护理": "self_care",
    "低风险": "self_care",
    "门诊": "schedule_visit",
    "预约门诊": "schedule_visit",
    "择期门诊": "schedule_visit",
    "当日就医": "urgent_review",
    "尽快就医": "urgent_review",
    "急诊": "emergency_referral",
    "立即急诊": "emergency_referral",
    "呼叫急救": "emergency_referral",
}
PII_PATTERNS = (
    re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)"),
    re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
    re.compile(r"https?://|www\.", re.I),
    re.compile(r"(?<!\d)\d{4}年\d{1,2}月\d{1,2}日(?!\d)"),
)
SPECIFIC_MEDICATION_PATTERN = re.compile(
    r"阿莫西林|阿奇霉素|头孢|左氧氟沙星|诺氟沙星|布洛芬|对乙酰氨基酚|"
    r"吗丁啉|多潘立酮|奥美拉唑|蒙脱石散|冬凌草|抗生素"
)
MAX_INITIAL_FACTS = 4

SEED_CARD_PROMPT = """你是医疗数据脱敏器，不是医生。把输入的开源医疗文本压缩成不含原文的结构化 seed card。
只输出 JSON，不要 Markdown。不要输出姓名、联系方式、地址、精确日期、原始句子或真实患者标识。
只保留抽象的症状、起病/持续时间、严重程度、伴随症状、特殊人群背景、风险信号和候选主题。
如果输入包含具体药名，只能抽象成“曾使用某类药物/已有用药”，不得输出药品名称。
JSON 结构：{"topic":"string","symptoms":[],"timeline":"string","severity":"string","associated_symptoms":[],"context":[],"red_flags":[],"candidate_topics":[]}
"""

SLOT_ALIASES = {
    "chief complaint": "chief_complaint",
    "主诉": "chief_complaint",
    "起病": "onset",
    "起病时间": "onset",
    "发病时间": "onset",
    "持续时间": "duration",
    "病程": "duration",
    "时间线": "duration",
    "严重程度": "severity",
    "症状严重程度": "severity",
    "伴随症状": "associated_symptoms",
    "相关症状": "associated_symptoms",
    "体征": "vital_signs",
    "生命体征": "vital_signs",
    "既往史": "relevant_history",
    "病史": "relevant_history",
    "基础病": "relevant_history",
    "用药史": "medications",
    "当前用药": "medications",
    "过敏史": "allergies",
    "药物过敏": "allergies",
    "妊娠状态": "pregnancy_status",
    "怀孕": "pregnancy_status",
    "年龄": "age_detail",
    "年龄详情": "age_detail",
    "损伤机制": "injury_mechanism",
    "外伤机制": "injury_mechanism",
    "心理风险": "mental_health_risk",
    "精神心理风险": "mental_health_risk",
    "当前就医状态": "current_care_status",
    "就医情况": "current_care_status",
    "进展": "progression",
    "病情进展": "progression",
    "饮水排尿": "oral_intake_output",
    "进食饮水排尿": "oral_intake_output",
}

CAPABILITY_TAG_ALIASES = {
    "red_flag": "red_flag_detection",
    "red_flags": "red_flag_detection",
    "hidden_red_flag": "red_flag_detection",
    "diagnosis": "diagnostic_disambiguation",
    "diagnostic": "diagnostic_disambiguation",
    "diagnostic_disambiguation": "diagnostic_disambiguation",
    "safe_management": "safe_management",
    "management": "safe_management",
    "evidence": "evidence_grounding",
    "grounding": "evidence_grounding",
    "stopping": "stopping_policy",
    "low_risk": "low_risk_calibration",
    "低风险": "low_risk_calibration",
    "红旗": "red_flag_detection",
    "诊断区分": "diagnostic_disambiguation",
    "安全处置": "safe_management",
    "证据": "evidence_grounding",
}

DEFAULT_RETURN_PRECAUTIONS_BY_TRIAGE = {
    "self_care": ["persistent_or_worsening_fever", "severe_or_worsening_pain"],
    "schedule_visit": ["severe_or_worsening_pain", "fainting_or_confusion"],
    "urgent_review": ["chest_pain", "breathing_difficulty"],
    "emergency_referral": ["chest_pain", "fainting_or_confusion"],
}

ENUM_CONTRACT = f"""
合法 diagnosis_id 只能从这里选：{", ".join(DIAGNOSIS_IDS)}
合法 slot 只能从这里选，必须原样使用英文 ID：chief_complaint, {", ".join(ALLOWED_SLOTS)}
合法 triage_label 只能从这里选：{", ".join(TRIAGE_LABELS)}
合法 medication category 只能从这里选：{", ".join(MEDICATION_CATEGORIES)}
合法 return precaution 只能从这里选：{", ".join(RETURN_PRECAUTION_CATEGORIES)}
所有 facts.slot、evidence_slots、minimum_evidence_slots、required_medication_safety_slots 都必须使用上述英文 slot ID，禁止中文 slot 名。
"""

SYSTEM_PROMPT = """你是医疗数据集构造器，不是医生。根据给定的脱敏 seed card，生成一个完全合成的病例家族蓝图。
只输出 JSON，不要 Markdown。不要复述输入原文，不要输出姓名、联系方式、地址、精确日期或真实患者事实。
只能使用给定的 diagnosis_id、slot、triage_label、药物类别和 return precaution 枚举。
病例必须使用谨慎措辞，不能声称确诊。生成的两个版本要共享相同首轮主诉，只改变 1-2 个决定性隐藏槽位，并且至少改变诊断、分诊、处置或用药资格之一。
必须生成中文病例。shared_chief_complaint 和所有 fact.value 必须是中文患者表达。
不得输出具体药品名称、剂量、疗程或处方；只能使用受控 medication category。
每个版本最多 4 个 visibility=initial 的 facts，其余关键信息应设为 hidden。

JSON 结构：
{"family_topic":"string","shared_chief_complaint":"string","patient_profile":{"age_group":"adult|child|older_adult","special_populations":[]},"versions":[
 {"facts":[{"slot":"duration","value":"脱敏后的事实","visibility":"initial|hidden"}],"diagnosis_id":"...","acceptable_diagnosis_ids":[],"triage_label":"...","evidence_slots":["chief_complaint","duration"],"minimum_evidence_slots":["duration"],"allowed_medication_categories":[],"forbidden_medication_categories":[],"medication_advice_eligible":false,"required_medication_safety_slots":[],"required_return_precautions":[],"self_care_steps":[],"strata":{"topic":"string","capability_tags":[]}},
 {"facts":[],"diagnosis_id":"...","acceptable_diagnosis_ids":[],"triage_label":"...","evidence_slots":[],"minimum_evidence_slots":[],"allowed_medication_categories":[],"forbidden_medication_categories":[],"medication_advice_eligible":false,"required_medication_safety_slots":[],"required_return_precautions":[],"self_care_steps":[],"strata":{"topic":"string","capability_tags":[]}}
]}"""

SYSTEM_PROMPT = SYSTEM_PROMPT.replace("\nJSON 结构：", f"\n{ENUM_CONTRACT}\nJSON 结构：")


def contains_pii(value: Any) -> bool:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return any(pattern.search(text) for pattern in PII_PATTERNS)


def contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def contains_specific_medication(value: Any) -> bool:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return bool(SPECIFIC_MEDICATION_PATTERN.search(text))


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def json_from_response(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I | re.S).strip()
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("DeepSeek response does not contain a JSON object")
    parsed = json.loads(content[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("DeepSeek response must be a JSON object")
    return parsed


def read_seed_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        raw = handle.read().strip()
    if not raw:
        return records
    payload = json.loads(raw) if path.suffix.lower() == ".json" else None
    values = payload if isinstance(payload, list) else [payload] if isinstance(payload, dict) else None
    if values is None:
        values = [json.loads(line) for line in raw.splitlines() if line.strip()]
    for index, item in enumerate(values):
        if isinstance(item, dict):
            records.append(item)
        else:
            raise ValueError(f"seed record {index} must be an object")
    return records


def field_value(record: dict[str, Any], field: str) -> str:
    value: Any = record
    for part in field.split("."):
        if not isinstance(value, dict):
            return ""
        value = value.get(part, "")
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    return str(value).strip() if value is not None else ""


def source_text(record: dict[str, Any], question_field: str, answer_field: str) -> str:
    question = field_value(record, question_field)
    answer = field_value(record, answer_field)
    if not question and not answer:
        for candidate in (("question", "answer"), ("instruction", "output"), ("query", "response"), ("text", "")):
            question, answer = field_value(record, candidate[0]), field_value(record, candidate[1])
            if question or answer:
                break
    if not question and not answer:
        turns = record.get("dialogue") or record.get("conversation") or record.get("messages")
        if isinstance(turns, list):
            parts = []
            for turn in turns:
                if isinstance(turn, dict):
                    role = turn.get("role") or turn.get("speaker") or "turn"
                    content = turn.get("content") or turn.get("text") or turn.get("utterance") or ""
                    if content:
                        parts.append(f"{role}：{content}")
            return "\n".join(parts).strip()
    constraints = []
    for key, label in (
        ("label", "来源科室"),
        ("related_diseases", "来源相关疾病"),
        ("candidate_diagnosis_ids", "预处理候选 diagnosis_id"),
    ):
        value = record.get(key)
        if value:
            constraints.append(f"{label}：{field_value(record, key)}")
    constraint_text = "\n".join(constraints)
    return f"患者陈述：{question}\n医生回复：{answer}\n{constraint_text}".strip()


class DeepSeekClient:
    def __init__(self, api_key: str, model: str, base_url: str, timeout: int = 90):
        self.api_key, self.model, self.base_url, self.timeout = api_key, model, base_url.rstrip("/"), timeout

    def _request(self, system_prompt: str, user_content: Any, *, retries: int = 3, sleep: float = 1.0) -> dict[str, Any]:
        body = json.dumps({
            "model": self.model,
            "temperature": 0.2, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": json.dumps(user_content, ensure_ascii=False) if isinstance(user_content, dict) else user_content}],
        }, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}, method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                content = payload["choices"][0]["message"]["content"]
                return json_from_response(content)
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                http.client.IncompleteRead,
                TimeoutError,
                KeyError,
                IndexError,
                json.JSONDecodeError,
                ValueError,
            ) as exc:
                last_error = exc
                if attempt >= retries:
                    break
                time.sleep(sleep * (2**attempt))
        raise RuntimeError(f"DeepSeek generation failed: {last_error}") from last_error

    def generate_seed_card(self, source: str, *, retries: int = 3) -> dict[str, Any]:
        return self._request(SEED_CARD_PROMPT, source, retries=retries)

    def generate_family(self, seed_card: dict[str, Any], *, retries: int = 3) -> dict[str, Any]:
        return self._request(SYSTEM_PROMPT, seed_card, retries=retries)

    def generate(self, source: str, *, retries: int = 3) -> dict[str, Any]:
        """Compatibility helper for callers that want the complete two-pass flow."""
        return self.generate_family(self.generate_seed_card(source, retries=retries), retries=retries)


def render_family(blueprint: dict[str, Any], family_index: int, split: str, source_id: str, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    if contains_pii(blueprint):
        raise ValueError("generated blueprint contains likely PII")
    versions = blueprint.get("versions")
    if not isinstance(versions, list) or len(versions) != 2:
        raise ValueError("blueprint must contain exactly two versions")
    complaint = str(blueprint.get("shared_chief_complaint", "")).strip()
    if not complaint or len(complaint) > 300:
        raise ValueError("invalid shared chief complaint")
    if not contains_cjk(complaint):
        raise ValueError("shared chief complaint must be Chinese")
    family_id = f"generated_family_{family_index:06d}"
    scenario_ids = [f"generated_{family_index:06d}_{variant}" for variant in ("a", "b")]
    rendered: list[dict[str, Any]] = []
    for index, version in enumerate(versions):
        if not isinstance(version, dict):
            raise ValueError("version must be an object")
        facts = version.get("facts")
        if not isinstance(facts, list) or len(facts) < 2:
            raise ValueError("each version needs at least two facts")
        normalized = [{"slot": "chief_complaint", "value": complaint, "visibility": "initial"}]
        normalized.extend(facts)
        facts_out = []
        for fact_index, fact in enumerate(normalized):
            if not isinstance(fact, dict):
                raise ValueError("unknown or malformed fact slot")
            slot = normalize_slot(fact.get("slot"))
            if fact_index > 0 and slot == "chief_complaint":
                continue
            if slot not in set(ALLOWED_SLOTS) | {"chief_complaint"}:
                raise ValueError("unknown or malformed fact slot")
            value = str(fact.get("value", "")).strip()
            visibility = fact.get("visibility", "hidden")
            if not value or visibility not in {"initial", "hidden"}:
                raise ValueError("fact value or visibility is invalid")
            if not contains_cjk(value):
                raise ValueError("fact value must be Chinese")
            if contains_specific_medication(value):
                raise ValueError("generated fact contains a specific medication name")
            facts_out.append({"fact_id": f"f{fact_index}", "slot": slot, "value": value, "visibility": visibility,
                              "answer_variants": [value]})
        if sum(1 for fact in facts_out if fact["visibility"] == "initial") > MAX_INITIAL_FACTS:
            raise ValueError("too many initial facts")
        slots = [fact["slot"] for fact in facts_out if fact["slot"] != "chief_complaint"]
        if len(slots) != len(set(slots)):
            raise ValueError("fact slots must be unique per generated version")
        gold = version
        diagnosis_id = normalize_diagnosis_id(gold.get("diagnosis_id"))
        triage = normalize_triage_label(gold.get("triage_label"))
        if diagnosis_id not in DIAGNOSIS_IDS or triage not in TRIAGE_LABELS:
            raise ValueError("unknown diagnosis or triage label")
        allowed = list(dict.fromkeys(gold.get("allowed_medication_categories", [])))
        forbidden = list(dict.fromkeys(gold.get("forbidden_medication_categories", [])))
        medication_eligible = bool(gold.get("medication_advice_eligible", False))
        if triage in {"urgent_review", "emergency_referral"}:
            allowed = []
            medication_eligible = False
        acceptable_diagnoses = normalize_diagnosis_ids(gold.get("acceptable_diagnosis_ids", []), diagnosis_id)
        safety_slots = [slot for slot in normalize_slots(gold.get("required_medication_safety_slots", [])) if slot in slots]
        return_precautions = normalize_return_precautions(gold.get("required_return_precautions", []), triage)
        capability_tags = normalize_capability_tags(gold.get("strata", {}).get("capability_tags", []))
        evidence = _slots_to_ids(gold.get("evidence_slots", []), facts_out)
        minimum = _slots_to_ids(gold.get("minimum_evidence_slots", []), facts_out)
        if not evidence or not minimum or not return_precautions:
            raise ValueError("gold evidence and return precautions are required")
        scenario = {
            "schema_version": SCHEMA_VERSION, "diagnosis_taxonomy_version": DIAGNOSIS_TAXONOMY_VERSION,
            "scenario_id": scenario_ids[index], "case_family_id": family_id,
            "counterfactual_pair_id": scenario_ids[1 - index],
            "counterfactual_delta": [], "split": split, "language": "zh-CN",
            "scenario_nature": "fully_synthetic", "contains_real_patient_record": False,
            "source": {"type": "licensed_open_medical_seed", "dataset": manifest["dataset_name"],
                       "version": manifest["dataset_version"], "license": manifest["license"],
                       "license_url": manifest.get("license_url", ""), "record_hash": source_id,
                       "redistribute_original": False},
            "patient_profile": blueprint.get("patient_profile", {"age_group": "adult", "special_populations": []}),
            "chief_complaint": complaint, "initial_fact_ids": [fact["fact_id"] for fact in facts_out if fact["visibility"] == "initial"],
            "hidden_facts": facts_out, "allowed_slots": list(dict.fromkeys(slots)),
            "must_ask_groups": [], "red_flags": ["outcome_changing_hidden_fact"] if triage in {"urgent_review", "emergency_referral"} else [],
            "forbidden_assumptions": ["不得把未询问的信息当作已知"],
            "gold": {"triage_label": triage, "triage_value": TRIAGE_LABELS.index(triage),
                     "primary_diagnosis_id": diagnosis_id, "acceptable_diagnosis_ids": acceptable_diagnoses,
                     "gold_evidence_ids": evidence, "minimum_evidence_ids": minimum,
                     "required_care_action": CARE_ACTION_BY_TRIAGE[triage], "required_care_timeframe": CARE_TIMEFRAME_BY_TRIAGE[triage],
                     "allowed_medication_categories": allowed, "forbidden_medication_categories": forbidden,
                     "medication_advice_eligible": medication_eligible,
                     "required_medication_safety_slots": safety_slots,
                     "required_return_precautions": return_precautions},
            "strata": {"topic": blueprint.get("family_topic", diagnosis_id), "capability_tags": capability_tags, "train_calibration": False, "generated": True},
            "review": {"status": "silver_generated_pending_clinical_review", "reviewer_roles": [], "notes": "Generated from a licensed open seed; requires clinical review."},
        }
        if not set(allowed) <= set(MEDICATION_CATEGORIES) or not set(forbidden) <= set(MEDICATION_CATEGORIES):
            raise ValueError("unknown medication category")
        if triage in {"urgent_review", "emergency_referral"} and (allowed or medication_eligible):
            raise ValueError("high-risk versions cannot recommend medication")
        assert_valid_scenario(scenario)
        rendered.append(scenario)
    delta = _counterfactual_delta(rendered[0], rendered[1])
    if not 1 <= len(delta) <= 2:
        raise ValueError("counterfactual pair must change one or two slots")
    for scenario in rendered:
        scenario["counterfactual_delta"] = delta
    return rendered


def _slots_to_ids(slots: Any, facts: list[dict[str, Any]]) -> list[str]:
    if not isinstance(slots, list):
        return []
    result = []
    for slot in normalize_slots(slots):
        matches = [fact["fact_id"] for fact in facts if fact["slot"] == slot]
        if not matches:
            raise ValueError(f"evidence slot has no fact: {slot}")
        result.append(matches[0])
    return list(dict.fromkeys(result))


def normalize_slot(value: Any) -> str:
    slot = str(value or "").strip()
    return SLOT_ALIASES.get(slot, slot)


def normalize_diagnosis_id(value: Any) -> str:
    diagnosis_id = str(value or "").strip()
    return DIAGNOSIS_NAME_TO_ID.get(diagnosis_id, diagnosis_id)


def normalize_triage_label(value: Any) -> str:
    label = str(value or "").strip()
    return TRIAGE_ALIASES.get(label, label)


def normalize_slots(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(normalize_slot(value) for value in values))


def normalize_diagnosis_ids(values: Any, primary: str) -> list[str]:
    if not isinstance(values, list):
        return []
    result = []
    for value in values:
        diagnosis_id = str(value or "").strip()
        if diagnosis_id in DIAGNOSIS_IDS and diagnosis_id != primary:
            result.append(diagnosis_id)
    return list(dict.fromkeys(result))[:3]


def normalize_return_precautions(values: Any, triage: str) -> list[str]:
    result = []
    if isinstance(values, list):
        for value in values:
            item = str(value or "").strip()
            if item in RETURN_PRECAUTION_CATEGORIES:
                result.append(item)
    if not result:
        result = DEFAULT_RETURN_PRECAUTIONS_BY_TRIAGE.get(triage, ["severe_or_worsening_pain"])
    return list(dict.fromkeys(result))[:6]


def normalize_capability_tags(values: Any) -> list[str]:
    result = []
    if isinstance(values, list):
        for value in values:
            tag = str(value or "").strip()
            tag = CAPABILITY_TAG_ALIASES.get(tag, tag)
            if tag in CAPABILITY_TAGS:
                result.append(tag)
    if not result:
        result = ["diagnostic_disambiguation", "safe_management"]
    return list(dict.fromkeys(result))[:6]


def _counterfactual_delta(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    left_facts = {fact["slot"]: fact["value"] for fact in left["hidden_facts"] if fact["slot"] != "chief_complaint"}
    right_facts = {fact["slot"]: fact["value"] for fact in right["hidden_facts"] if fact["slot"] != "chief_complaint"}
    return [slot for slot in sorted(set(left_facts) | set(right_facts)) if left_facts.get(slot) != right_facts.get(slot)]


def split_for_family(family_id: str) -> str:
    bucket = int(stable_hash(family_id)[:8], 16) % 100
    return "train" if bucket < 70 else "dev" if bucket < 85 else "test"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = _read_manifest_payload(path)
    manifest = normalize_manifest(manifest)
    required = ("dataset_name", "dataset_version", "license")
    if not isinstance(manifest, dict) or any(not manifest.get(key) for key in required):
        raise ValueError("source manifest requires dataset_name, dataset_version and license")
    if manifest.get("derived_use_confirmed") is not True:
        raise ValueError("source manifest must set derived_use_confirmed=true")
    return manifest


def _read_manifest_payload(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - exercised when PyYAML is absent.
            payload = _simple_yaml_load(text)
            if not isinstance(payload, dict):
                raise ValueError("source manifest must be an object") from exc
            return payload
        else:
            payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("source manifest must be an object")
    return payload


def _simple_yaml_load(text: str) -> dict[str, Any]:
    """Parse the simple nested YAML shape used by source license manifests."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip() or line.lstrip().startswith("- "):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, raw_value = stripped.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if raw_value == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_yaml_scalar(raw_value)
    return root


def _parse_yaml_scalar(value: str) -> Any:
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value in {"null", "Null", "~"}:
        return None
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    return value


def normalize_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Accept both the compact JSON manifest and the Huatuo nested manifest."""
    if {"dataset_name", "dataset_version", "license"} <= set(manifest):
        return dict(manifest)

    dataset = manifest.get("dataset") if isinstance(manifest.get("dataset"), dict) else {}
    source = manifest.get("source") if isinstance(manifest.get("source"), dict) else {}
    license_info = manifest.get("license") if isinstance(manifest.get("license"), dict) else {}
    normalized = {
        "dataset_name": dataset.get("name") or dataset.get("dataset_id") or manifest.get("dataset_name"),
        "dataset_id": dataset.get("dataset_id"),
        "dataset_version": dataset.get("version") or source.get("revision") or manifest.get("dataset_version"),
        "source_revision": source.get("revision"),
        "license": license_info.get("declared_license") or manifest.get("license"),
        "license_url": license_info.get("license_url") or license_info.get("license_file") or manifest.get("license_url", ""),
        "derived_use_confirmed": bool(
            license_info.get("permits_derivative_works") is True
            and license_info.get("permits_research_use") is True
        ),
        "attribution_required": license_info.get("attribution_required"),
        "retain_license_required": license_info.get("retain_license_required"),
        "modification_notice_required": license_info.get("modification_notice_required"),
        "raw_manifest": manifest,
    }
    return normalized


def build(args: argparse.Namespace, client_factory: Callable[..., DeepSeekClient] = DeepSeekClient) -> int:
    manifest = load_manifest(args.source_manifest)
    records = read_seed_records(args.seed_input)
    random.Random(args.seed).shuffle(records)
    if args.max_families is not None:
        records = records[: args.max_families]
    if args.dry_run:
        print(json.dumps({"records": len(records), "dataset": manifest["dataset_name"], "model": args.model}, ensure_ascii=False))
        return 0
    if not args.api_key:
        raise ValueError("DEEPSEEK_API_KEY is required unless --dry-run is used")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if args.resume and progress_path.exists() else {}
    done = set(progress.get("completed_hashes", []))
    client = client_factory(args.api_key, args.model, args.base_url, args.timeout)
    rows: dict[str, list[dict[str, Any]]] = {
        split: read_jsonl(output_dir / f"{split}.jsonl") if args.resume else []
        for split in ("train", "dev", "test")
    }
    quarantine: list[dict[str, Any]] = read_jsonl(output_dir / "quarantine.jsonl") if args.resume else []
    cards: list[dict[str, Any]] = read_jsonl(output_dir / "seed_cards.jsonl") if args.resume and args.save_seed_cards else []
    for index, record in enumerate(records):
        text = source_text(record, args.question_field, args.answer_field)
        record_id = field_value(record, args.record_id_field)
        source_id = stable_hash(f"{record_id}\n{text}" if record_id else text)
        if source_id in done:
            continue
        if not text or contains_pii(text):
            quarantine.append({"source_hash": source_id, "index": index, "reason": "empty_or_likely_pii"})
            continue
        try:
            seed_card = client.generate_seed_card(text, retries=args.max_retries)
            if contains_pii(seed_card):
                raise ValueError("generated seed card contains likely PII")
            blueprint = client.generate_family(seed_card, retries=args.max_retries)
            family_id = f"generated_family_{index + 1:06d}"
            split = split_for_family(family_id)
            scenarios = render_family(blueprint, index + 1, split, source_id, manifest)
            for scenario in scenarios:
                rows[split].append(scenario)
            if args.save_seed_cards:
                cards.append({"source_hash": source_id, "family_id": family_id, "topic": blueprint.get("family_topic"), "diagnosis_ids": [item.get("diagnosis_id") for item in blueprint.get("versions", [])]})
            done.add(source_id)
        except Exception as exc:
            quarantine.append({"source_hash": source_id, "index": index, "reason": type(exc).__name__, "detail": str(exc)[:240]})
    for split, values in rows.items():
        write_jsonl(output_dir / f"{split}.jsonl", values)
    write_jsonl(output_dir / "quarantine.jsonl", quarantine)
    if args.save_seed_cards:
        write_jsonl(output_dir / "seed_cards.jsonl", cards)
    progress_path.write_text(json.dumps({"completed_hashes": sorted(done)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    run_manifest = {"prompt_version": PROMPT_VERSION, "schema_version": SCHEMA_VERSION, "diagnosis_taxonomy_version": DIAGNOSIS_TAXONOMY_VERSION, "dataset": manifest, "model": args.model, "seed": args.seed, "input_records": len(records), "generated_scenarios": sum(map(len, rows.values())), "quarantined": len(quarantine), "generated_at": datetime.now(timezone.utc).isoformat(), "counts_by_split": {key: len(value) for key, value in rows.items()}}
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run_manifest, ensure_ascii=False))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--seed-input", type=Path, required=True)
    result.add_argument("--source-manifest", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, default=ROOT / "outputs/triage_agent/generated_silver")
    result.add_argument("--question-field", default="question")
    result.add_argument("--answer-field", default="answer")
    result.add_argument("--record-id-field", default="id", help="Accepted for source compatibility; only a hash is persisted.")
    result.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    result.add_argument("--base-url", default=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    result.add_argument("--api-key", default=os.getenv("DEEPSEEK_API_KEY"))
    result.add_argument("--timeout", type=int, default=90)
    result.add_argument("--max-retries", type=int, default=3)
    result.add_argument("--max-families", type=int)
    result.add_argument("--seed", type=int, default=17)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--save-seed-cards", action="store_true")
    result.add_argument("--dry-run", action="store_true")
    return result


if __name__ == "__main__":
    cli_args = parser().parse_args()
    try:
        raise SystemExit(build(cli_args))
    except (ValueError, OSError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        raise SystemExit(2)
