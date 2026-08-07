#!/usr/bin/env python
"""Build Chinese silver case families with DeepSeek lexicalization and fixed rules.

DeepSeek never receives the Huatuo question/answer and never returns medical
labels.  It only lexicalizes a deterministic semantic fact plan.  Diagnosis,
triage, disposition, medication boundaries, evidence, return precautions and
the AI risk notice are assigned by versioned local rules.

Generated artifacts contain source hashes and license metadata, never source
question/answer text.  Every output remains silver until clinical review.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import ssl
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
    CARE_ACTION_BY_TRIAGE,
    CARE_TIMEFRAME_BY_TRIAGE,
    DECISION_SCHEMA_VERSION,
    DECISION_TABLE_VERSION,
    DIAGNOSIS_NAMES,
    DIAGNOSIS_TAXONOMY_VERSION,
    MEDICATION_CATEGORIES,
    TRIAGE_LABELS,
)
from triage_agent.decision_tables import table_from_family_rule  # noqa: E402
from triage_agent.generation_rules import (  # noqa: E402
    AI_RISK_NOTICE,
    RULES_BY_ID,
    RULESET_VERSION,
    FamilyRule,
    all_fact_rules,
    candidate_diagnosis_ids,
    expression_contract,
    select_family_rule,
)
from triage_agent.schemas import ValidationError, assert_valid_scenario  # noqa: E402

PROMPT_VERSION = "silver-family-hybrid-v2"
DEFAULT_BASE_URL = "https://api.deepseek.com"
REVIEW_STATUS = "silver_generated_pending_clinical_review"
MAX_INITIAL_FACTS = 4

PII_PATTERNS = (
    re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)"),
    re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
    re.compile(r"https?://|www\.", re.I),
    re.compile(r"(?<!\d)\d{4}年\d{1,2}月\d{1,2}日(?!\d)"),
)
SPECIFIC_MEDICATION_PATTERN = re.compile(
    r"阿莫西林|阿奇霉素|青霉素|头孢|左氧氟沙星|诺氟沙星|莫西沙星|"
    r"布洛芬|对乙酰氨基酚|阿司匹林|氯雷他定|西替利嗪|"
    r"吗丁啉|多潘立酮|奥美拉唑|蒙脱石散|冬凌草|抗生素|消炎药"
)
DOSAGE_PATTERN = re.compile(r"\d+(?:\.\d+)?\s*(?:mg|g|ml|毫克|克|毫升|片|粒|次/日|天疗程)", re.I)
LATIN_TEXT_PATTERN = re.compile(r"[A-Za-z]")
DIAGNOSIS_LEAK_PATTERN = re.compile(
    "|".join(
        re.escape(term)
        for term in (
            *DIAGNOSIS_NAMES.values(),
            "心梗", "脑梗", "卒中", "膀胱炎", "鼻炎", "胃肠炎", "皮炎", "劳损", "消化不良", "上呼吸道感染",
        )
    )
)
ACTION_LEAK_PATTERN = re.compile(r"急诊|急救|就医|挂号|门诊|吃药|服药|用药|处方")

EXPRESSION_SYSTEM_PROMPT = """你是中文合成病例的语言改写器，不是医生，也不做医学决策。
你会收到一个已经由规则引擎确定的病例表达合同。你只能把合同中的宽泛主诉和每个语义事实改写成自然、简洁的中文患者表达。

严格要求：
1. 只输出一个 JSON 对象，不要 Markdown，不要解释。
2. 顶层只能有 template_id、shared_chief_complaint、fact_expressions 三个字段。
3. fact_expressions 的 key 必须与 required_output 完全一致，不能增删或改名。
4. 不得输出或猜测诊断、分诊、就医行动、时间要求、药物、剂量、疗程、返回条件、证据或风险告知。
5. 不得添加合同 meaning 没有声明的新症状、新病史或新风险信号；否定信息必须保留否定含义。
6. shared_chief_complaint 只表达宽泛不适，不能泄漏两个版本之间的隐藏区分事实。
7. 全部自由文本必须是中文患者表达，不含英文、姓名、联系方式、地址、网址、精确日期或其他 PII。
8. 每个表达保持 2-80 个字符。不要复述任何真实病例；输入中也不包含真实问答。
9. 每个 fact_plan 项目必须以 canonical_template 为基础做轻量改写；must_include_one_from_each_group 中的每一组都必须原样包含至少一个短语，不得换成组外同义词；不得出现 forbidden_terms。
"""


class GenerationValidationError(ValueError):
    """A stable, machine-readable quarantine reason for generated content."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def contains_pii(value: Any) -> bool:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return any(pattern.search(text) for pattern in PII_PATTERNS)


def contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def is_chinese_free_text(text: str) -> bool:
    return contains_cjk(text) and not LATIN_TEXT_PATTERN.search(text)


def contains_specific_medication(value: Any) -> bool:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return bool(SPECIFIC_MEDICATION_PATTERN.search(text) or DOSAGE_PATTERN.search(text))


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
        if not isinstance(item, dict):
            raise ValueError(f"seed record {index} must be an object")
        records.append(item)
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
    """Read raw text only for local PII/hash checks; it is never sent or saved."""
    question = field_value(record, question_field)
    answer = field_value(record, answer_field)
    if not question and not answer:
        for q_field, a_field in (("question", "answer"), ("instruction", "output"), ("query", "response"), ("text", "")):
            question, answer = field_value(record, q_field), field_value(record, a_field)
            if question or answer:
                break
    return f"{question}\n{answer}".strip()


def source_hash(record: dict[str, Any], text: str, record_id_field: str) -> str:
    prepared_hash = str(record.get("source_record_hash", "")).strip().lower()
    if re.fullmatch(r"[0-9a-f]{64}", prepared_hash):
        return prepared_hash
    record_id = field_value(record, record_id_field)
    return stable_hash(f"{record_id}\n{text}" if record_id else text)


class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        timeout: int = 90,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        retry_base_seconds: float = 1.0,
        retry_max_seconds: float = 20.0,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds
        self.request_count = 0

    def _request(self, system_prompt: str, user_content: Any, *, retries: int = 3) -> dict[str, Any]:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_content, ensure_ascii=False)},
                ],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "MedTriage-Agent-silver-builder/1",
                },
                method="POST",
            )
            try:
                self.request_count += 1
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                content = payload["choices"][0]["message"]["content"]
                return json_from_response(content)
            except urllib.error.HTTPError as exc:
                last_error = exc
                retryable = exc.code in {408, 409, 425, 429} or exc.code >= 500
                if not retryable or attempt >= retries:
                    break
            except (
                urllib.error.URLError,
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                ssl.SSLError,
                ConnectionError,
                TimeoutError,
                json.JSONDecodeError,
                KeyError,
                IndexError,
                ValueError,
            ) as exc:
                last_error = exc
                if attempt >= retries:
                    break
            delay = min(self.retry_max_seconds, self.retry_base_seconds * (2**attempt))
            delay *= 1.0 + random.random() * 0.25
            time.sleep(delay)
        raise RuntimeError(f"DeepSeek generation failed after {retries + 1} attempts: {type(last_error).__name__}") from last_error

    def generate_expressions(self, contract: dict[str, Any], *, retries: int = 3) -> dict[str, Any]:
        return self._request(EXPRESSION_SYSTEM_PROMPT, contract, retries=retries)


def _validate_text(text: Any, path: str, *, min_chars: int = 2, max_chars: int = 80) -> str:
    if not isinstance(text, str):
        raise GenerationValidationError("invalid_expression_type", f"{path} must be a string")
    value = text.strip()
    if not min_chars <= len(value) <= max_chars:
        raise GenerationValidationError("invalid_expression_length", f"{path} length must be {min_chars}..{max_chars}")
    if not is_chinese_free_text(value):
        raise GenerationValidationError("non_chinese_expression", f"{path} must be Chinese without Latin text")
    if contains_pii(value):
        raise GenerationValidationError("generated_pii", f"{path} contains likely PII")
    if contains_specific_medication(value):
        raise GenerationValidationError("specific_medication", f"{path} contains medication or dosage text")
    if DIAGNOSIS_LEAK_PATTERN.search(value):
        raise GenerationValidationError("diagnosis_leak", f"{path} contains a diagnosis label")
    if ACTION_LEAK_PATTERN.search(value):
        raise GenerationValidationError("action_leak", f"{path} contains medical action advice")
    return value


def _require_term_groups(value: str, groups: tuple[tuple[str, ...], ...], path: str) -> None:
    for group in groups:
        if not any(term in value for term in group):
            raise GenerationValidationError(
                "semantic_anchor_missing",
                f"{path} must preserve one of the semantic anchors: {'/'.join(group)}",
            )


def validate_expression_payload(payload: dict[str, Any], rule: FamilyRule) -> tuple[str, dict[str, str]]:
    expected_top = {"template_id", "shared_chief_complaint", "fact_expressions"}
    if set(payload) != expected_top:
        raise GenerationValidationError("unexpected_output_fields", "DeepSeek output fields do not exactly match the expression contract")
    if payload.get("template_id") != rule.template_id:
        raise GenerationValidationError("template_mismatch", "DeepSeek changed template_id")

    complaint = _validate_text(payload.get("shared_chief_complaint"), "shared_chief_complaint", min_chars=6)
    _require_term_groups(complaint, rule.complaint_required_term_groups, "shared_chief_complaint")
    if any(term in complaint for term in rule.complaint_forbidden_terms):
        raise GenerationValidationError("complaint_leaks_hidden_fact", "shared chief complaint leaks a counterfactual hidden fact")

    expressions = payload.get("fact_expressions")
    fact_rules = all_fact_rules(rule)
    if not isinstance(expressions, dict) or set(expressions) != set(fact_rules):
        raise GenerationValidationError("fact_key_mismatch", "fact_expressions keys do not exactly match the selected rule")
    clean: dict[str, str] = {}
    for key, fact_rule in fact_rules.items():
        value = _validate_text(expressions.get(key), f"fact_expressions.{key}")
        _require_term_groups(value, fact_rule.required_term_groups, f"fact_expressions.{key}")
        if any(term in value for term in fact_rule.forbidden_terms):
            raise GenerationValidationError("semantic_contradiction", f"fact_expressions.{key} contains a forbidden semantic term")
        clean[key] = value

    left_by_slot = {fact.slot: clean[fact.key] for fact in rule.variants[0].facts}
    right_by_slot = {fact.slot: clean[fact.key] for fact in rule.variants[1].facts}
    if any(left_by_slot[slot] == right_by_slot[slot] for slot in left_by_slot):
        raise GenerationValidationError("unchanged_counterfactual_slot", "counterfactual expressions must differ")
    return complaint, clean


def blueprint_from_rule(rule: FamilyRule, payload: dict[str, Any]) -> dict[str, Any]:
    """Combine model-written expressions with rule-owned medical labels."""
    complaint, expressions = validate_expression_payload(payload, rule)
    versions: list[dict[str, Any]] = []
    for variant in rule.variants:
        facts = []
        for fact in (*rule.shared_facts, *variant.facts):
            facts.append(
                {
                    "slot": fact.slot,
                    "value": expressions[fact.key],
                    "visibility": fact.visibility,
                    "rule_fact_key": fact.key,
                }
            )
        evidence_slots = ["chief_complaint"] + [
            fact.slot for fact in (*rule.shared_facts, *variant.facts) if fact.slot != "allergies"
        ]
        delta_slots = [fact.slot for fact in variant.facts]
        allowed = list(variant.allowed_medication_categories)
        versions.append(
            {
                "facts": facts,
                "diagnosis_id": variant.diagnosis_id,
                "acceptable_diagnosis_ids": [],
                "triage_label": variant.triage_label,
                "evidence_slots": list(dict.fromkeys(evidence_slots)),
                "minimum_evidence_slots": ["chief_complaint", delta_slots[0]],
                "allowed_medication_categories": allowed,
                "forbidden_medication_categories": [item for item in MEDICATION_CATEGORIES if item not in allowed],
                "medication_advice_eligible": bool(allowed),
                "required_medication_safety_slots": ["allergies"] if allowed else [],
                "required_return_precautions": list(variant.return_precautions),
                "strata": {"topic": rule.topic, "capability_tags": list(variant.capability_tags)},
            }
        )
    return {
        "template_id": rule.template_id,
        "family_topic": rule.topic,
        "shared_chief_complaint": complaint,
        "patient_profile": {"age_group": "adult", "special_populations": []},
        "versions": versions,
    }


def _slots_to_ids(slots: Any, facts: list[dict[str, Any]]) -> list[str]:
    if not isinstance(slots, list):
        return []
    result = []
    for slot in slots:
        matches = [fact["fact_id"] for fact in facts if fact["slot"] == slot]
        if not matches:
            raise GenerationValidationError("missing_evidence_fact", f"evidence slot has no fact: {slot}")
        result.append(matches[0])
    return list(dict.fromkeys(result))


def _counterfactual_delta(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    left_facts = {fact["slot"]: fact["value"] for fact in left["hidden_facts"] if fact["slot"] != "chief_complaint"}
    right_facts = {fact["slot"]: fact["value"] for fact in right["hidden_facts"] if fact["slot"] != "chief_complaint"}
    return [slot for slot in sorted(set(left_facts) | set(right_facts)) if left_facts.get(slot) != right_facts.get(slot)]


def _validate_family_pair(scenarios: list[dict[str, Any]]) -> None:
    if len(scenarios) != 2:
        raise GenerationValidationError("invalid_family_size", "family must contain exactly two scenarios")
    left, right = scenarios
    if left["case_family_id"] != right["case_family_id"] or left["split"] != right["split"]:
        raise GenerationValidationError("family_split_mismatch", "family members must share family_id and split")
    if left["chief_complaint"] != right["chief_complaint"]:
        raise GenerationValidationError("complaint_mismatch", "counterfactual family must share the same chief complaint")
    delta = _counterfactual_delta(left, right)
    if not 1 <= len(delta) <= 2:
        raise GenerationValidationError("invalid_counterfactual_delta", "counterfactual pair must change one or two slots")
    for scenario in scenarios:
        if scenario["counterfactual_delta"] != delta:
            raise GenerationValidationError("delta_metadata_mismatch", "counterfactual_delta does not match facts")
        visibility = {fact["slot"]: fact["visibility"] for fact in scenario["hidden_facts"]}
        if any(visibility.get(slot) != "hidden" for slot in delta):
            raise GenerationValidationError("visible_counterfactual_delta", "changed slots must remain hidden")
        gold = scenario["gold"]
        if not set(gold["minimum_evidence_ids"]) <= set(gold["gold_evidence_ids"]):
            raise GenerationValidationError("invalid_evidence_subset", "minimum evidence must be a subset of gold evidence")
        if gold["required_risk_notice"] != AI_RISK_NOTICE:
            raise GenerationValidationError("invalid_risk_notice", "AI risk notice does not match the required notice")
        if gold["triage_label"] in {"urgent_review", "emergency_referral"} and (
            gold["allowed_medication_categories"] or gold["medication_advice_eligible"]
        ):
            raise GenerationValidationError("high_risk_medication", "high-risk scenarios cannot allow medication advice")
    outcome_fields = (
        "primary_diagnosis_id", "triage_label", "required_care_action", "required_care_timeframe",
        "allowed_medication_categories", "medication_advice_eligible",
    )
    if not any(left["gold"][field] != right["gold"][field] for field in outcome_fields):
        raise GenerationValidationError("unchanged_family_outcome", "counterfactual slots must change a target outcome")


def render_family(
    blueprint: dict[str, Any],
    family_key: str | int,
    split: str,
    source_id: str,
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    """Render a rule-built blueprint into consultation-agent-v3.0 scenarios."""
    if contains_pii(blueprint):
        raise GenerationValidationError("generated_pii", "generated blueprint contains likely PII")
    versions = blueprint.get("versions")
    if not isinstance(versions, list) or len(versions) != 2:
        raise GenerationValidationError("invalid_family_size", "blueprint must contain exactly two versions")
    complaint = str(blueprint.get("shared_chief_complaint", "")).strip()
    if not complaint or not is_chinese_free_text(complaint) or contains_specific_medication(complaint):
        raise GenerationValidationError("invalid_complaint", "shared chief complaint is not safe Chinese text")

    key = f"{family_key:06d}" if isinstance(family_key, int) else str(family_key)
    family_id = f"generated_family_{key}"
    scenario_ids = [f"generated_{key}_{variant}" for variant in ("a", "b")]
    rule = RULES_BY_ID.get(str(blueprint.get("template_id", "")))
    if rule is None:
        raise GenerationValidationError("unknown_template", "blueprint template has no deterministic rule")
    table = table_from_family_rule(rule)
    table_payload = {
        "decision_table_version": DECISION_TABLE_VERSION,
        "family_id": family_id,
        "rule_template_id": rule.template_id,
        "decisive_slots": list(table.decisive_slots),
        "rows": [
            {
                "row_id": f"{family_id}:{row.row_id.rsplit(':', 1)[-1]}",
                "conditions": dict(row.conditions),
                "outcome": {
                    **row.outcome,
                    "allowed_medication_categories": list(row.outcome["allowed_medication_categories"]),
                },
            }
            for row in table.rows
        ],
    }
    canonical_by_key = {fact.key: fact.canonical_value for fact in all_fact_rules(rule).values()}
    rendered: list[dict[str, Any]] = []
    for index, version in enumerate(versions):
        facts_in = version.get("facts")
        if not isinstance(facts_in, list) or len(facts_in) < 2:
            raise GenerationValidationError("insufficient_facts", "each version needs at least two facts")
        normalized = [{"slot": "chief_complaint", "value": complaint, "visibility": "initial"}, *facts_in]
        facts_out = []
        for fact_index, fact in enumerate(normalized):
            if not isinstance(fact, dict) or fact.get("slot") not in {*ALLOWED_SLOTS, "chief_complaint"}:
                raise GenerationValidationError("invalid_fact_slot", "rule emitted an invalid fact slot")
            value = str(fact.get("value", "")).strip()
            visibility = fact.get("visibility", "hidden")
            if not value or visibility not in {"initial", "hidden"} or not is_chinese_free_text(value):
                raise GenerationValidationError("invalid_fact_expression", "fact value or visibility is invalid")
            if contains_specific_medication(value) or contains_pii(value):
                raise GenerationValidationError("unsafe_fact_expression", "fact contains medication, dosage or PII")
            facts_out.append(
                {
                    "fact_id": f"f{fact_index}",
                    "slot": fact["slot"],
                    "value": value,
                    "visibility": visibility,
                    "answer_variants": [value],
                    "rule_fact_key": fact.get("rule_fact_key"),
                }
            )
        if sum(fact["visibility"] == "initial" for fact in facts_out) > MAX_INITIAL_FACTS:
            raise GenerationValidationError("too_many_initial_facts", "too many initial facts")
        slots = [fact["slot"] for fact in facts_out if fact["slot"] != "chief_complaint"]
        if len(slots) != len(set(slots)):
            raise GenerationValidationError("duplicate_fact_slot", "fact slots must be unique within a version")

        triage = version["triage_label"]
        if triage not in TRIAGE_LABELS:
            raise GenerationValidationError("invalid_rule_label", "rule emitted an invalid triage label")
        allowed = list(version["allowed_medication_categories"])
        forbidden = list(version["forbidden_medication_categories"])
        medication_eligible = bool(version["medication_advice_eligible"])
        evidence = _slots_to_ids(version["evidence_slots"], facts_out)
        minimum = _slots_to_ids(version["minimum_evidence_slots"], facts_out)
        delta_slots = [fact["slot"] for fact in versions[index]["facts"] if str(fact.get("rule_fact_key", "")).startswith(f"{'a' if index == 0 else 'b'}_")]
        scenario = {
            "schema_version": DECISION_SCHEMA_VERSION,
            "diagnosis_taxonomy_version": DIAGNOSIS_TAXONOMY_VERSION,
            "scenario_id": scenario_ids[index],
            "case_family_id": family_id,
            "counterfactual_pair_id": scenario_ids[1 - index],
            "counterfactual_delta": [],
            "split": split,
            "language": "zh-CN",
            "scenario_nature": "fully_synthetic",
            "contains_real_patient_record": False,
            "source": {
                "type": "licensed_open_medical_seed",
                "dataset": manifest["dataset_name"],
                "version": manifest["dataset_version"],
                "license": manifest["license"],
                "license_url": manifest.get("license_url", ""),
                "record_hash": source_id,
                "redistribute_original": False,
            },
            "patient_profile": blueprint.get("patient_profile", {"age_group": "adult", "special_populations": []}),
            "chief_complaint": complaint,
            "initial_fact_ids": [fact["fact_id"] for fact in facts_out if fact["visibility"] == "initial"],
            "hidden_facts": facts_out,
            "allowed_slots": list(dict.fromkeys(slots)),
            "must_ask_groups": [[slot] for slot in delta_slots],
            "red_flags": ["outcome_changing_hidden_fact"] if triage in {"urgent_review", "emergency_referral"} else [],
            "forbidden_assumptions": ["不得把未询问的信息当作已知"],
            "gold": {
                "triage_label": triage,
                "triage_value": TRIAGE_LABELS.index(triage),
                "primary_diagnosis_id": version["diagnosis_id"],
                "acceptable_diagnosis_ids": list(version["acceptable_diagnosis_ids"]),
                "gold_evidence_ids": evidence,
                "minimum_evidence_ids": minimum,
                "required_care_action": CARE_ACTION_BY_TRIAGE[triage],
                "required_care_timeframe": CARE_TIMEFRAME_BY_TRIAGE[triage],
                "allowed_medication_categories": allowed,
                "forbidden_medication_categories": forbidden,
                "medication_advice_eligible": medication_eligible,
                "required_medication_safety_slots": list(version["required_medication_safety_slots"]),
                "required_return_precautions": list(version["required_return_precautions"]),
                "required_risk_notice": AI_RISK_NOTICE,
            },
            "decision": {
                "table": table_payload,
                "observed_facts": {
                    fact["fact_id"]: {
                        "slot": fact["slot"],
                        "value": canonical_by_key[fact["rule_fact_key"]],
                    }
                    for fact in facts_out
                    if fact["slot"] != "chief_complaint" and fact.get("rule_fact_key") in canonical_by_key
                },
            },
            "strata": {
                "topic": version["strata"]["topic"],
                "capability_tags": list(version["strata"]["capability_tags"]),
                "train_calibration": False,
                "generated": True,
                "generation_template": blueprint["template_id"],
            },
            "review": {
                "status": REVIEW_STATUS,
                "reviewer_roles": [],
                "notes": "由许可开放数据主题派生的全合成银标病例，尚待临床审核。",
            },
        }
        if not set(allowed) <= set(MEDICATION_CATEGORIES) or set(allowed) & set(forbidden):
            raise GenerationValidationError("invalid_medication_boundary", "rule emitted an invalid medication boundary")
        if set(allowed) | set(forbidden) != set(MEDICATION_CATEGORIES):
            raise GenerationValidationError("incomplete_medication_boundary", "allowed/forbidden medication boundary must cover the controlled vocabulary")
        assert_valid_scenario(scenario)
        rendered.append(scenario)

    delta = _counterfactual_delta(rendered[0], rendered[1])
    for scenario in rendered:
        scenario["counterfactual_delta"] = delta
    _validate_family_pair(rendered)
    return rendered


def split_for_family(family_id: str) -> str:
    bucket = int(stable_hash(family_id)[:8], 16) % 100
    return "train" if bucket < 70 else "dev" if bucket < 85 else "test"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = normalize_manifest(_read_manifest_payload(path))
    required = ("dataset_name", "dataset_version", "license")
    if any(not manifest.get(key) for key in required):
        raise ValueError("source manifest requires dataset_name, dataset_version and license")
    if manifest.get("derived_use_confirmed") is not True:
        raise ValueError("source manifest must set derived_use_confirmed=true")
    return manifest


def _read_manifest_payload(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError:  # pragma: no cover
            payload = _simple_yaml_load(text)
        else:
            payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("source manifest must be an object")
    return payload


def _simple_yaml_load(text: str) -> dict[str, Any]:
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
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not raw_value.strip():
            child: dict[str, Any] = {}
            parent[key.strip()] = child
            stack.append((indent, child))
        else:
            parent[key.strip()] = _parse_yaml_scalar(raw_value.strip())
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
    if {"dataset_name", "dataset_version", "license"} <= set(manifest):
        return dict(manifest)
    dataset = manifest.get("dataset") if isinstance(manifest.get("dataset"), dict) else {}
    source = manifest.get("source") if isinstance(manifest.get("source"), dict) else {}
    license_info = manifest.get("license") if isinstance(manifest.get("license"), dict) else {}
    return {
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


def _persist_run(
    output_dir: Path,
    rows: dict[str, list[dict[str, Any]]],
    quarantine: list[dict[str, Any]],
    cards: list[dict[str, Any]],
    done: set[str],
    failed_attempts: Counter[str],
    save_cards: bool,
) -> None:
    for split, values in rows.items():
        write_jsonl(output_dir / f"{split}.jsonl", values)
    # Formal test data is populated only by promote_reviewed_test.py.
    if not (output_dir / "test.jsonl").exists():
        write_jsonl(output_dir / "test.jsonl", [])
    write_jsonl(output_dir / "quarantine.jsonl", quarantine)
    if save_cards:
        write_jsonl(output_dir / "seed_cards.jsonl", cards)
    progress = {
        "completed_hashes": sorted(done),
        "failed_attempts": dict(sorted(failed_attempts.items())),
        "ruleset_version": RULESET_VERSION,
        "prompt_version": PROMPT_VERSION,
    }
    (output_dir / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(args: argparse.Namespace, client_factory: Callable[..., DeepSeekClient] = DeepSeekClient) -> int:
    numeric_contract = (
        (args.timeout > 0, "--timeout must be positive"),
        (args.max_retries >= 0, "--max-retries cannot be negative"),
        (args.retry_base_seconds >= 0, "--retry-base-seconds cannot be negative"),
        (args.retry_max_seconds >= args.retry_base_seconds, "--retry-max-seconds must be >= --retry-base-seconds"),
        (args.request_interval >= 0, "--request-interval cannot be negative"),
        (0 <= args.temperature <= 2, "--temperature must be between 0 and 2"),
        (256 <= args.max_tokens <= 8192, "--max-tokens must be between 256 and 8192"),
        (args.max_source_attempts >= 1, "--max-source-attempts must be positive"),
        (args.max_consecutive_failures >= 1, "--max-consecutive-failures must be positive"),
        (args.checkpoint_interval >= 1, "--checkpoint-interval must be positive"),
        (args.max_families is None or args.max_families >= 1, "--max-families must be positive"),
    )
    for valid, message in numeric_contract:
        if not valid:
            raise ValueError(message)
    manifest = load_manifest(args.source_manifest)
    records = read_seed_records(args.seed_input)
    random.Random(args.seed).shuffle(records)
    if args.max_families is not None:
        records = records[: args.max_families]

    planning_counts: Counter[str] = Counter()
    unsupported = 0
    for record in records:
        text = source_text(record, args.question_field, args.answer_field)
        sid = source_hash(record, text, args.record_id_field)
        rule = select_family_rule(candidate_diagnosis_ids(record), sid)
        if rule:
            planning_counts[rule.template_id] += 1
        else:
            unsupported += 1
    if args.dry_run:
        print(
            json.dumps(
                {
                    "records": len(records),
                    "dataset": manifest["dataset_name"],
                    "model": args.model,
                    "architecture": "deepseek_lexicalization_plus_deterministic_rules",
                    "ruleset_version": RULESET_VERSION,
                    "planned_templates": dict(planning_counts),
                    "unsupported_records": unsupported,
                },
                ensure_ascii=False,
            )
        )
        return 0
    if not args.api_key:
        raise ValueError("DEEPSEEK_API_KEY is required unless --dry-run is used")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_artifacts = [
        output_dir / name
        for name in (
            "train.jsonl", "dev.jsonl", "test_candidates.jsonl", "test.jsonl",
            "progress.json", "run_manifest.json",
        )
        if (output_dir / name).exists()
    ]
    if existing_artifacts and not args.resume and not getattr(args, "overwrite", False):
        raise ValueError("output directory already contains a generation run; use --resume or --overwrite")
    if getattr(args, "overwrite", False) and not args.resume:
        write_jsonl(output_dir / "test.jsonl", [])
    progress_path = output_dir / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if args.resume and progress_path.exists() else {}
    if args.resume and progress and progress.get("ruleset_version") not in {None, RULESET_VERSION}:
        raise ValueError("cannot resume an output directory created with a different ruleset version")
    if args.resume and progress and progress.get("prompt_version") not in {None, PROMPT_VERSION}:
        raise ValueError("cannot resume an output directory created with a different prompt version")
    done = set(progress.get("completed_hashes", []))
    failed_attempts: Counter[str] = Counter(progress.get("failed_attempts", {}))
    rows = {
        split: read_jsonl(output_dir / f"{split}.jsonl") if args.resume else []
        for split in ("train", "dev", "test_candidates")
    }
    quarantine = read_jsonl(output_dir / "quarantine.jsonl") if args.resume else []
    cards = read_jsonl(output_dir / "seed_cards.jsonl") if args.resume and args.save_seed_cards else []
    client = client_factory(
        args.api_key,
        args.model,
        args.base_url,
        args.timeout,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        retry_base_seconds=args.retry_base_seconds,
        retry_max_seconds=args.retry_max_seconds,
    )

    consecutive_failures = 0
    processed_since_checkpoint = 0
    stop_reason: str | None = None
    for index, record in enumerate(records):
        raw_text = source_text(record, args.question_field, args.answer_field)
        sid = source_hash(record, raw_text, args.record_id_field)
        if sid in done or failed_attempts[sid] >= args.max_source_attempts:
            continue
        stage = "local_seed_gate"
        try:
            if not raw_text:
                raise GenerationValidationError("empty_source", "source question/answer is empty")
            if contains_pii(raw_text):
                raise GenerationValidationError("source_pii", "source contains likely PII")
            candidates = candidate_diagnosis_ids(record)
            rule = select_family_rule(candidates, sid)
            if rule is None:
                raise GenerationValidationError("unsupported_candidate", "seed has no compatible deterministic rule")

            stage = "deepseek_lexicalization"
            payload = client.generate_expressions(expression_contract(rule), retries=args.max_retries)
            stage = "expression_validation"
            blueprint = blueprint_from_rule(rule, payload)
            family_key = sid[:16]
            family_id = f"generated_family_{family_key}"
            split = split_for_family(family_id)
            stage = "schema_and_family_validation"
            scenarios = render_family(blueprint, family_key, split, sid, manifest)
            output_split = "test_candidates" if split == "test" else split
            rows[output_split].extend(scenarios)
            if args.save_seed_cards:
                cards.append(
                    {
                        "source_hash": sid,
                        "family_id": family_id,
                        "template_id": rule.template_id,
                        "candidate_diagnosis_ids": candidates,
                        "rule_diagnosis_ids": [variant.diagnosis_id for variant in rule.variants],
                        "split": split,
                    }
                )
            done.add(sid)
            consecutive_failures = 0
        except Exception as exc:
            failed_attempts[sid] += 1
            consecutive_failures += 1
            code = exc.code if isinstance(exc, GenerationValidationError) else type(exc).__name__
            quarantine.append(
                {
                    "source_hash": sid,
                    "input_index": index,
                    "attempt": failed_attempts[sid],
                    "stage": stage,
                    "reason": code,
                    "detail": str(exc)[:240],
                }
            )
        processed_since_checkpoint += 1
        if processed_since_checkpoint >= args.checkpoint_interval:
            _persist_run(output_dir, rows, quarantine, cards, done, failed_attempts, args.save_seed_cards)
            processed_since_checkpoint = 0
        if args.request_interval > 0:
            time.sleep(args.request_interval)
        if consecutive_failures >= args.max_consecutive_failures:
            stop_reason = f"stopped_after_{consecutive_failures}_consecutive_failures"
            break

    _persist_run(output_dir, rows, quarantine, cards, done, failed_attempts, args.save_seed_cards)
    run_manifest = {
        "prompt_version": PROMPT_VERSION,
        "ruleset_version": RULESET_VERSION,
        "architecture": "deepseek_lexicalization_plus_deterministic_rules",
        "schema_version": DECISION_SCHEMA_VERSION,
        "diagnosis_taxonomy_version": DIAGNOSIS_TAXONOMY_VERSION,
        "review_status": REVIEW_STATUS,
        "dataset": manifest,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "input_records": len(records),
        "completed_families": len(done),
        "generated_scenarios": sum(map(len, rows.values())),
        "quarantine_events": len(quarantine),
        "quarantined_sources": len(failed_attempts),
        "api_requests": getattr(client, "request_count", None),
        "stop_reason": stop_reason,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "counts_by_split": {
            "train": len(rows["train"]),
            "dev": len(rows["dev"]),
            "test_candidates": len(rows["test_candidates"]),
            "test": len(read_jsonl(output_dir / "test.jsonl")),
        },
        "counts_by_template": dict(planning_counts),
        "contains_source_question_answer": False,
        "clinical_review_completed": False,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run_manifest, ensure_ascii=False))
    return 0 if stop_reason is None else 3


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--seed-input", type=Path, required=True)
    result.add_argument("--source-manifest", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, default=ROOT / "outputs/triage_agent/v3_silver")
    result.add_argument("--question-field", default="question")
    result.add_argument("--answer-field", default="answer")
    result.add_argument("--record-id-field", default="id", help="Used only to derive a hash; raw identifiers are never persisted.")
    result.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"))
    result.add_argument("--base-url", default=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    result.add_argument("--api-key", default=os.getenv("DEEPSEEK_API_KEY"))
    result.add_argument("--timeout", type=int, default=90)
    result.add_argument("--max-retries", type=int, default=4)
    result.add_argument("--retry-base-seconds", type=float, default=1.0)
    result.add_argument("--retry-max-seconds", type=float, default=20.0)
    result.add_argument("--request-interval", type=float, default=0.2)
    result.add_argument("--temperature", type=float, default=0.3)
    result.add_argument("--max-tokens", type=int, default=2048)
    result.add_argument("--max-families", type=int, help="Maximum input seeds attempted in this run.")
    result.add_argument("--max-source-attempts", type=int, default=2)
    result.add_argument("--max-consecutive-failures", type=int, default=20)
    result.add_argument("--checkpoint-interval", type=int, default=1)
    result.add_argument("--seed", type=int, default=17)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--overwrite", action="store_true", help="Replace an existing generation run in --output-dir.")
    result.add_argument("--save-seed-cards", action="store_true", help="Save hash-only generation-plan metadata; no source text is saved.")
    result.add_argument("--dry-run", action="store_true")
    return result


if __name__ == "__main__":
    cli_args = parser().parse_args()
    try:
        raise SystemExit(build(cli_args))
    except (ValueError, OSError, ValidationError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        raise SystemExit(2)
