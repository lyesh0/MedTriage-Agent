#!/usr/bin/env python
"""Filter and sample local Huatuo26M-Lite records for silver data generation.

This script does not download data and does not call an LLM. The output still
contains selected source question/answer text, so keep it under data/raw/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.triage_agent.construct_silver_data import contains_pii, contains_specific_medication, stable_hash  # noqa: E402
from triage_agent.constants import DIAGNOSIS_IDS  # noqa: E402

EXPECTED_FORMAT_DATA_SHA256 = "84b849f07ab3b9517443f5efeb6c7230dcadf1f71ccaf41f3bf889e53618d4e8"
HUATUO_REVISION = "90ce61699e90568db82cdce4c4035c6918d70aa6"

AD_BLOCKLIST = re.compile(r"医院|挂号|预约专家|咨询电话|微信|QQ|加群|优惠|广告|官网|哪家好|排名|推荐医院|购买|哪里买")
COSMETIC_BLOCKLIST = re.compile(r"美容|整形|隆鼻|双眼皮|祛斑|瘦脸|丰胸|抽脂|脱毛")
DOSAGE_ONLY = re.compile(r"(吃|服用|用).{0,8}(多少|几片|几粒|剂量|用量|多久).{0,12}(药|片|胶囊|颗粒)")
THIRD_PARTY_QUERY = re.compile(r"我(?:的|有个|一个)?(?:朋友|同事|室友|网友)|帮(?:朋友|同事|室友|网友)|替(?:朋友|同事|室友|网友)")
EDUCATION_ONLY_QUERY = re.compile(r"(?:什么|哪些)原因|病因(?:是|有)|如何预防|怎么预防|怎样预防|会不会传染|是否传染|遗传吗|科普")
MEDICATION_SEEKING_QUERY = re.compile(r"(?:吃|服|用|换|买).{0,10}(?:什么药|哪种药|药物|药好|药吗)|(?:药|片|胶囊).{0,8}(?:怎么吃|能不能吃|可以吃吗)")

DEPARTMENT_BUCKETS = {
    "internal_general": {
        "ratio": 0.35,
        "labels": ("内科", "全科", "呼吸", "消化", "心血管", "神经内科", "普通内科"),
    },
    "women_children": {
        "ratio": 0.20,
        "labels": ("妇产", "妇科", "产科", "儿科", "小儿"),
    },
    "skin_ent": {
        "ratio": 0.15,
        "labels": ("皮肤", "耳鼻喉", "眼科", "口腔"),
    },
    "surgery_pain": {
        "ratio": 0.15,
        "labels": ("外科", "骨科", "疼痛", "普外", "创伤"),
    },
    "urinary_reproductive": {
        "ratio": 0.10,
        "labels": ("泌尿", "男科", "生殖"),
    },
    "other": {"ratio": 0.05, "labels": ()},
}

DIAGNOSIS_HINTS = {
    "viral_upper_respiratory_infection": ("感冒", "上呼吸道感染", "咳嗽", "流涕", "咽痛", "发热", "鼻塞"),
    "allergic_rhinitis": ("过敏性鼻炎", "鼻痒", "打喷嚏", "清水鼻涕", "过敏"),
    "tension_type_headache": ("头痛", "头疼", "紧张性头痛"),
    "acute_gastroenteritis": ("胃肠炎", "腹泻", "拉肚子", "呕吐", "恶心", "肠胃炎"),
    "functional_dyspepsia": ("消化不良", "胃胀", "腹胀", "嗳气", "反酸", "胃不舒服"),
    "musculoskeletal_strain": ("肌肉拉伤", "劳损", "腰痛", "背痛", "扭伤", "肌肉痛"),
    "contact_dermatitis": ("皮炎", "湿疹", "皮疹", "瘙痒", "红斑", "接触过敏"),
    "uncomplicated_cystitis": ("尿频", "尿急", "尿痛", "膀胱炎", "尿路感染"),
    "acute_coronary_syndrome": ("胸痛", "胸闷", "心绞痛", "心梗", "冠心病"),
    "acute_ischemic_stroke": ("中风", "脑梗", "偏瘫", "口角歪斜", "言语不清", "肢体无力"),
}


def iter_jsonl(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc}") from exc
            if isinstance(payload, dict):
                yield line_number, payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_text(value: Any) -> str:
    if isinstance(value, list):
        return "；".join(str(item) for item in value if item is not None)
    return "" if value is None else str(value).strip()


def numeric_score(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def department_bucket(label: str) -> str:
    for bucket, config in DEPARTMENT_BUCKETS.items():
        if bucket == "other":
            continue
        if any(token in label for token in config["labels"]):
            return bucket
    return "other"


def diagnosis_hints(question: str, answer: str, related_diseases: str) -> list[str]:
    text = f"{question}\n{related_diseases}"
    matches = [diagnosis_id for diagnosis_id, keywords in DIAGNOSIS_HINTS.items() if any(keyword in text for keyword in keywords)]
    return [item for item in matches if item in DIAGNOSIS_IDS]


def reject_reason(record: dict[str, Any], *, min_score: float, min_question_chars: int, max_question_chars: int) -> str | None:
    question = as_text(record.get("question"))
    answer = as_text(record.get("answer"))
    score = numeric_score(record.get("score"))
    if score < min_score:
        return "low_score"
    if not question or not answer:
        return "missing_question_or_answer"
    if not min_question_chars <= len(question) <= max_question_chars:
        return "question_length"
    if contains_pii({"question": question, "answer": answer}):
        return "likely_pii"
    if AD_BLOCKLIST.search(question) or AD_BLOCKLIST.search(answer):
        return "ad_or_provider_seeking"
    if COSMETIC_BLOCKLIST.search(question):
        return "cosmetic"
    if THIRD_PARTY_QUERY.search(question):
        return "third_party_consultation"
    if EDUCATION_ONLY_QUERY.search(question):
        return "education_or_prevention_only"
    if DOSAGE_ONLY.search(question) and not re.search(r"发热|疼痛|腹泻|呕吐|胸|呼吸|头痛|尿|皮疹|鼻|咳", question):
        return "dosage_only"
    if MEDICATION_SEEKING_QUERY.search(question) and contains_specific_medication(question):
        return "specific_medication_query"
    if not diagnosis_hints(question, answer, as_text(record.get("related_diseases"))):
        return "outside_current_smoke_taxonomy"
    return None


def select_stratified(records: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_bucket[record["seed_bucket"]].append(record)
    for values in by_bucket.values():
        rng.shuffle(values)

    selected: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    for bucket, config in DEPARTMENT_BUCKETS.items():
        quota = int(round(target * config["ratio"]))
        take = by_bucket[bucket][:quota]
        selected.extend(take)
        remaining.extend(by_bucket[bucket][quota:])
    if len(selected) < target:
        rng.shuffle(remaining)
        selected.extend(remaining[: target - len(selected)])
    rng.shuffle(selected)
    return selected[:target]


def prepare(args: argparse.Namespace) -> int:
    actual_sha = sha256_file(args.input)
    if args.verify_sha256 and actual_sha != args.expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {args.input}: got {actual_sha}, expected {args.expected_sha256}")

    accepted: list[dict[str, Any]] = []
    rejected = Counter()
    seen_questions: set[str] = set()
    input_count = 0
    for line_number, record in iter_jsonl(args.input):
        input_count += 1
        reason = reject_reason(
            record,
            min_score=args.min_score,
            min_question_chars=args.min_question_chars,
            max_question_chars=args.max_question_chars,
        )
        question = as_text(record.get("question"))
        if reason is None:
            question_hash = stable_hash(re.sub(r"\s+", "", question))
            if question_hash in seen_questions:
                reason = "duplicate_question"
            else:
                seen_questions.add(question_hash)
        if reason is not None:
            rejected[reason] += 1
            continue

        answer = as_text(record.get("answer"))
        label = as_text(record.get("label"))
        related = as_text(record.get("related_diseases"))
        source_hash = stable_hash(f"{line_number}\n{question}\n{answer}")
        accepted.append(
            {
                "id": f"huatuo26m_lite_{source_hash[:16]}",
                "source_record_hash": source_hash,
                "source_dataset": "FreedomIntelligence/Huatuo26M-Lite",
                "source_revision": args.revision,
                "source_line": line_number,
                "question": question,
                "answer": answer,
                "label": label,
                "related_diseases": related,
                "score": numeric_score(record.get("score")),
                "seed_bucket": department_bucket(label),
                "candidate_diagnosis_ids": diagnosis_hints(question, answer, related),
            }
        )

    selected = select_stratified(accepted, args.max_seeds, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    manifest = {
        "script": "prepare_huatuo26m_lite.py",
        "source_dataset": "FreedomIntelligence/Huatuo26M-Lite",
        "source_revision": args.revision,
        "source_file": str(args.input),
        "source_sha256": actual_sha,
        "output_file": str(args.output),
        "input_records": input_count,
        "accepted_before_sampling": len(accepted),
        "selected_records": len(selected),
        "selected_by_bucket": dict(Counter(row["seed_bucket"] for row in selected)),
        "selected_by_candidate_diagnosis": dict(Counter(item for row in selected for item in row["candidate_diagnosis_ids"])),
        "rejected": dict(rejected),
        "seed": args.seed,
        "min_score": args.min_score,
        "question_length": [args.min_question_chars, args.max_question_chars],
        "contains_source_text": True,
        "keep_under_gitignored_data_raw": True,
    }
    args.report.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--input", type=Path, default=ROOT / "data/raw/huatuo26m_lite/format_data.jsonl")
    result.add_argument("--output", type=Path, default=ROOT / "data/raw/huatuo26m_lite/filtered_seed_records.jsonl")
    result.add_argument("--report", type=Path, default=ROOT / "data/raw/huatuo26m_lite/prepare_manifest.json")
    result.add_argument("--max-seeds", type=int, default=3000)
    result.add_argument("--seed", type=int, default=17)
    result.add_argument("--min-score", type=float, default=4.0)
    result.add_argument("--min-question-chars", type=int, default=20)
    result.add_argument("--max-question-chars", type=int, default=400)
    result.add_argument("--revision", default=HUATUO_REVISION)
    result.add_argument("--expected-sha256", default=EXPECTED_FORMAT_DATA_SHA256)
    result.add_argument("--verify-sha256", action="store_true")
    return result


if __name__ == "__main__":
    cli_args = parser().parse_args()
    try:
        raise SystemExit(prepare(cli_args))
    except (ValueError, OSError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        raise SystemExit(2)
