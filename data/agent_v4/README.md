# MedTriage-Agent v4 data lifecycle

V4 uses Huatuo records only as provenance-preserving seeds. DeepSeek proposes
the rewritten case, concrete decision family, contextual ASK trajectory and
gold. Deterministic code validates the proposal but never invents clinical
alternatives.

## Stages

1. Dry-run the 27-case pilot configuration:

   ```bash
   python tools/triage_agent/generate_v4_agent_data.py --mode pilot --dry-run
   ```

2. Generate and immediately audit each pilot unit:

   ```bash
   python tools/triage_agent/generate_v4_agent_data.py --mode pilot
   ```

3. After inspecting the pilot audit/quarantine, generate the 525 training units
   and the independent 350-case benchmark:

   ```bash
   python tools/triage_agent/generate_v4_agent_data.py --mode train
   python tools/triage_agent/generate_v4_agent_data.py --mode benchmark
   ```

4. Prepare full decision-family packets for medical review. A benchmark cannot
   be materialised as formal test data until every anchor and every attached
   branch is accepted:

   ```bash
   python tools/triage_agent/clinical_review_v4.py prepare
   python tools/triage_agent/clinical_review_v4.py apply
   ```

5. Materialise three-layer and SFT data, then run the complete audit:

   ```bash
   python tools/triage_agent/materialize_v4_dataset.py \
     --benchmark-units data/agent_v4/reviewed/benchmark_units.jsonl
   python tools/triage_agent/audit_v4_dataset.py --require-complete
   ```

6. Train SFT. DPO data must then be sampled from that checkpoint; it is not
   generated from templates:

   ```bash
   python tools/triage_agent/materialize_hidden_slot_sft_splits.py \
     --output-root data/agent_v4/derived/sft
   python tools/triage_agent/materialize_hidden_slot_rl.py
   accelerate launch --config_file configs/accelerate_2x4090.yaml \
     tools/triage_agent/train_sft.py --model Qwen/Qwen3-4B-Instruct-2507 \
     --train-data data/agent_v4/derived/sft/train.jsonl \
     --test-data data/agent_v4/derived/sft/dev.jsonl \
     --output-dir outputs/models/sft_4b --expected-world-size 2
   python tools/triage_agent/build_v4_dpo_from_rollouts.py \
     --checkpoint outputs/models/sft_4b
   accelerate launch --config_file configs/accelerate_2x4090.yaml \
     tools/triage_agent/train_dpo.py --model Qwen/Qwen3-4B-Instruct-2507 \
     --sft-checkpoint outputs/models/sft_4b --output-dir outputs/models/dpo_4b \
     --expected-world-size 2
   accelerate launch --config_file configs/accelerate_2x4090.yaml \
     tools/triage_agent/train_v3_grpo.py --model outputs/models/dpo_4b \
     --qlora --quantize-reference --expected-world-size 2
   ```

   The complete two-RTX-4090 command sequence is documented in
   `docs/TRAINING_4B_2X4090.md` and automated by
   `scripts/train_4b_2x4090.sh`.

## Publication boundary

Training gold remains Silver because it is automatically reviewed. The formal
`MedTriage-Silver-350` manifest requires medical review of all 350 review units,
including their evaluator-only counterfactual branches. Results support only
relative claims in this controlled synthetic environment.
