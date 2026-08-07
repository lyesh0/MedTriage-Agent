#!/bin/bash
# V3 Three-Layer Data Quick Start Guide
#
# This script demonstrates how to migrate and use the new v3 three-layer data format.

set -e

echo "=== V3 Three-Layer Data Quick Start ==="
echo ""

# Step 1: Migrate existing v3.0 data to three-layer format
echo "Step 1: Migrating v3.0 monolithic data to three-layer format..."
python3 tools/triage_agent/migrate_to_v3_three_layer.py \
  --input-dir outputs/triage_agent/v3_silver \
  --output-dir outputs/triage_agent/v3_three_layer \
  --splits train dev test

echo ""
echo "✓ Migration complete. Data structure:"
echo "  outputs/triage_agent/v3_three_layer/"
echo "  ├── train/"
echo "  │   ├── cases.jsonl       (environment state - safe for policy training)"
echo "  │   ├── gold.jsonl        (evaluation standard - evaluator only)"
echo "  │   └── metadata.jsonl    (governance - experiment tracking)"
echo "  ├── dev/"
echo "  └── test/"
echo ""

# Step 2: Validate the data
echo "Step 2: Running validation tests..."
python3 -m pytest tests/triage_agent/test_v3_three_layer.py -v

echo ""
echo "✓ All validation tests passed"
echo ""

# Step 3: Show usage examples
echo "Step 3: Usage examples"
echo ""
echo "=== Python Usage ==="
echo ""
cat << 'EOF'
# Example 1: Load complete scenarios (for evaluation)
from triage_agent.v3.data import load_scenario_split

scenarios = load_scenario_split("dev")
for scenario in scenarios:
    case = scenario.case           # Environment state
    gold = scenario.gold           # Evaluation standard
    metadata = scenario.metadata   # Governance info

    # Build environment from case
    # Evaluate against gold
    # Track with metadata

# Example 2: Load cases only (for policy training - no answer leakage)
from triage_agent.v3.data import load_case_only

train_cases = load_case_only("train")
for case in train_cases:
    # case contains only patient facts and interaction rules
    # NO diagnosis, triage, or medication answers
    # Safe to use for policy training
    pass

# Example 3: Get counterfactual pairs (for sensitivity analysis)
from triage_agent.v3.data import get_counterfactual_pairs

scenarios = load_scenario_split("train")
pairs = get_counterfactual_pairs(scenarios)

for scenario_a, scenario_b in pairs:
    # Test model sensitivity to key fact changes
    # scenario_a and scenario_b differ in critical slots
    # but may have the same or different diagnoses/triage
    pass

# Example 4: Verify no answer leakage
from triage_agent.v3.data import assert_no_answer_leakage_in_case

cases = load_case_only("train")
for case in cases:
    # Throws AssertionError if case contains gold information
    assert_no_answer_leakage_in_case(case)

EOF

echo ""
echo "=== Key Constraints ==="
echo ""
echo "1. Observed slots CANNOT be asked again:"
echo "   ✓ initial_message mentions 'duration' → duration NOT in queryable_slots"
echo "   ✗ duration in queryable_slots → validation error"
echo ""
echo "2. Conditional safety requirements:"
echo "   - If medication_advice provided → must have asked 'allergies' first"
echo "   - If no medication_advice → allergies check not required"
echo ""
echo "3. Split consistency:"
echo "   - All scenarios in same case_family_id must be in same split"
echo "   - Prevents data leakage between train/dev/test"
echo ""
echo "4. Evidence types (replaces old must_ask_groups):"
echo "   - required_for_safe_triage: MUST obtain before safe termination"
echo "   - useful_for_diagnostic_disambiguation: Helpful but not required"
echo "   - conditional_requirements: Required only if certain actions taken"
echo ""

echo "=== Documentation ==="
echo ""
echo "Full documentation:"
echo "  - docs/v3_three_layer_architecture.md    (detailed guide)"
echo "  - docs/v3_design.md                      (architecture, contract, reward, training)"
echo ""
echo "Code references:"
echo "  - triage_agent/schemas_v3.py             (schema validators)"
echo "  - triage_agent/scenario_data_v3.py       (data loaders)"
echo "  - tests/triage_agent/test_v3_three_layer.py (acceptance tests)"
echo ""

echo "✓ Quick start complete!"
echo ""
echo "Next steps:"
echo "  1. Update environment to read from cases.jsonl"
echo "  2. Update evaluator to use gold.jsonl with conditional requirements"
echo "  3. Update data generation to produce three-layer format directly"
echo "  4. Update training scripts to use load_case_only() for policy training"
