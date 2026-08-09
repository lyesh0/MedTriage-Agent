# Hidden-slot SFT pilot

This directory is the simple SFT path built from
`data/generated/by_family_v2.jsonl`.

For every derived case:

1. The verbose source complaint is reduced to one short chief-symptom anchor.
2. Source details that map to the 15 controlled slots are removed from the
   initial message and stored as `hidden` facts.
3. The expert trajectory asks 1-3 useful hidden slots and then submits.
4. `observed` controlled slots are empty by default, so the policy cannot
   repeat information that was already disclosed.

Files:

- `units.jsonl`: auditable case, hidden facts, gold outcome, and trajectory.
- `sft.jsonl`: state-level SFT messages; weights sum to 1 per episode.
- `quarantine.jsonl`: failed historical attempts and validation reasons.
- `rejected_smoke/`: superseded pilot outputs retained for audit only.

The current `units.jsonl` is a nine-family pilot, not the final 525-case
training set. Generate additional rows with
`tools/triage_agent/generate_hidden_slot_sft.py`; accepted rows are appended
only after schema, replay, leakage, and submission validation.
