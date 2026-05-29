# Theory Notes

The main theoretical statement is
`main_llm_selective_inference_theorem.md`. Its manuscript-facing core is exact-weight
Randomized Transcript Carving (RTC) under a rank-1 transcript protocol: the LLM is shown
a randomized transcript and must return the top-ranked feature. Under protocol
compliance, the selection weight is the randomized-transcript argmax probability, so the
selected-hypothesis p-value can be computed by deterministic quadrature.

The same note also includes a broader black-box LLM selector theorem. That theorem is
best treated as an extension or sensitivity analysis because it requires the full
prompt/model selection weight \(w_j(v;c)\) to be known or accurately represented.

The remaining notes are supporting cases:

- `baseline_theorem.md`: holdout validity after black-box selection.
- `randomized_transcript_theorem.md`: independent Gaussian randomized transcript case.
- `repeated_randomized_transcripts_theorem.md`: repeated transcript aggregation.
- `deterministic_randomized_transcript_theorem.md`: quadrature formulation for exact
  selected-hypothesis p-values under known transcript-selection weights.
