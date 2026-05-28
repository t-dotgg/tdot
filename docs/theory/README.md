# Theory Notes

The main theoretical statement is
`main_llm_selective_inference_theorem.md`. It treats an LLM-assisted workflow as a
black-box selector that observes only a randomized transcript, then proves validity for
the selected-hypothesis p-value after conditioning on the transcript-induced selection
event.

The remaining notes are supporting cases:

- `baseline_theorem.md`: holdout validity after black-box selection.
- `randomized_transcript_theorem.md`: independent Gaussian randomized transcript case.
- `repeated_randomized_transcripts_theorem.md`: repeated transcript aggregation.
- `deterministic_randomized_transcript_theorem.md`: quadrature formulation for exact
  selected-hypothesis p-values.
