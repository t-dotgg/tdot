# Deterministic Randomized Transcript Selective Inference

The corrected p-value for both the one-transcript and repeated-transcript methods has the form

\[
p_j =
\frac{\int_{z_j^{obs}}^\infty \phi(t)w_j(t;z_{-j})\,dt}
{\int_{-\infty}^{\infty}\phi(t)w_j(t;z_{-j})\,dt}.
\]

Here \(w_j(t;z_{-j})\) is the probability, over transcript randomization only, that the selection rule returns coordinate \(j\) when \(Z_j=t\) and \(Z_{-j}\) is held fixed.

For a single transcript, \(w_j\) is the randomized argmax probability. For repeated transcripts, \(w_j\) is the plurality-selection probability induced by multinomial winner counts across transcript replicates.

If these integrals are computed exactly, the resulting p-value is uniform under the selected null conditional on \(Z_{-j}\) and the selected coordinate. The implementation approximates the integrals by deterministic quadrature, not Monte Carlo sampling.
