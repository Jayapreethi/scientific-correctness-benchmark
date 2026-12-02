# Limitations

1. One domain, one numerical scheme, 12 injected errors. Intervals will be wide. Model comparisons are exploratory.
2. Synthetic mutations measure detection of planted errors, not the rate of errors models make unaided.
3. Held-out thresholds are calibrated to the reference scheme and can flag valid but coarser solvers.
4. The three near miss variants were intended to sit below tolerance. In validation all three exceeded at least one
   strict held-out threshold (nm_node_count_spacing and nm_tiny_coefficient on the exact heat mode, nm_cfl_near_bound
   on the noise probe). They are therefore reported as marginal items outside the primary metrics.
5. Three of the twelve injected errors pass the whole feedback set in the stored variant validation. The feedback
   checks do not flag these errors, although a model may still benefit from other information in condition D.
6. Verifier independence is partial: both sets were written by the same author and share the problem definition.
7. Held-out checks are public in this repository, so later models may have seen them in training data.
8. Passing a finite set of checks does not establish scientific correctness.
9. Results describe specific model versions on specific dates.
10. Candidate code runs in a subprocess with a memory limit. Run untrusted model code in a container.
11. The research novelty has not been assessed. No literature review has been done.
12. The orchestrator's localization flag is a keyword substring heuristic, not a validated localization measure.
   It can match generic words and treats controls as correctly localized; do not report it as a headline metric.
