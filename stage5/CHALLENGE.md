# Exploratory challenges after E51–58

The frozen primary results stand. Two additional comparisons test explanations for favorable observations. No threshold changes.

1. Repeat E57 with identical feature elimination and a uniform prior. Compare first 90% accuracy at the same checkpoints. Separate the cost of unused source features for scratch comparisons.
2. The fitted context graphs contain repeated branches conditional on flags 4 and 5. Test all internal subprograms as transferable features on fresh affine transformations of the two conditional branches, reversed coordinates, and an unrelated conditional. This is a deliberately favorable, post-inspection transfer test. Include the full cost of original training, graph construction, candidate fits and evaluation. Compare with fresh induction at 4, 8, 16, 32, 64 and 128 examples, tolerance 1e-5. Exclude the original root. Use the same graph partitioner. An observed benefit here establishes at most domain-specific reuse.
