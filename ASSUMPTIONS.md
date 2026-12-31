# Settings the manuscript does not fix

This code was written from the manuscript and its supplement, without the original scripts. Where the text leaves a choice open, the choice made here is listed below. Compare each one with the original scripts before you describe this code as the source of the published numbers.

| No | Open point | Choice in this code | Where |
|---|---|---|---|
| A1 | NCA step size. Table S2 gives batch 10, 5 passes, regularization 1/N, unit weights and tuning on 100 observations. It does not give the decay, the tuning grid or the tuning criterion. | Step `s / sqrt(k)` at update `k`. `s` is the power of two between 2^-6 and 2^13 with the lowest objective after one pass over the 100 observations. | `nca.py` |
| A2 | Ties. The text fixes them only for channel sorting. | Prefix search: shortest prefix. Vote or mode: smallest label. Equal distances: first reference segment. Rule choice: a single outcome before a vote, a shorter vote before a longer one. | `selection.py`, `tknn.py` |
| A3 | Volunteer folds. Ten folds keep each volunteer whole, but the assignment rule is not given. | Random permutation of the 109 volunteers with the run seed. | `splits.py` |
| A4 | Inner folds when volunteers are held out. The number is ten (five for the SVM), but the text does not say whether they also keep volunteers whole. | They do. `--inner segment` gives the other reading (66.70% instead of 65.37%; the paper gives 66.32%). | `run_eyestate.py` |
| A5 | TTPat. Table S2 names two tables: consecutive ranks, and the same rank in consecutive samples. It does not say whether the first one also links the last rank of one sample to the first rank of the next. | It does, as in Eq. (9). With this link volunteer identification gives 34.4%, against 32.6% without it and 34.9% in the paper. | `transform.py` |
| A6 | Clean blocks. The paper counts 31 blocks but does not name the filename field that numbers them. | The reader uses the field with exactly 31 values and stops with an error if none or both fit. `--block-field` sets it by hand. | `data.py` |
| A7 | Adaptation (Table S20). The inner-fold place of the files added from the target ID is not given. | They form one more inner fold. At cutoff 0 the six other IDs are the folds. | `run_artifact.py` |
| A8 | Wavelet entropy and logarithm. | Shannon entropy of the normalized squared coefficients. Natural logarithms. | `wavelet.py` |
| A9 | Volunteer identification. The text gives one nearest neighbor and all features. | City-block distance. Features are standardized on the training run, and both run directions are pooled. | `run_eyestate.py` |
| A10 | p values of the symbol shuffles: one-sided or two-sided. | Two-sided, twice the smaller tail. | `symbols.py` |
| A11 | Segment-fold seed of the ID analysis. Table S2 gives seeds 0-4 only for the original analysis. | Seed 0 (`--seed`). | `run_artifact.py` |

## Parts of the paper that are not in this repository

- **OTPat, QuadTPat, MountPat, QEPP and DiffQuadPat.** The manuscript refers to other papers for their definitions.
- **Scattering, 1D-CNN and transformer baselines, random forest, wavelet + tkNN and feature fusion.**
- **The 14-group split.** It depends on a remapping of the speech files that the manuscript mentions but does not list.
- **The ablations, the perturbation tests, region masking and the label-permutation controls.** The building blocks are here, but there is no script that runs them.
- **The MATLAB single-loop run.**
- **ECG training.** The feature extractor accepts 12 leads. As in the paper, only the ECG scores can be checked, from the confusion matrix.
