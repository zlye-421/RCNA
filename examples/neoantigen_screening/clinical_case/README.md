# Patient-matched neoantigen screening example

This case illustrates candidate prioritization for one individual with
non-small-cell lung cancer. It contains the processed inputs used by the RCNA
screening interface.

| File | Contents |
| --- | --- |
| `candidates.csv` | 2,052 candidate peptide–HLA rows, each with a case-specific identifier |
| `hla_pseudosequences.csv` | Reference pseudosequences for the six HLA alleles in the candidate list |
| `tcr_repertoire.csv` | 1,574 CDR3β input rows in their original order, including repeated input occurrences |

Download the six screening checkpoints from the repository's Release and
unzip them so that `model_weights/` is next to the cloned repository. From
the repository root, run:

```bash
python code/screen_neoantigens.py \
  --candidates examples/neoantigen_screening/clinical_case/candidates.csv \
  --hla-table examples/neoantigen_screening/clinical_case/hla_pseudosequences.csv \
  --tcrs examples/neoantigen_screening/clinical_case/tcr_repertoire.csv \
  --weights-dir ../model_weights \
  --device cuda:0 \
  --batch-size 256 \
  --outdir screening_output_clinical
```

For CPU execution, use `--device cpu --batch-size 64`.
`presentation_scores.csv` lists all candidate rows with their BA and EL scores
and gate status. `ranked_candidates.csv` contains the retained candidates
ordered by the five-checkpoint mean of the cumulative TCR scores.
