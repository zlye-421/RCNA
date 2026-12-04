# Training input formats

These synthetic CSVs illustrate the presentation and TCR training interfaces.
The same four example rows appear in the train and validation templates only
to show their column formats. Replace them with separate training and
validation datasets before performing your own training.

## Presentation training

- `pMHC/ba/ba_train_data.csv` and `ba_val_data.csv`: `Peptide`, `MHC`,
  `HLA_sequence`, `BA`. BA is normalized binding affinity, not IC50 in nM.
- `pMHC/el/el_train_data.csv` and `el_val_data.csv`: `Peptide`, `MHC`,
  `HLA_sequence`, `Label` (0 or 1).

## TCR training

`pTCR/unimix/train_data.csv` and `val_data.csv`: `Peptide`, `MHC`,
`HLA_sequence`, `CDR3b`, `Label` (0 or 1).

Peptides have 8–11 residues, HLA pseudosequences have 34 residues and CDR3β
sequences have at most 25 residues. `MHC` contains an HLA allele label.
Use standard amino acid letters. Classification datasets must contain both
positive and negative examples for the reported metrics.

See the root README for training command formats and default-use commands.
