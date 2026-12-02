# RankCancerNeoAntigen (RCNA)

RCNA learns a probabilistic antigen-presentation prior from peptide–HLA binding
affinity and eluted-ligand data, with a ranking objective. During training, the
learned distributions guide adaptation of the shared parameters for pMHC–TCR
recognition. This repository provides training entry points and the original
checkpoint-based workflow for ranking candidate cancer neoantigens.

![RCNA architecture](RCNA.png)

## Score candidate neoantigens with the existing weights

### 1. Install the dependencies

Use Python 3.9. Run the commands below from the repository root.

```bash
conda create -n rcna python=3.9 -y
conda activate rcna
python -m pip install -r requirements.txt
```

### 2. Place the six screening checkpoints next to the repository

```text
release/
├── RCNA-public/
│   ├── code/screen_neoantigens.py
│   ├── config/models.json
│   └── examples/neoantigen_screening/
└── model_weights/
    ├── pMHC_exp.pt
    └── screening/
        ├── ptcr3mask5_random_0.75_2_0.001_0.pkl
        ├── ptcr3mask5_random_0.75_2_0.001_42.pkl
        ├── ptcr3mask5_random_0.75_2_0.001_517.pkl
        ├── ptcr3mask5_random_0.75_2_0.001_31101.pkl
        └── ptcr3mask5_random_0.75_2_0.001_20011226.pkl
```

`pMHC_exp.pt` is a byte-for-byte copy of the original screening checkpoint
`relu_bayes_bd_0.25_0.001_42.pkl`. The five TCR files are the same checkpoints
used by the original screening script. The command verifies all six files
against `config/models.json` before scoring. Pass `--weights-dir` to use a different
location.

### 3. Run the example

```bash
python code/screen_neoantigens.py \
  --candidates examples/neoantigen_screening/candidates.csv \
  --hla-table examples/neoantigen_screening/hla_pseudosequences.csv \
  --tcrs examples/neoantigen_screening/tcr_repertoire.csv \
  --weights-dir ../model_weights \
  --device cpu \
  --outdir screening_output
```

The example uses synthetic candidate peptides and CDR3β sequences, and
reference pseudosequences for two HLA alleles. It ranks three of the five
candidate rows. Compare the three output files with
[`examples/neoantigen_screening/expected_output/`](examples/neoantigen_screening/expected_output/).
Small numeric differences are possible across hardware. For GPU inference use
`--device cuda:0`. Use `--batch-size` to adjust the parallel inference workload.

For a full patient-matched screening run, see the
[clinical case example](examples/neoantigen_screening/clinical_case/README.md).
It uses the same command and screening checkpoints as the synthetic example.

### 4. Prepare your inputs

Run the command separately for each patient, using a matched candidate list and
repertoire. Start from annotated mutant peptides, HLA types and processed
CDR3β calls.

| CSV | Required columns and units |
| --- | --- |
| Candidate peptides | `MT Epitope Seq` (8–11 amino acids), `HLA Allele` (for example, `HLA-A*02:01`). One row per candidate peptide–HLA pair. Optional `mutation_id` groups candidate windows by mutation. |
| HLA pseudosequences | `HLA_type` and `HLA_sequence` (34 amino acids). Supply one reference pseudosequence per allele and use labels that exactly match the candidate table. The example table covers two alleles. |
| TCR repertoire | `CDR3b` (one amino acid sequence per row, up to 25 residues). Supply the rows to be scored after applying your repertoire-selection criteria. Counts in optional columns are metadata. |

Use one row per intended peptide–HLA combination and one row per intended
clonotype. The legacy aggregation counts each input occurrence, including
repeated rows. Any counts or variant-level filters should be applied before
running this command.

### 5. Read the output

- `presentation_scores.csv` lists all candidate rows, their normalized BA
  scores, EL probabilities and presentation gate status. The original
  screening gate uses **BA > 0.29 and EL > 0.40**.
- `ranked_candidates.csv` lists the retained candidates. For each of the five
  TCR checkpoints independently, RCNA sums the binding probabilities strictly
  above **0.30** across the supplied repertoire, grouped by peptide and HLA
  pseudosequence. The ranking score is the mean of those five sums. It is a
  repertoire-dependent ranking score, so its scale depends on the input
  repertoire size.
- `ranked_mutations.csv` is written when `mutation_id` is supplied. It gives
  each mutation the score of its highest-ranking retained candidate.

## Train RCNA

### TCR fine-tuning from the supplied presentation checkpoint

Provide a pTCR data directory with a subdirectory named `unipMHC` or `unimix`.
Each strategy uses `train_data.csv`, `val_data.csv`, `neo_test_data.csv`, and
`independent_test_data.csv` with columns `Peptide`, `MHC`,
`HLA_sequence`, `CDR3b`, and binary `Label`.

```bash
python code/Bayes_pTCR_train.py --data_dir /path/to/pTCR \
  --data_name unipMHC --pretrained-model ../model_weights/pMHC_exp.pt \
  --seed 42 --device cuda:0

python code/Bayes_pTCR_train.py --data_dir /path/to/pTCR \
  --data_name unimix --pretrained-model ../model_weights/pMHC_exp.pt \
  --seed 42 --device cuda:0
```

The defaults multiply the scheduled KL term by **0.10 for UnipMHC** and
**0.15 for UniMix**. An explicit `--kl-multiplier` overrides the default.
The shared presentation layers use the transferred posterior as a frozen
prior. Newly initialized TCR layers use the standard normal prior. Checkpoints
are written to `checkpoints/pTCR/` by default. These configurations are for
training. The screening command is fixed to the original five TCR checkpoints.

### Train the presentation model

Provide BA tables at `ba/ba_train_data.csv` and `ba/ba_val_data.csv` with
`Peptide`, `HLA_sequence` and normalized `BA`. Provide EL tables under
`el/` with `Peptide`, `MHC`, `HLA_sequence` and binary `Label`:
`el_train_data.csv`, `el_val_data.csv`, `external_data.csv`,
`neoantigen_data.csv` and `neotransfer_data.csv`.

```bash
python code/Bayes_pMHC_train.py --data_dir /path/to/pMHC \
  --alpha 0.25 --seed 42 --device cuda:0
```

The training data need to be supplied separately. The included small screening
example demonstrates the input and output format.
