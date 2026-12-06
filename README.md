# RankCancerNeoAntigen (RCNA)

RCNA learns a probabilistic antigen-presentation prior from peptide–HLA binding
and eluted-ligand data, together with a ranking objective. The learned prior
guides pMHC–TCR recognition learning. This repository provides model training
and patient-matched neoantigen prioritization with pretrained checkpoints.

![RCNA architecture](RCNA.png)

## Installation

Use Python 3.9. Run all commands below from the repository root.

```bash
conda create -n rcna python=3.9 -y
conda activate rcna
python -m pip install -r requirements.txt
```

## Pretrained models

Download `RCNA-weights.zip` accompanying this code release and extract it next
to the repository:

```text
working_directory/
├── RCNA/
│   ├── code/
│   ├── config/models.json
│   └── examples/
└── model_weights/
    ├── pMHC_1.pt
    ├── TCR_1.pt
    ├── TCR_2.pt
    ├── TCR_3.pt
    ├── TCR_4.pt
    └── TCR_5.pt
```

The presentation checkpoint predicts BA and EL scores. The five TCR checkpoints
are used together for repertoire-based prioritization. File identities are
checked against `config/models.json` before screening.
Use `--weights-dir` to select another location.

## Quick prediction example

```bash
python code/screen_neoantigens.py \
  --candidates examples/neoantigen_screening/candidates.csv \
  --hla-table examples/neoantigen_screening/hla_pseudosequences.csv \
  --tcrs examples/neoantigen_screening/tcr_repertoire.csv \
  --weights-dir ../model_weights \
  --device cpu \
  --outdir screening_output
```

This synthetic example retains three of five candidate rows. Reference outputs
are in [expected_output/](examples/neoantigen_screening/expected_output/).
For GPU execution, use `--device cuda:0`. Adjust `--batch-size` for available
memory. CPU execution defaults to four threads and a batch size of 64.

## Patient-matched screening example

The supplied NSCLC case includes 2,052 candidate peptide–HLA rows, six HLA
pseudosequences and 1,574 CDR3β input rows.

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

For CPU execution, use `--device cpu --batch-size 64`. The reference run retains
73 candidate rows after presentation filtering. See the
[case README](examples/neoantigen_screening/clinical_case/README.md) for details.

### Screening inputs

Run separately for each patient with matched inputs. Use the included CSVs as templates.

| CSV | Required columns |
| --- | --- |
| Candidates | `MT Epitope Seq`: 8–11 amino acids; `HLA Allele`: allele label, such as `HLA-A*02:01`. Optional `candidate_id` identifies rows; optional `mutation_id` groups windows from the same mutation. |
| HLA references | `HLA_type`, `HLA_sequence`: one 34-residue pseudosequence per allele. Labels must match the candidate table. |
| TCR repertoire | `CDR3b`: CDR3β amino acid sequence, at most 25 residues. |

Optional columns are retained as metadata. The score counts each supplied
occurrence; select the intended clonotype rows before running.
A `read_count` column does not multiply scores.

### Screening outputs

- `presentation_scores.csv`: all candidates, BA/EL scores and filter status.
  Candidates are retained at **BA > 0.29 and EL > 0.40**.
- `ranked_candidates.csv`: retained candidates sorted by repertoire score.
  For each TCR checkpoint, binding probabilities **> 0.30** are summed across
  the supplied TCR rows, grouped by peptide and HLA pseudosequence. The final
  score is the mean of five checkpoint sums. Its scale depends on repertoire size.
- `ranked_mutations.csv`: generated when `mutation_id` is supplied.
  Each mutation receives its highest-scoring retained candidate's score.

## Train with your own data

The [training CSV templates](examples/training/) illustrate the input formats.
Replace their synthetic rows with your own separate training and validation sets.
The program reads prepared labels; it does not generate negative examples.

### Presentation model

Prepare four tables:

```text
<data_dir>/
├── ba/ba_train_data.csv
├── ba/ba_val_data.csv
├── el/el_train_data.csv
└── el/el_val_data.csv
```

BA tables contain `Peptide`, `MHC`, `HLA_sequence`, `BA`; EL tables contain
`Peptide`, `MHC`, `HLA_sequence`, `Label`. Peptides have 8–11 residues,
HLA pseudosequences have 34 residues and `MHC` is the HLA allele label.
`BA` is normalized affinity: `1 - log(IC50 in nM) / log(50000)`.
`Label` is 0 or 1. Classification training and validation sets should each
contain both classes for the reported metrics.

Command format:

```bash
python code/Bayes_pMHC_train.py --data_dir <data_dir> --output_dir <output_dir> [options]
```

Default-use command:

```bash
python code/Bayes_pMHC_train.py \
  --data_dir data/pMHC \
  --output_dir checkpoints/pMHC \
  --alpha 0.25 \
  --batch_size 1024 \
  --epochs 20 \
  --lr 0.001 \
  --device cuda:0
```

Additional labeled evaluation tables may be supplied as
`el/external_data.csv`, `el/neoantigen_data.csv` and
`el/neotransfer_data.csv`, using the EL format. Missing additional test tables
are skipped; they are not needed to train.

### TCR model

Prepare `<data_dir>/<data_name>/train_data.csv` and `val_data.csv`, with columns
`Peptide`, `MHC`, `HLA_sequence`, `CDR3b`, `Label`. Both sets should contain
positive and negative pairs. CDR3β sequences have at most 25 residues; other
sequence columns follow the BA/EL format.

Command format:

```bash
python code/Bayes_pTCR_train.py --data_dir <data_dir> --data_name <data_name> \
  --pretrained-model <presentation_checkpoint> --output_dir <output_dir> [options]
```

Default-use command:

```bash
python code/Bayes_pTCR_train.py \
  --data_dir data/pTCR \
  --data_name unimix \
  --pretrained-model ../model_weights/pMHC_1.pt \
  --output_dir checkpoints/pTCR \
  --batch_size 1024 \
  --epochs 20 \
  --lr 0.001 \
  --device cuda:0
```

The `--data_name` option selects the input subdirectory and default KL
multiplier: **0.10 for `unipMHC` and 0.15 for `unimix`**.
An explicit `--kl-multiplier` overrides it. The presentation distributions
initialize shared parameters and act as their priors during TCR training;
new Bayesian TCR layers use standard-normal priors.

Optional `neo_test_data.csv` and `independent_test_data.csv` tables in the same
subdirectory are evaluated when present. Model selection uses the validation set.

### Useful training options

| Option | Meaning | Parser default |
| --- | --- | --- |
| `--batch_size` | Training/evaluation batch size | `1024` |
| `--epochs` | Training epochs | `20` |
| `--lr` | AdamW learning rate | `0.001` |
| `--weight_decay` | AdamW weight decay | `0.01` |
| `--alpha` | Focal-loss weighting: class 0 weight is α; class 1 weight is 1−α | `0.75`; the presentation command above explicitly uses `0.25` |
| `--gamma` | Focal-loss focusing parameter | `2` |
| `--loss_alpha` | Presentation EL-task weight; BA-task weight is 1−this value | `0.5` (presentation only) |
| `--kl-multiplier` | Multiplier of the scheduled TCR KL term | Determined by `--data_name` |
| `--seed` | Random seed for new training | `0` |
| `--device` | Compute device | `cuda`, with CPU fallback if CUDA is unavailable |

The checkpoint architecture is specified in `config/models.json`.
Use that architecture when loading the supplied presentation checkpoint.
Run either training entry point with `--help` for remaining options.

### Training outputs

Presentation checkpoints are named `pMHC_1.pt`; TCR checkpoints are named
`TCR_1.pt`. Additional experiments use consecutive file numbers.
Checkpoints and prediction tables are saved under `--output_dir`.
Use a new output directory for another run; existing checkpoints are not overwritten.

## Data and citation

The repository includes synthetic format examples and one processed patient
screening example. Full research datasets and figure source data are distributed
separately with the manuscript. Code: https://github.com/zlye-421/RCNA.

## License

RCNA source code and its documentation are released under the
[MIT License](LICENSE). Licensing of pretrained model weights and research
data, including the supplied clinical example, is handled separately.
