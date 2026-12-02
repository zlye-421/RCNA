"""Rank candidate peptide–HLA pairs with the original RCNA screening weights."""

import argparse
from hashlib import sha256
from itertools import islice, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from Dataset.dataloader import pMHC_EL_DataSet, pTCRDataSet
from Dataset.encode import make_pMHC_EL_data, make_pTCR_data
from Model.BayesRCNA import BayespMHCModel, BayespMHCTCRModel3


ROOT = Path(__file__).resolve().parents[1]
PEPTIDE = "MT Epitope Seq"
ALLELE = "HLA Allele"
AA = r"[ACDEFGHIKLMNPQRSTVWY]"
SCORE = "immunogenic potential"
KEY = [PEPTIDE, "HLA_sequence"]


def read_table(path, required):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(required) - set(table.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
    if table.empty:
        raise ValueError(f"{path}: no data rows")
    for column in required:
        table[column] = table[column].str.strip()
        if table[column].eq("").any():
            raise ValueError(f"{path}: {column} contains an empty value")
    return table


def validate_sequences(values, pattern):
    valid = values.str.fullmatch(pattern)
    if not valid.all():
        rows = ", ".join(str(i + 2) for i in values.index[~valid][:10])
        raise ValueError(f"{values.name}: invalid sequence at CSV line(s) {rows}")


def verify_weights(weights_dir, entries):
    paths = []
    for entry in entries:
        path = weights_dir / entry["file"]
        if not path.is_file():
            raise ValueError(f"Missing checkpoint: {path}")
        digest = sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        paths.append(path)
    return paths


def presentation_scores(model, candidates, batch_size, device):
    frame = candidates.rename(columns={PEPTIDE: "Peptide"}).assign(Label=0)
    dataset = pMHC_EL_DataSet(*make_pMHC_EL_data(frame, 11, 34, encodings="bd"))
    if len(dataset) != len(frame):
        raise RuntimeError("Presentation encoder did not preserve input rows")
    ba_values, el_values = [], []
    with torch.inference_mode():
        for pep, hla, _, pep_extra, hla_extra in DataLoader(dataset, batch_size):
            inputs = [v.to(device) for v in (pep, hla, pep_extra, hla_extra)]
            ba = model.forward_ba(*inputs, return_attn=True)[0]
            el = model.forward_el(*inputs, return_attn=True)[0]
            ba_values.extend(ba.reshape(-1).cpu().numpy())
            el_values.extend(el.softmax(dim=1)[:, 1].cpu().numpy())
    if len(ba_values) != len(frame) or len(el_values) != len(frame):
        raise RuntimeError("Unexpected BA/EL output shape")
    if not np.isfinite(ba_values).all() or not np.isfinite(el_values).all():
        raise RuntimeError("Non-finite BA/EL prediction")
    return ba_values, el_values


def repertoire_scores(model, eligible, clonotypes, weights, threshold, batch_size, device):
    # Preserve the legacy grouping by peptide and HLA pseudosequence.
    keys = list(dict.fromkeys(eligible[KEY].itertuples(index=False, name=None)))
    key_index = {key: idx for idx, key in enumerate(keys)}
    candidate_rows = [
        (key_index[(peptide, hla)], peptide, hla)
        for peptide, hla in eligible[KEY].itertuples(index=False, name=None)
    ]
    total = np.zeros(len(keys), dtype=np.float64)

    with torch.inference_mode():
        for index, weight in enumerate(weights, start=1):
            print(f"TCR scoring {index}/{len(weights)}: {len(candidate_rows) * len(clonotypes):,} pairs")
            model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
            model_sums = np.zeros_like(total)
            pairs = product(candidate_rows, clonotypes)
            for chunk in iter(lambda: list(islice(pairs, batch_size)), []):
                rows = [(*pair, clone) for pair, clone in chunk]
                frame = pd.DataFrame(rows, columns=["key_index", "Peptide", "HLA_sequence", "CDR3b"])
                frame["Label"] = 1
                dataset = pTCRDataSet(*make_pTCR_data(frame, 11, 34, 25, encodings="bd"))
                if len(dataset) != len(frame):
                    raise RuntimeError("TCR encoder did not preserve input rows")
                for pep, hla, tcr, _, pep_extra, hla_extra in DataLoader(dataset, batch_size):
                    pep, hla, pep_extra, hla_extra, tcr = [
                        v.to(device) for v in (pep, hla, pep_extra, hla_extra, tcr)
                    ]
                    logits = model(pep, hla, pep_extra, hla_extra, tcr)[0]
                    values = logits.softmax(dim=1)[:, 1].cpu().numpy()
                    if values.shape != (len(frame),) or not np.isfinite(values).all():
                        raise RuntimeError("Unexpected TCR prediction shape or value")
                    masks = values > threshold
                    np.add.at(model_sums, frame["key_index"].to_numpy()[masks], values[masks])
            total += model_sums
    return pd.DataFrame(keys, columns=KEY).assign(**{SCORE: total / len(weights)})


def score(args):
    config = json.loads((ROOT / "config" / "models.json").read_text(encoding="utf-8"))
    candidates = read_table(args.candidates, [PEPTIDE, ALLELE])
    hla = read_table(args.hla_table, ["HLA_type", "HLA_sequence"])
    tcrs = read_table(args.tcrs, ["CDR3b"])
    validate_sequences(candidates[PEPTIDE], AA + "{8,11}")
    validate_sequences(hla["HLA_sequence"], AA + "{34}")
    validate_sequences(tcrs["CDR3b"], AA + "{1,25}")
    if hla["HLA_type"].duplicated().any():
        raise ValueError("HLA table contains duplicate HLA_type values")
    candidates["HLA_sequence"] = candidates[ALLELE].map(hla.set_index("HLA_type")["HLA_sequence"])
    if candidates["HLA_sequence"].isna().any():
        missing = candidates.loc[candidates["HLA_sequence"].isna(), ALLELE].unique()
        raise ValueError(f"Missing HLA pseudosequences: {', '.join(missing)}")

    screening = config["screening"]
    pmhc_path, *tcr_paths = verify_weights(args.weights_dir, [config["presentation"], *screening["tcr"]])
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    params = {**config["architecture"], "device": device}
    model = BayespMHCModel(**params).to(device).eval()
    model.load_state_dict(torch.load(pmhc_path, map_location="cpu", weights_only=True), strict=True)
    print(f"BA/EL scoring: {len(candidates):,} candidate rows")
    candidates["RCNA_ba_pred"], candidates["RCNA_el_pred"] = presentation_scores(
        model, candidates, args.batch_size, device
    )
    del model
    candidates["passes_presentation"] = (
        (candidates["RCNA_ba_pred"] > screening["ba_threshold"])
        & (candidates["RCNA_el_pred"] > screening["el_threshold"])
    )
    eligible = candidates.loc[candidates["passes_presentation"]].copy()
    if eligible.empty:
        ranks = eligible.assign(**{SCORE: pd.Series(dtype=float)})
    else:
        tcr_model = BayespMHCTCRModel3(**params, tgt_len=45, d_layers=1).to(device).eval()
        sums = repertoire_scores(tcr_model, eligible, tcrs["CDR3b"].tolist(), tcr_paths,
                                  screening["tcr_threshold"], args.batch_size, device)
        ranks = eligible.merge(sums, on=KEY, validate="many_to_one").sort_values(
            SCORE, ascending=False, kind="stable"
        )
    ranks["rank"] = np.arange(1, len(ranks) + 1)
    args.outdir.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(args.outdir / "presentation_scores.csv", index=False)
    ranks.to_csv(args.outdir / "ranked_candidates.csv", index=False)
    if "mutation_id" in ranks.columns:
        best = ranks.loc[ranks["mutation_id"].ne("")].drop_duplicates("mutation_id").copy()
        best["mutation_rank"] = np.arange(1, len(best) + 1)
        best.to_csv(args.outdir / "ranked_mutations.csv", index=False)
    print(f"Ranked {len(ranks):,}/{len(candidates):,} candidate rows in {args.outdir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--hla-table", type=Path, required=True)
    parser.add_argument("--tcrs", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, default=ROOT.parent / "model_weights")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("--batch-size and --cpu-threads must be positive")
    try:
        score(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"RCNA: {error}\n")


if __name__ == "__main__":
    main()
