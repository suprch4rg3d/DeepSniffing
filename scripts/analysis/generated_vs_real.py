"""What the generator writes for an odor beside the molecules that carry it.

For each request, the molecules the model writes and the molecules a source actually named with the token,
compared by weight and by Morgan similarity. The held-out molecules that carry the token are the main real set;
the training molecules that carry it are marked apart, and a random held-out set without the token and the
molecules written for an empty request are the two baselines.

    python -m scripts.analysis.generated_vs_real [--samples 40] [--all-requests --figures]

Writes ``output/analysis/generated_vs_real.json`` by default. The L4 run writes its own file with ``--output``
and the per-request PCA figures with ``--figures`` under ``output/odor/report/``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.DataStructs import BulkTanimotoSimilarity
from sklearn.decomposition import PCA

from scripts.core import evaluate, plots
from scripts.core.training import OUTPUT_DIR, load_model, seed_everything
from scripts.core.vocabulary import Vocabulary
from scripts.preprocessing.odor_tables import DATASET_PATH

RDLogger.DisableLog("rdApp.*")

REQUESTS = (  # five single tokens, and nothing asked for as the control
    ("fruity",),
    ("woody",),
    ("musk",),
    ("sulfurous",),
    ("minty",),
    (),
)
DEFAULT_REQUESTS = (("fruity",), ("musk",))
HELD_OUT = ("validation", "test")
GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def request_label(request: tuple[str, ...]) -> str:
    return " + ".join(request) or "(nothing asked for)"


def figure_name(request: tuple[str, ...]) -> str:
    return "generated_vs_real_" + ("_".join(request) or "empty") + ".png"


def carried_mask(table: pd.DataFrame, request: tuple[str, ...]) -> np.ndarray:
    """Which rows carry at least one of the requested tokens."""
    wanted = set(request)
    if not wanted:
        return np.zeros(len(table), dtype=bool)
    return np.array([bool(wanted & set(str(text).split(";"))) for text in table["odor_tokens"]])


def exact_copy_counts(written: list[str], training: set[str]) -> dict:
    """How many written molecules are an exact string in the fine-tuning training set."""
    copies = [smiles for smiles in written if smiles in training]
    return {
        "count": len(copies),
        "unique": len(set(copies)),
        "share": len(copies) / max(len(written), 1),
    }


def summary(values: list[float]) -> dict | None:
    if not values:
        return None
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "values": [round(float(value), 4) for value in values],
    }


def fingerprints(smiles: list[str]) -> list:
    prints = []
    for text in smiles:
        molecule = Chem.MolFromSmiles(text)
        if molecule is not None:
            prints.append(GENERATOR.GetFingerprint(molecule))
    return prints


def nearest(smiles: list[str], references: list) -> list[float]:
    """The highest Tanimoto of each molecule to the references; empty where there is no reference."""
    if not references:
        return []
    values = []
    for text in smiles:
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            continue
        values.append(
            float(max(BulkTanimotoSimilarity(GENERATOR.GetFingerprint(molecule), references)))
        )
    return values


def pca_of_real(table: pd.DataFrame) -> tuple[pd.DataFrame, PCA]:
    """The PCA fitted on every real molecule that RDKit can read, and the readable rows in order."""
    readable = []
    prints = []
    for index, text in enumerate(table["smiles"]):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            continue
        readable.append(index)
        prints.append(GENERATOR.GetFingerprint(molecule))
    coordinates = np.array([list(fingerprint) for fingerprint in prints], dtype=np.uint8)
    pca = PCA(n_components=2, random_state=0)
    pca.fit(coordinates)
    return table.iloc[readable].reset_index(drop=True), pca


def pca_points(pca: PCA, smiles: list[str]) -> np.ndarray:
    coordinates = np.array(
        [list(fingerprint) for fingerprint in fingerprints(smiles)], dtype=np.uint8
    )
    if not len(coordinates):
        return np.empty((0, 2))
    return pca.transform(coordinates)


def split_counts(table: pd.DataFrame, request: tuple[str, ...]) -> dict[str, int]:
    carried = carried_mask(table, request)
    counts = {
        split: int(((table["split"] == split) & carried).sum())
        for split in ("train", "validation", "test", "dream")
    }
    counts["held_out"] = counts["validation"] + counts["test"]
    return counts


def generated(  # noqa: PLR0913 - the model and the request are the two things that decide the sample
    model,
    vocabulary: Vocabulary,
    request: tuple[str, ...],
    samples: int,
) -> list[str]:
    """The valid molecules for one request, written in groups by ``evaluate``."""
    return [
        smiles
        for smiles in evaluate.write_molecules(model, vocabulary, request, samples)
        if smiles is not None
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generated against real molecules for an odor.")
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument(
        "--all-requests",
        action="store_true",
        help="the five single-token requests and the empty request, instead of fruity and musk",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="write one PCA figure per request under output/odor/report",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR.parent / "analysis" / "generated_vs_real.json",
        help="where the JSON goes",
    )
    arguments = parser.parse_args(argv)

    seed_everything()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocabulary = Vocabulary.load()
    model = load_model(vocabulary, OUTPUT_DIR / "stage2/best.pt")
    model.to(device)
    table = pd.read_csv(DATASET_PATH).fillna("")
    training = set(table.loc[table["split"] == "train", "smiles"])
    all_training = sorted(training)
    all_training_prints = fingerprints(all_training)

    requests = REQUESTS if arguments.all_requests else DEFAULT_REQUESTS
    written_by_request = {
        request: generated(model, vocabulary, request, arguments.samples) for request in requests
    }
    empty_written = written_by_request.get((), [])
    if (() in requests) and not empty_written:
        raise RuntimeError("the empty request wrote no valid molecule")

    real_table, pca = pca_of_real(table) if arguments.figures else (None, None)
    real_points = None
    if real_table is not None and pca is not None:
        real_points = pca.transform(
            np.array(
                [list(fingerprint) for fingerprint in fingerprints(real_table["smiles"])],
                dtype=np.uint8,
            )
        )
    report: dict = {
        "samples_per_request": arguments.samples,
        "device": device,
        "held_out": list(HELD_OUT),
        "requests": {},
    }

    for request in requests:
        label = request_label(request)
        written = written_by_request[request]
        unique = sorted(set(written))
        carried = carried_mask(table, request)
        train_carried = sorted(table.loc[(table["split"] == "train") & carried, "smiles"])
        held_carried = sorted(table.loc[table["split"].isin(HELD_OUT) & carried, "smiles"])
        held_without = sorted(table.loc[table["split"].isin(HELD_OUT) & ~carried, "smiles"])
        held_prints = fingerprints(held_carried)
        weights_real = [Descriptors.MolWt(Chem.MolFromSmiles(smiles)) for smiles in train_carried]
        weights_written = [Descriptors.MolWt(Chem.MolFromSmiles(smiles)) for smiles in unique]
        nearest_train = nearest(unique, fingerprints(train_carried))
        nearest_any = nearest(unique, all_training_prints)
        nearest_held = nearest(written, held_prints)
        random_without = random.Random(0).sample(held_without, min(len(written), len(held_without)))
        nearest_random = nearest(random_without, held_prints)
        nearest_empty = nearest(empty_written, held_prints) if empty_written else []

        entry: dict = {
            "real": split_counts(table, request),
            "real_molecules": len(train_carried),
            "held_out_with_odor": len(held_carried),
            "generated": arguments.samples,
            "written": len(written),
            "valid": len(written) / arguments.samples,
            "unique": len(unique) / max(len(written), 1),
            "exact_training_copies": exact_copy_counts(written, training),
            "similarity_to_held_out_odor": summary(nearest_held),
            "random_held_out_without_odor": summary(nearest_random),
            "empty_written_to_held_out_odor": summary(nearest_empty),
            "similarity_to_real": summary(nearest_train) or {},
            "similarity_to_any_training": summary(nearest_any) or {},
            "similarity_to_real_values": [round(value, 4) for value in nearest_train],
            "similarity_to_any_values": [round(value, 4) for value in nearest_any],
            "weights_generated": [round(value, 1) for value in weights_written],
            "weights_real": [round(value, 1) for value in weights_real],
            "weight": {
                "generated_median": float(np.median(weights_written)) if weights_written else None,
                "real_median": float(np.median(weights_real)) if weights_real else None,
            },
            "examples": unique[:8],
            "real_examples": train_carried[:8],
        }

        if arguments.figures:
            assert real_table is not None and pca is not None
            real_carried = carried_mask(real_table, request)
            held = real_table["split"].isin(HELD_OUT).to_numpy()
            train = (real_table["split"] == "train").to_numpy()
            written_points = pca_points(pca, written)
            exact = np.array([smiles in training for smiles in written], dtype=bool)
            means = {
                "written": entry["similarity_to_held_out_odor"]["mean"]
                if entry["similarity_to_held_out_odor"]
                else None,
                "random": entry["random_held_out_without_odor"]["mean"]
                if entry["random_held_out_without_odor"]
                else None,
                "empty": entry["empty_written_to_held_out_odor"]["mean"]
                if entry["empty_written_to_held_out_odor"]
                else None,
            }
            path = OUTPUT_DIR / "report" / figure_name(request)
            path.parent.mkdir(parents=True, exist_ok=True)
            plots.generated_vs_real_figure(
                real_points,
                held,
                real_carried,
                train,
                written_points,
                exact,
                label,
                means if means["written"] is not None else None,
                pca.explained_variance_ratio_,
                path,
            )
            entry["figure"] = path.name

        report["requests"][label] = entry
        found = entry["similarity_to_held_out_odor"]
        shown = f"{found['mean']:.2f}" if found else "n/a"
        print(
            f"{label}: {len(train_carried)} training and {len(held_carried)} held-out real, "
            f"{len(unique)} unique written, held-out similarity {shown}"
        )

    if arguments.figures:
        summary_path = OUTPUT_DIR / "report" / "generated_vs_real_summary.png"
        plots.generated_vs_real_summary(report, summary_path)
        report["summary_figure"] = summary_path.name

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nSaved to {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
