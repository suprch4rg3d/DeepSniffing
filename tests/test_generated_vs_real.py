from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.analysis import generated_vs_real as found
from scripts.core import plots


def test_the_mask_finds_rows_with_any_requested_token():
    table = pd.DataFrame(
        {
            "odor_tokens": ["fruity;musk", "musk", "", "woody"],
        }
    )
    assert found.carried_mask(table, ("fruity",)).tolist() == [True, False, False, False]
    assert found.carried_mask(table, ("musk", "woody")).tolist() == [True, True, False, True]
    assert found.carried_mask(table, ()).tolist() == [False, False, False, False]


def test_exact_copies_count_the_strings_that_are_in_training():
    report = found.exact_copy_counts(["CCO", "CCC", "CCO"], {"CCO"})
    assert report == {"count": 2, "unique": 1, "share": 2 / 3}


def test_the_similarity_to_a_toy_reference_is_one_for_the_same_molecule():
    references = found.fingerprints(["CCO", "c1ccccc1"])
    values = found.nearest(["CCO", "C1CCCCC1"], references)
    assert values[0] == 1.0
    assert values[1] < 1.0
    assert found.nearest([], references) == []


def test_the_summary_keeps_the_mean_and_the_median():
    report = found.summary([0.2, 0.4, 0.6])
    assert report is not None
    assert report["mean"] == pytest.approx(0.4)
    assert report["median"] == pytest.approx(0.4)
    assert report["values"] == [0.2, 0.4, 0.6]
    assert found.summary([]) is None


def test_the_pca_is_fitted_on_the_readable_real_molecules():
    table = pd.DataFrame(
        {
            "smiles": ["CCO", "CCC", "c1ccccc1", "not a molecule"],
            "odor_tokens": ["", "", "", ""],
            "split": ["train", "test", "validation", "train"],
        }
    )
    readable, pca = found.pca_of_real(table)
    assert len(readable) == 3
    points = found.pca_points(pca, ["CCO", "CCC"])
    assert points.shape == (2, 2)
    assert np.isfinite(points).all()


def test_the_split_counts_keep_the_held_out_pair_together():
    table = pd.DataFrame(
        {
            "smiles": ["CCO", "CCC", "c1ccccc1", "CCN"],
            "odor_tokens": ["fruity", "", "fruity", "fruity"],
            "split": ["train", "train", "validation", "test"],
        }
    )
    counts = found.split_counts(table, ("fruity",))
    assert counts == {
        "train": 1,
        "validation": 1,
        "test": 1,
        "dream": 0,
        "held_out": 2,
    }


def test_the_summary_figure_writes_a_file(tmp_path):
    report = {
        "requests": {
            "fruity": {
                "similarity_to_held_out_odor": {"mean": 0.51},
                "random_held_out_without_odor": {"mean": 0.37},
                "empty_written_to_held_out_odor": {"mean": 0.25},
                "exact_training_copies": {"share": 0.24},
            },
            "woody": {
                "similarity_to_held_out_odor": {"mean": 0.31},
                "random_held_out_without_odor": {"mean": 0.35},
                "empty_written_to_held_out_odor": {"mean": 0.22},
                "exact_training_copies": {"share": 0.10},
            },
        }
    }
    path = tmp_path / "summary.png"
    plots.generated_vs_real_summary(report, path)
    assert path.stat().st_size > 0
