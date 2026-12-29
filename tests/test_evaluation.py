"""The published results can still be obtained with the current versions of the libraries."""

import os
import shutil

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("agg")

import evaluate_beats
import evaluate_downbeats
from harmonix_dataset import HarmonixDataset

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results")


def test_loader():
    d = HarmonixDataset()
    assert len(d.beat_dataframe) == len(d.segment_dataframe) == 912
    beats = d.beat_time_lists["0001_12step"]
    downbeats = d.downbeat_time_lists(0)["0001_12step"]
    assert np.isin(downbeats, beats).all()
    assert list(d.segment_dataframe["0001_12step"].SegmentLabel[:3]) == [
        "intro", "verse", "chorus"]


@pytest.mark.parametrize("name, module", [("beats", evaluate_beats),
                                          ("downbeats", evaluate_downbeats)])
def test_published_results(name, module, tmp_path):
    out = tmp_path / name
    shutil.copytree(os.path.join(RESULTS, name), out,
                    ignore=shutil.ignore_patterns("*.csv", "*.pdf"))
    module.main(str(out))
    assert (out / (name + ".pdf")).exists()
    for alg in module.ALGORITHM_DIR_MAP:
        new, old = (pd.read_csv(os.path.join(d, alg + ".csv"), index_col="Track ID")
                    .drop(columns="Unnamed: 0").sort_index()
                    for d in (out, os.path.join(RESULTS, name)))
        pd.testing.assert_frame_equal(new, old)
