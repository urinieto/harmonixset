# Matching the Harmonix Set to YouTube

> [!IMPORTANT]
> Obtaining content from YouTube is intended for research purposes only. You should obtain a license for every song individually, and comply with the terms of YouTube and the laws that apply to you.

## Usage

```
pip install -r requirements.txt     # ffmpeg is also needed
python build.py                     # all the tracks, or only the given ones: build.py 0001_12step
```

[build.py](build.py) downloads the audio to `dataset/youtube_audio`, validates it, and edits it as the original recordings. The result, in `dataset/youtube_rendered`, matches the annotations in `dataset/beats_and_downbeats` and `dataset/segments`.

### Using the Videos Without Editing Them

If you prefer audio without any edits, the annotations can be moved to match each video instead:

```
python build.py --annotations
```

This writes them to `dataset/youtube_annotations`, for the audio in `dataset/youtube_audio`.

Parts of a video that were not in the original are labeled as `unannotated`. Please, ignore them when training or evaluating: `regions` has the start and end of the annotated ones.

## Edit Maps

Each file in `dataset/youtube_edits` has a list of `blocks`, whose format is described in [editmap.py](editmap.py), and a `grade`:

| Grade | Tracks | |
|---|---|---|
| `exact` | 531 | The same recording, at most with a different start or end |
| `edited` | 376 | At least 95% of the original is there, after cuts or changes of speed |
| `partial` | 5 | Some parts are not on YouTube, and are listed in `missing`. Not used by default |

## Validating an Alignment

The [loudness curves](https://github.com/urinieto/harmonixset/releases/download/v1.3/Harmonix_loudness.tgz) have the RMS level of the original recordings every 20 ms, overall and in four frequency bands, so that anybody can validate their audio. They are downloaded when needed, and described in [loudness.py](loudness.py):

```
python loudness.py check 0001_12step my_audio.wav                  # in the original timeline
python loudness.py check 0001_12step youtube.m4a --map ../../dataset/youtube_edits/0001_12step.json
```

## How Good Are the Matches?

We rebuilt the 912 tracks (56 hours) from YouTube, and compared them with the original recordings:

| Check | Data | Result |
|---|---|---|
| Timing of the rebuilt audio at each beat ([check_timing.py](check_timing.py)) | 912 tracks | 99.7% within 20 ms, 99.98% within 70 ms |
| Loudness curves, independent of the aligner ([match_dataset.py](match_dataset.py)) | 912 tracks | All of them pass |
| Known edits applied to the originals ([benchmark.py](benchmark.py)) | 70 tracks | 98.6% within 20 ms |
| Unrelated songs ([benchmark.py](benchmark.py)) | 10 pairs | All of them rejected |

The timing of each track is in [timing.csv](../../results/youtube/timing.csv). It covers the 377,917 beats that could be measured (99.7%), and uses the same measure as the aligner. 141 beats in 40 tracks are off by more than 40 ms: some are real errors in short passages, and others are quiet or repetitive sounds that can't be measured well.

| Original audio found on YouTube | Tracks |
|---|---|
| 100% | 582 |
| 99% to 100% | 172 |
| 98% to 99% | 130 |
| 95% to 98% | 23 |
| Less than 95% (`partial`) | 5 |

With respect to their videos, 243 tracks have cuts or repeats, and 105 have a different speed (by more than 0.1%, and up to 7.7%).

## Effect on Music Segmentation

We ran the algorithms of [MSAF](https://github.com/urinieto/msaf) (a development version of 1.0) on the original recordings and on the ones rebuilt from YouTube, for all the 912 tracks. These are the average scores with beat-synchronous features (barwise for `cbm`):

| Boundaries | F at 0.5 s: original | YouTube | F at 3 s: original | YouTube |
|---|---|---|---|---|
| `cnn` | 0.501 | 0.493 | 0.689 | 0.691 |
| `olda` | 0.368 | 0.359 | 0.592 | 0.587 |
| `sf` | 0.215 | 0.217 | 0.591 | 0.596 |
| `cbm` | 0.414 | 0.409 | 0.587 | 0.586 |
| `foote` | 0.206 | 0.209 | 0.541 | 0.542 |
| `cc` | 0.191 | 0.202 | 0.537 | 0.551 |
| `scluster` | 0.295 | 0.294 | 0.536 | 0.540 |
| `siplca` | 0.231 | 0.228 | 0.469 | 0.471 |
| `cnmf` | 0.175 | 0.179 | 0.456 | 0.460 |
| `vmo` | 0.156 | 0.155 | 0.419 | 0.419 |

| Labels (with annotated boundaries) | Entropy score (Sf): original | YouTube | Pairwise F: original | YouTube |
|---|---|---|---|---|
| `fmc2d` | 0.829 | 0.827 | 0.743 | 0.739 |
| `vmo` | 0.812 | 0.813 | 0.656 | 0.656 |
| `cc` | 0.786 | 0.782 | 0.704 | 0.701 |
| `siplca` | 0.742 | 0.735 | 0.662 | 0.656 |
| `cnmf` | 0.733 | 0.732 | 0.659 | 0.658 |
| `scluster` | 0.721 | 0.719 | 0.630 | 0.629 |

With two other sets of features, the averages change even less. The differences are small, but not always zero: 14 of the 86 comparisons have a 95% confidence interval that excludes it. They hold for averages, not for single tracks: depending on the algorithm, the F-measure at 3 s changes by more than 0.1 in 6% to 34% of them, in both directions.

These scores are only meant to compare both types of audio: some of the models were trained with data from the Harmonix Set.

## Other Scripts

These were used to create the edit maps, for which the original audio is needed: [find_candidates.py](find_candidates.py) (search), [align.py](align.py) (find the edits), and [match_dataset.py](match_dataset.py) (both, for the whole dataset).
