# The Harmonix Set

Beats, downbeats, and functional structural annotations for 912 Pop tracks.

## Introduction

This repository contains human annotated labels for 912 Western Pop music tracks, gathered by [Harmonix](https://www.harmonixmusic.com/games).

## Audio Data (UPDATED December 2020):

The _mel-scale spectrograms_ for the entire dataset can be downloaded from Dropbox: [Harmonix_melspecs.tgz](https://www.dropbox.com/s/zxnqlx0hxz0lsyc/Harmonix_melspecs.tgz?dl=0) (~1.2GB).

Information about the spectrograms is included in the `info.json` file within the compressed file.
Users must agree to the License included before using these data.

## Annotation Data Overview

The annotations can be found in the [dataset directory](https://github.com/urinieto/harmonixset/tree/master/dataset), which contains the following:

* [beats_and_downbeats](https://github.com/urinieto/harmonixset/tree/master/dataset/beats_and_downbeats): Directory with a tab-separated file for each track in the dataset, with the following three fields per line containing beats and downbeats: 
    - `beat_time_stamp`: The placement of the beat in seconds (and downbeat, if `beat_position_in_bar` = 1).
    - `beat_position_in_bar`: The number of beat within a bar (when 1, the beat also represents a downbeat).
    - `bar_number`: The number of the bar.
* [segments](https://github.com/urinieto/harmonixset/tree/master/dataset/segments): Directory with a tab-separated file for each track in the dataset, with the following two fields per line containing segmentation data:
    - `boundary_time_stamp`: The placement of a functional segmentation boundary in seconds.
    - `label`: The label of the segment that starts on the current boundary.
* [metadata.tsv](https://github.com/urinieto/harmonixset/blob/master/dataset/metadata.csv): Metadata of the Harmonix Set in a comma-separated file containing the following fields:
    - **File**: File name, used to identify each of the tracks in the dataset.
    - **Title**: Title of the track.
    - **Artist**: Name of the artist of the given track.
    - **Release**: Name of the release (e.g., album, compilation, EP) where the track is found.
    - **Duration**: Duration of the track in seconds.
    - **BPM**: Beats per minute.
    - **Ratio Bars in 4**: Percentage of bars that have 4 beats.
    - **Time Signature**: The time signature of the track.
    - **Genre**: The music genre of the track.
    - **MusicBrainz Id**: The [MusicBrainz](https://musicbrainz.org/) identifier of the track.
    - **Acoustid Id**: The [AcoustID](https://acoustid.org/) identifier of the current track (when available).
* [jams](https://github.com/urinieto/harmonixset/tree/master/dataset/jams): Directory containing [JAMS](https://github.com/marl/jams/) files, one per track, with beats, downbeats, segmentation, and metadata (using JAMS version 0.3.3).
* [YouTube URLs](https://github.com/urinieto/harmonixset/blob/master/dataset/youtube_urls.csv): URLs with the associated YouTube video, and by how much it had to be sped up (`speed_pct`) when known.
* [youtube_edits](https://github.com/urinieto/harmonixset/tree/master/dataset/youtube_edits): Edit maps to go from YouTube to the original audio. See [Using YouTube Audio](#using-youtube-audio).
* [Loudness curves](https://github.com/urinieto/harmonixset/releases/download/v1.3/Harmonix_loudness.tgz) (separate download): RMS level of the original audio, to validate alignments.
* [YouTube Alignment Scores](https://github.com/urinieto/harmonixset/blob/master/dataset/youtube_alignment_scores.csv): Alignment scores based on Dynamic Time Warping when aligning audio from YouTube videos to the original audio used to annotate the dataset. **Deprecated**: these scores don't tell similar audio apart from unrelated audio.

## Using YouTube Audio

The annotated recordings were edited for a game: many have cuts, repeats, or a different speed than the released versions, so the annotations don't match the audio that you may find. For each track, an _edit map_ in `dataset/youtube_edits` describes these edits with respect to a specific YouTube video. 906 of the 912 tracks have one, and all of them were validated with the loudness curves described below.

```
pip install -r src/youtube/requirements.txt     # ffmpeg is also needed
cd src/youtube
python build.py            # add --render to also rebuild the original timeline
```

This downloads the audio, validates it, and writes to `dataset/youtube_annotations` the annotations moved to the timeline of each video, whose audio stays untouched. These annotations are already included in this repository, in case you have the audio. Parts of the video that were not in the game version are labeled as `unannotated`: please ignore them when training or evaluating (`regions` has the start and end of the annotated ones). With `--render`, `dataset/youtube_rendered` gets audio with the original timeline instead, to be used with the annotations as published. Make sure that you are allowed to download the videos.

Each edit map has a `grade`:

* `exact` (475 tracks): the same recording, at most with a different start or end.
* `edited` (390 tracks): at least 95% of the original is there, after cuts or changes of speed.
* `partial` (41 tracks): some parts are not on YouTube, and are listed in `missing`. Not used by `build.py` by default.

The six tracks without a map are `0044_cameraeye`, `0123_heavyduty`, `0277_thashiznit`, `0858_peoplearepeople`, `0919_stereolove`, and `0930_takeyourtime`. A summary of all the tracks is in [youtube_matches.csv](https://github.com/urinieto/harmonixset/blob/main/dataset/youtube_matches.csv).

### Validating an Alignment

The [loudness curves](https://github.com/urinieto/harmonixset/releases/download/v1.3/Harmonix_loudness.tgz) contain the RMS level of the original recordings every 20 ms, overall and in four frequency bands, so that anybody can validate their audio. They are downloaded to `dataset/loudness` when needed:

```
python loudness.py check 0001_12step my_audio.wav                  # in the original timeline
python loudness.py check 0001_12step youtube.m4a --map ../../dataset/youtube_edits/0001_12step.json
```

The format is described in [loudness.py](https://github.com/urinieto/harmonixset/blob/master/src/youtube/loudness.py).

## Experiment Results

You may find the raw results in the [results](https://github.com/urinieto/harmonixset/tree/master/results/) folder.

### Segmentation Results

These results include song-level segmentation metrics for the entire dataset, using three different types of beat-synchronized Constant-Q Transform features:

* [annot_beats.csv](https://github.com/urinieto/harmonixset/blob/master/results/segmentation/annot_beats.csv): Annotated beats from the Harmonix set.
* [korz_beats.csv](https://github.com/urinieto/harmonixset/blob/master/results/segmentation/korz_beats.csv): Korzeniowski beats from [madmom](https://github.com/CPJKU/madmom).
* [librosa_beats.csv](https://github.com/urinieto/harmonixset/blob/master/results/segmentation/librosa_beats.csv): Beats computed using the default [librosa](https://github.com/librosa/librosa) beat tracker.

These results were computed using the following libraries with their default parameters:

* librosa 0.6.3 (on a macOS 10.13.6 with its default CoreAudio MP3 decoder)
* madmom 0.16.1
* mir\_eval 0.5
* msaf 0.1.8-dev

## Additional Content

A couple of Jupyter notebooks are also included:

* [Dataset Analysis](https://github.com/urinieto/harmonixset/blob/master/notebooks/Dataset%20Analysis.ipynb): The plots of the original publication [1] were produced using this notebook, which employs the results discussed above.
* [JAMS Creation](https://github.com/urinieto/harmonixset/blob/master/notebooks/JAMS%20Creation.ipynb): This notebook was used to generate the JAMS files of the Harmonix Set.
* [Audio Alignment](https://github.com/urinieto/harmonixset/blob/master/notebooks/Audio%20Alignment.ipynb): Notebook containing the code to align the audio from YouTube to the original audio used for annotating the dataset. It uses DTW to generate the final audio files and get an alignment score to get a sense of how close the audio from YouTube is from the original one.


## Cite

Please, cite the following paper if you're planning to publish results using this dataset:

[1] Nieto, O., McCallum, M., Davies., M., Robertson, A., Stark, A., Egozy, E., The Harmonix Set: Beats, Downbeats, and Functional Segment Annotations of Western Popular Music, Proc. of the 20th International Society for Music Information Retrieval Conference (ISMIR), Delft, The Netherlands, 2019 ([PDF](https://ccrma.stanford.edu/~urinieto/MARL/publications/ISMIR2019-Nieto-Harmonix.pdf)).
