# The Harmonix Set

Beats, downbeats, and functional structural annotations for 912 Western Pop tracks, gathered by [Harmonix](https://www.harmonixmusic.com/games).

**New in v1.3:** all the tracks are now [matched to YouTube videos](#using-youtube-audio), with 99.7% of the beats within 20 ms of the original recordings.

## Using YouTube Audio

The annotated recordings were edited for a game: many have cuts, repeats, or a different speed than the released versions. For each track, an _edit map_ describes how to go from a specific YouTube video to the original recording:

```mermaid
flowchart LR
    V[YouTube video] --> M{{Edit map}}
    M --> A[Annotations moved to<br/>the timeline of the video]
    M --> R[Audio rebuilt with<br/>the original timeline]
```

```
pip install -r src/youtube/requirements.txt     # Python 3.11 or newer. ffmpeg is also needed
python src/youtube/build.py                     # add --render to also rebuild the original timeline
```

| You want to use | Annotations | Audio |
|---|---|---|
| The videos as they are | `dataset/youtube_annotations` (already included) | `dataset/youtube_audio` |
| The original timeline (`--render`) | `dataset/beats_and_downbeats` and `dataset/segments` | `dataset/youtube_rendered` |

Of the 912 tracks, 531 are the same recording (`exact`), 376 need edits (`edited`), and 5 have parts that are not on YouTube (`partial`, skipped by default). See [src/youtube](src/youtube/README.md) for the format, how to validate your own audio, and how good the matches are.

> [!IMPORTANT]
> Obtaining content from YouTube is intended for research purposes only. This repository doesn't contain any audio, nor gives you any rights over it: you should obtain a license for every song individually, and comply with the terms of YouTube and the laws that apply to you.

## Mel-spectrograms

The mel-spectrograms of the original recordings can be downloaded from Dropbox: [Harmonix_melspecs.tgz](https://www.dropbox.com/s/zxnqlx0hxz0lsyc/Harmonix_melspecs.tgz?dl=0) (~1.2GB). Their parameters are in `info.json`.

> [!IMPORTANT]
> The mel-spectrograms should be used for research purposes only. You must agree to the license included in the file before using them.

## Dataset

Everything is in the [dataset](dataset) directory. Each track is identified by its file name (e.g., `0001_12step`).

| Path | Content |
|---|---|
| [beats_and_downbeats](dataset/beats_and_downbeats) | Tab-separated: time of the beat (in seconds), position in the bar (1 is a downbeat), and number of the bar |
| [segments](dataset/segments) | Space-separated: start of the segment (in seconds), and its label |
| [jams](dataset/jams) | Beats, downbeats, segments, and metadata as [JAMS](https://github.com/marl/jams/) files |
| [metadata.csv](dataset/metadata.csv) | Title, artist, release, duration, BPM, time signature, genre, and [MusicBrainz](https://musicbrainz.org/) and [AcoustID](https://acoustid.org/) identifiers. `Ratio Bars in 4` is the percentage of bars with 4 beats |
| [youtube_urls.csv](dataset/youtube_urls.csv) | YouTube video of each track |
| [youtube_edits](dataset/youtube_edits) | Edit maps from YouTube to the original recordings |
| [youtube_annotations](dataset/youtube_annotations) | Annotations in the timeline of the YouTube videos |
| [youtube_matches.csv](dataset/youtube_matches.csv) | How well each video matches |

[youtube_alignment_scores.csv](dataset/youtube_alignment_scores.csv) is deprecated, since its scores don't tell similar audio apart from unrelated audio. See the [changelog](CHANGELOG.md) for the changes of each version.

## Results

The [results](results) of the paper [1] include beat and downbeat tracking, and segmentation using three types of beats: [annotated](results/segmentation/annot_beats.csv), [Korzeniowski](results/segmentation/korz_beats.csv) (madmom), and [librosa](results/segmentation/librosa_beats.csv). They were computed with librosa 0.6.3 (on macOS 10.13.6, with its CoreAudio MP3 decoder), madmom 0.16.1, mir\_eval 0.5, and msaf 0.1.8-dev, using their default parameters.

The scripts in [src](src) work with current versions (`pip install -r requirements.txt`). The evaluation gives the same scores as published, but estimating the beats again may give slightly different ones. For librosa, this depends on the MP3 decoder: see [estimate_beats.py](src/estimate_beats.py).

The [notebooks](notebooks) contain the [plots of the paper](notebooks/Dataset%20Analysis.ipynb), and the [creation of the JAMS files](notebooks/JAMS%20Creation.ipynb). The [DTW alignment](notebooks/Audio%20Alignment.ipynb) is superseded by [src/youtube](src/youtube/README.md).

## Cite

Please, cite the following paper if you're planning to publish results using this dataset:

[1] Nieto, O., McCallum, M., Davies., M., Robertson, A., Stark, A., Egozy, E., The Harmonix Set: Beats, Downbeats, and Functional Segment Annotations of Western Popular Music, Proc. of the 20th International Society for Music Information Retrieval Conference (ISMIR), Delft, The Netherlands, 2019 ([PDF](https://ccrma.stanford.edu/~urinieto/MARL/publications/ISMIR2019-Nieto-Harmonix.pdf)).
