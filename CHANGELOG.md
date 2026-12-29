Harmonix Set CHANGELOG
======================

Unreleased
==========

- The scripts and the notebook with the analysis work with current versions of Python and
  of the libraries. The evaluation gives the same scores as published.
- `estimator_utils.py` ends the last line of its files, which was ignored when evaluating
  new estimations. The published ones were right.
- Added tests of the evaluation, and run all the tests on GitHub.
- Removed `get_youtube_urls.py` and `download_youtube_mp3s.py`, superseded by the scripts
  in `src/youtube`.
- `build.py` edits the audio by default, without `--render`. `dataset/youtube_annotations`
  is not included anymore, as it only had copies of the annotations with their times moved to
  the videos: `build.py --annotations` creates it.
- Added a comparison of music segmentation with the original recordings and with the ones
  rebuilt from YouTube, in `src/youtube/README.md`.
- Shorter README. The details about YouTube are now in `src/youtube/README.md`.

v1.3
====

- Added edit maps (`dataset/youtube_edits`): how to obtain each original recording from a
  YouTube one, with its cuts and changes of speed. Available for all the tracks.
- Added the annotations of these tracks in the timeline of YouTube
  (`dataset/youtube_annotations`).
- Added loudness curves of the original recordings to validate alignments without
  having the audio, as a separate download in the release.
- Added `src/youtube`, with scripts to align, to move the annotations to the timeline of
  YouTube, to rebuild audio with the original timeline, and to validate the result.
- Added the timing of all the tracks rebuilt from YouTube (`results/youtube/timing.csv`):
  99.7% of the beats are within 20 ms of the original recordings.
- `youtube_urls.csv`: comments about the speed are now in new columns (`speed_pct` and
  `notes`), so that URLs are always valid (see #3). Links that
  were not available, or had a worse match, were replaced.
- Fixed the metadata (and YouTube URL) of these files, which belonged to another song,
  artist, or release. All of them were confirmed by aligning the original audio with the
  right song. Their AcoustID was removed, since it was either missing or wrong:
    - `0028_blackmagic`
    - `0032_boomboompow`
    - `0042_callme`
    - `0078_donttouchme`
    - `0090_fearofthedarklive`
    - `0120_hallowedbethyname`
    - `0195_nookie`
    - `0204_onlyamemory`
    - `0269_sweettalk`
    - `0277_thashiznit`
    - `0281_theedgeofglory`
    - `0315_whygo`
    - `0318_windup`
    - `0323_yeah`
    - `0504_suspiciousminds`
    - `0755_intothenight`
    - `0858_peoplearepeople`
    - `0877_releasemenow`
    - `0930_takeyourtime`
- Fixed the title of `0919_stereolove`, which is the Molella remix.
- Deprecated `youtube_alignment_scores.csv`: unrelated songs get similar scores.
- Added `src/validate_dataset.py` and tests.
- `download_youtube_mp3s.py` now uses `yt-dlp`.


v1.2
====

- Fixed label typos for the following files:
    - `0113_giveituptome`
    - `0156_lastnight`
    - `0348_blackout`
    - `0528_werunthenight`
    - `0780_letmebereal`
    - `0846_onelove`
    - `0857_paralyzer`
    - `0918_starstrukk`
    - `0956_tonightimgettingoveryou`
    - `0981_whenyouregone`


v1.1
====

- Updated onsets with librosa 0.7.0
- Added youtube URLs
- Fixing some metadata associated with JAMS files.
- Added correct metadata to:
    - `0012_aroundtheworld`
    - `0011_areyouexperienced`
    - `0015_babygotback`
    - `0028_blackmagic`
    - `0078_donttouchme`
    - `0079_dontyouwantme`
    - `0161_limelight`
    - `0194_nomoretears`
    - `0218_policyoftruth`
    - `0277_thashiznit`
    - `0322_wordup`
    - `0326_yougotittherightstuff`
    - `0470_ours`
    - `0562_alreadygone`
    - `0653_dynamite`
    - `0681_flashinglights`
    - `0725_hotncold`
    - `0843_omgalmighty`
    - `0998_youregonnamissthis`
- Added a requirements file.
- Added notebook to align YouTube audio to original one.

v1.0
====

- First release of the dataset.
