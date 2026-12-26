# Ship detector

Finds ships in satellite radar images of Lake Ontario, then checks which ones were broadcasting their position over AIS, the radio signal ships use to report who and where they are. What's left over is the interesting part: objects the radar saw that no broadcast explains.

An object with no match isn't proof of anything. Many small boats don't need AIS, receivers miss signals, and the matching here is still rough.

## Results so far

These come from scenes used to tune the detector, so they aren't a final score. Seven test scenes are locked until the matcher is finished.

- **Detector:** found all 27 broadcasting ships of 50 m or longer in seven tuning scenes.
- **Ship length:** a random forest is typically off by 13 m, against 18 m for radar length minus a constant. Each ship was scored by a model that had never seen it (96 sightings of 74 ships).
- **Ship or not:** a trained model doesn't clearly beat brightness alone (average precision 0.94 against 0.93), so it isn't used.

## How it works

1. Hide land and a 1 km strip along the shore.
2. Compare each pixel with the water in a ring around it. Keep pixels more than 12 standard deviations brighter, and group touching ones into objects.
3. Pair objects with ships that were broadcasting at the time.
4. Flag what's left, and check whether it shows up at the same spot on other dates.

`lakeships/matcher.py` isn't written yet, so step 3 uses a rough stand-in, `lakeships/provisional.py`. The matcher's eight tests are skipped until then.

## Run it

Python 3.13. No accounts or keys are needed.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Run everything from this folder with `.venv/bin/python`. `scripts/get_extra.sh` is a shell script.

| Command | Does |
|---|---|
| `scripts/find_scenes.py` | List the radar scenes to download |
| `scripts/fetch_ais.py`, `scripts/fetch_mask.py`, `scripts/fetch_radar.py`, then `scripts/get_extra.sh` | Download the data (about 5.9 GB kept in `data/`) |
| `scripts/count_ships.py` | Count large broadcasting ships per scene |
| `scripts/run_detector.py 2026-07-17` | Find objects in one scene |
| `scripts/check_tuning.py` | Large ships found, plus pictures in `outputs/` |
| `scripts/train_v15.py` | Train and score the version 1.5 models |
| `scripts/prepare_labels.py` | Gather pictures and context for the labelling page. Rerun after changing the detector |
| `scripts/make_examples.py` | Draw the sheet of example objects linked from the page |
| `labeller/server.py` | Labelling page at http://localhost:8140. Saves to `data/hand_labels.csv` |
| `scripts/auto_sheets.py <key path>` | Draw the picture sheets used for automatic labelling, with 34 known objects mixed in |
| `scripts/stress_v15.py` | Compare the models with stronger simple rules and held-out dates |
| `-m pytest -q tests` | Run the tests |

`lakeships/split.py` lists the 7 tuning scenes, 7 test scenes and 15 extra training scenes.

`data/auto_labels.csv` holds Claude's guesses for 150 unexplained objects. They are judgements from pictures, not confirmed answers, and no training code reads them. Anything under 0.8 confidence is marked `unsure`.

## Data

Contains modified Copernicus Sentinel data 2026, read through Microsoft Planetary Computer. AIS from NOAA MarineCadastre. Lake outline from ESA WorldCover. Charted objects from NOAA and © OpenStreetMap contributors. Wind from Open-Meteo.
