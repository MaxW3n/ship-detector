# Ship detector

Finds ships in satellite radar images, then checks which ones were broadcasting their position over AIS, the radio signal ships use to report who and where they are. What's left over is the interesting part: objects the radar saw that no broadcast explains.

An object with no match isn't proof of anything. Many small boats don't need AIS, receivers miss signals, and the matching here is still rough.

There are two parts:

- **Lake Ontario** (`lakeships/`, `scripts/`): the pilot, where the detector was built and tuned on 2026 data.
- **Baltic Watch** (`baltic/`): a live map of the northern Baltic Sea and Gulf of Finland.

## Baltic Watch

Ships move live from Finland's public AIS feed. Each time a Sentinel-1 radar pass is published, the detector runs on it and compares what it finds with the ships recorded at that moment. Objects that no broadcast explains appear in orange with a radar picture, an estimated length and their last known position.

Radar isn't live. A detailed pass covers any one spot about every two days, and images appear an hour or more after the pass.

Wrongly listing a ship that was broadcasting is the worst mistake this can make, so an object is listed only if no ship fits it or could have been there, it isn't at that spot on other dates, at least two other passes looked there, several ships were being heard nearby, and it looks at least 40 m long. Even then it's unidentified: it could be a missed signal, a jammed GPS, an exempt vessel or a detector mistake.

**Status, December 26, 2026:** the live map works. In the first real pass, 65 of 68 broadcasting ships of 50 m or longer were matched to a radar object. Recording started 13 minutes after that pass, so nothing was listed from it, and the listing rules still need a fully recorded pass.

Setup needs the Lake Ontario data and `scripts/train_v15.py` first, because the length model learns from those ships. Then:

```bash
.venv/bin/python -m baltic.mask
.venv/bin/python -m baltic.length
.venv/bin/python -m baltic.radar 14
.venv/bin/python -m baltic.run
```

These build the land mask, train the length model, process the last 14 days of radar so fixed objects can be recognised, and start the recorder and the page at http://localhost:8150. Passes can only be checked while the recorder is running.

### Moskva replay

`http://localhost:8150/moskva.html` replays what the detector finds in free radar images from April 2022, around the loss of the Russian cruiser Moskva. Press Play, or H to hide the controls for recording. On April 13, its largest contact is 6 m from the position [published by H I Sutton](https://www.navalnews.com/naval-news/2022/04/satellite-image-pinpoints-russian-cruiser-moskva-as-she-burned/). He almost certainly used the same radar pass, so this repeats his finding rather than confirming it independently. The detector can't identify ships, and the April 12 contact was picked knowing where the ship was a day later. `baltic/moskva.py` reproduces the detections.

## Lake Ontario results so far

These come from scenes used to tune the detector, so they aren't a final score. Seven test scenes are locked until the matcher is finished.

- **Detector:** found all 27 broadcasting ships of 50 m or longer in seven tuning scenes.
- **Ship length:** a random forest is typically off by 13 m, against 18 m for radar length minus a constant. Each ship was scored by a model that had never seen it (96 sightings of 74 ships).
- **Ship or not:** a trained model doesn't clearly beat brightness alone (average precision 0.94 against 0.93), so it isn't used.

## How it works

1. Hide land and a 1 km strip along the shore.
2. Compare each pixel with the water in a ring around it. Keep pixels more than 12 standard deviations brighter, and group touching ones into objects.
3. Pair objects with ships that were broadcasting at the time.
4. Flag what's left, and check whether it shows up at the same spot on other dates.

`lakeships/matcher.py` isn't written yet, so step 3 on Lake Ontario uses a rough stand-in, `lakeships/provisional.py`. The matcher's eight tests are skipped until then.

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

Contains modified Copernicus Sentinel data 2026, read through Microsoft Planetary Computer. AIS from NOAA MarineCadastre (Lake Ontario) and Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Baltic). Map by [OpenFreeMap](https://openfreemap.org) © [OpenMapTiles](https://www.openmaptiles.org/). Shorelines from ESA WorldCover. Charted objects and cables from NOAA and © OpenStreetMap contributors. Wind from Open-Meteo. `baltic/web/vendor` holds MapLibre GL JS (BSD 3-Clause) and MQTT.js (MIT).
