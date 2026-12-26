"""Fixed before any test scene was examined. Tune on TUNE; score TEST once, at the end.
2026-06-04 is excluded: NOAA's AIS file for that day stops at 13:33 UTC, before the radar pass."""
TUNE = ["2026-06-11", "2026-06-16", "2026-06-30", "2026-07-17", "2026-07-24", "2026-08-10", "2026-08-17"]
TEST = ["2026-06-23", "2026-06-28", "2026-07-12", "2026-07-29", "2026-08-05", "2026-08-22", "2026-08-29"]

# Spring and September 2026: extra training scenes for version 1.5. Never used to score the detector.
EXTRA = ["2026-03-31", "2026-04-05", "2026-04-12", "2026-04-24", "2026-04-29", "2026-05-06", "2026-05-11", "2026-05-18", "2026-05-23", "2026-05-30", "2026-09-03", "2026-09-10", "2026-09-15", "2026-09-22", "2026-09-27"]
