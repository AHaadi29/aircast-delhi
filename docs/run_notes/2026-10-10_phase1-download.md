# Phase 1: station match, history download, coverage (2026-10-10)

## 1. Station match (approved by Abdulhaadi)
Saved to `config/stations.yaml`. All matches within 0.1 km.

| Our station | OpenAQ id | Owner (from OpenAQ name) |
|---|---|---|
| Anand Vihar | 235 | DPCC |
| ITO | 5613 | CPCB |
| Lodhi Road | 5634 | IMD |
| Punjabi Bagh | 50 | DPCC |
| R.K. Puram | 17 | DPCC |
| Dwarka Sector 8 | 6931 | DPCC |
| Rohini | 10831 | DPCC |
| Okhla Phase-2 | 8239 | DPCC |

Okhla first matched id 5765, a dead duplicate with 17 days of 2018 data. `match_station()` now
prefers a location that is still reporting, which picks 8239.

## 2. Download: PM2.5 readings saved per year
Years marked "none" had no files in the S3 archive. These are raw readings, mostly one every
15 minutes (not hourly), so a full year would be about 35,000.

| Station | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to Oct) |
|---|---|---|---|---|---|---|---|---|
| Anand Vihar | none | none | none | none | none | none | 25,290 | 19,504 |
| ITO | 13,690 | 1,544 | none | none | none | none | 26,007 | 20,729 |
| Lodhi Road | 10,042 | 15,648 | 5,418 | 666 | none | none | 19,915 | 20,635 |
| Punjabi Bagh | none | none | none | none | none | none | 24,857 | 20,951 |
| R.K. Puram | none | none | none | none | none | none | 25,412 | 20,833 |
| Dwarka Sector 8 | 14,905 | 11,502 | 4,110 | 1,697 | none | none | 26,316 | 21,799 |
| Rohini | 12,629 | 10,911 | 3,507 | 1,323 | none | none | 23,271 | 18,742 |
| Okhla Phase-2 | 12,546 | 11,231 | 4,182 | 2,089 | none | none | 26,116 | 21,844 |

Weather (Delhi, hourly): saved for 2019 to 2026, complete.

## 3. Coverage report (readings averaged to hours; ≥16 valid hours = good day)

An earlier version of this table counted 15-minute readings as if they were hours, so a day with
only 4 hours of data passed the "16 valid hours" rule. `plot_pm25_history.py` now averages to
hours first (`hourly_mean()` in `src/ingest/openaq.py`). Good-day counts dropped by 5 to 17%.

| Station | Valid hours | Good days | Span |
|---|---|---|---|
| Anand Vihar | 12,447 | 520 | 2025-02-19 to 2026-10-06 |
| ITO | 16,962 | 703 | 2019-01-03 to 2026-10-06 |
| Lodhi Road | 23,434 | 885 | 2019-01-03 to 2026-10-06 |
| Punjabi Bagh | 12,452 | 519 | 2025-02-19 to 2026-10-06 |
| R.K. Puram | 12,692 | 530 | 2025-02-19 to 2026-10-06 |
| Dwarka Sector 8 | 25,653 | 1,014 | 2019-01-03 to 2026-10-06 |
| Rohini | 24,077 | 952 | 2019-01-03 to 2026-10-06 |
| Okhla Phase-2 | 25,408 | 989 | 2019-01-03 to 2026-10-06 |

Worst day: 2021-01-15 (492 µg/m³). Average November 221 vs July 38 µg/m³ (5.9x).
For scale: 2019-01-01 to 2026-10-06 is 2,836 days, so the best station has 36% of days.

## 4. Key problem: gaps, and why they exist

**Cause 1: OpenAQ has no Indian government data from Nov 2022 to 18 Feb 2025.**
Checked both the S3 archive and the API (`/sensors/{id}/days`) for every sensor at ids 235 and
8239: zero days in 2023 and 2024. Every CPCB/DPCC location near our stations shows the same hole.
This cannot be fixed from OpenAQ. The only Delhi location with files for every year 2016 to 2026
is id 8118, "New Delhi" (AirNow, the US Embassy monitor).

**Cause 2: OpenAQ splits each physical station across several location ids.**
The id that reports today often holds only 2016 to 2018 plus 2025 onward; the 2018 to 2022 data
sits under a sibling id with the same name (provider `caaqm`). Archive years per id:

| Station | Current id (years) | Sibling id (years) |
|---|---|---|
| Anand Vihar | 235 (2015-18, 2025-26) | 10487 (2018-21), 5509 (2018, 2021-22) |
| Punjabi Bagh | 50 (2015-18, 2025-26) | 6357 (2018-22) |
| R.K. Puram | 17 (2015-18, 2025-26) | 7044 (2018-22) |
| ITO | 5613 (2018-20, 2025-26) | 10489 (2020-22) |

So 2019 to 2022 for these four stations is recoverable by downloading the sibling ids too and
stitching them together. This is not implemented yet.

**Cause 3: 2021 and 2022 are thin everywhere** (readings every 30 to 60 minutes, with many missing days).

## 5. Chart note
Fixed: `pm25_history_delhi.png` now breaks the lines at gaps instead of drawing straight across
2023 and 2024. Still open: the title says "median of 8 stations", but before 2025 only 5 stations
have data. `pm25_by_month_delhi.png` averages over whichever years exist, so it is indicative only.

## Open decision
1. Stitch sibling ids to recover 2019 to 2022 for Anand Vihar, Punjabi Bagh, R.K. Puram and ITO
   (code change: a list of extra ids per station).
2. What to do about Nov 2022 to Feb 2025, which covers two winters:
   a. accept the hole and train on 2019-22 plus 2025-26;
   b. fill it from another source (CPCB's own CAAQM portal has it, but needs manual downloads);
   c. add the US Embassy station (8118) as a ninth, continuous station.
