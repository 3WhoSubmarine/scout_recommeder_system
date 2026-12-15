# Phase 1 source feasibility and local pilot

Assessed 12 December 2026 for the declared Arsenal / Brentford, Premier League pilot. The request cutoff is 1 July 2025. This is a source test and an offline import, not a manager-conditioned recommendation.

## Source feasibility

The local FotMob corpus was imported offline. FotMob's current homepage says regular automated extraction is not permitted, and its [robots file](https://www.fotmob.com/robots.txt) disallows generic `/api/*` collection. No fresh FotMob acquisition was performed. Its archived season statistics can support retrospective analysis, with publication and revision timing marked unknown. [FotMob site notice](https://www.fotmob.com/).

[API-Football's free plan](https://www.api-football.com/pricing) currently lists 100 requests/day and limits seasons. Its [October 2026 collection guide](https://www.api-football.com/news/post/how-to-get-all-data-from-a-league-with-api-football) specifies 2022–2024 season-start years for the free tier in 2026, access to the first three `/players` pages, and the need to check `errors`, `paging` and `response` in real responses. No API key is available for this pilot, so endpoint entitlement, page count and field coverage remain unverified. The pilot uses zero API-Football requests. The planned fetch budget is 80/day, retaining 20 requests for retries and diagnostics when an account becomes available.

[football-data.org's free tier](https://www.football-data.org/pricing) lists 12 competitions, fixtures, delayed schedules/results and tables at 10 calls/minute. Squads and lineups appear in paid tiers. Its [API policy](https://docs.football-data.org/general/v4/policies.html) says a current team resource defaults to the current season, so it cannot establish a 1 July 2025 roster by itself. No token is available; the pilot uses zero authenticated requests.

The [Premier League squad list published 12 September 2025](https://www.premierleague.com/en/news/4407896/202526-premier-league-squad-lists) is an example of dated official HTML, and its [robots file](https://www.premierleague.com/robots.txt) does not block that article path. Its publication is after the chosen decision date, so the list cannot be used as an as-of input for this pilot. Official Arsenal announcements remain an adapter candidate; source-specific historical coverage has not been measured.

## Two-club offline data audit

The league-stat index identifies 24 Arsenal and 28 Brentford players with 2024/25 league minutes. All 52 have a saved player profile and an `ok` detailed 2024/25 league entry. A 53rd control player, Idrissa Gana Gueye, has 3,067 listed minutes but the detailed entry is `unavailable`; the importer and later transforms must retain that distinction. The sample also contains three goalkeepers, loan spells and a January/February arrival. See `pilot_players.csv` for each row and `local_pilot_summary.json` for counts.

| Club | Listed fixtures | Profile payloads / league-stat population | Detailed entries / league-stat population | Raw match pages | Current processed match rows |
|---|---:|---:|---:|---:|---:|
| Arsenal | 38/38 | 24/24 | 24/24 | 4/38 | 0/38 |
| Brentford | 38/38 | 28/28 | 28/28 | 4/38 | 0/38 |

This is **source-relative player coverage**, not historical squad coverage. A 2024/25 appearance does not prove membership on 1 July 2025. For example, Raheem Sterling's local career history marks his Arsenal loan ending 30 June 2025. The profile was captured later, so this remains retrospective evidence with unknown publication timing. The sample's 4/38 raw match pages per club are 10.53% match-detail coverage; the existing processed build predates those pages.

The `coverage_by_source_season.csv` file records each measured field, numerator and denominator. The league fixture index meets the proposed 95% fixture-list threshold for these two clubs. Match-detail and historical squad/manager evidence do not meet or cannot be assessed against the proposed gate. The declared scope is therefore **offline parser and statistical research for the two-club pilot**, with no claim that a manager-specific live MVP has passed source feasibility.

## Acquisition decision

The source gate remains blocked for a complete historical recommendation panel. Phase 2 can proceed with the imported raw snapshot and explicit unknown states. A future API pilot needs account credentials in environment variables, authenticated response capture for two clubs and representative edge cases, and field-level completeness before any wider crawl. A fresh season-specific official HTML adapter also needs a dated page whose publication precedes the decision cutoff.

