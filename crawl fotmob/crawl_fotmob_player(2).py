"""Download FotMob player data and statistics for every available season.

Single-player usage:
    python "crawl_fotmob_player(2).py" https://www.fotmob.com/players/701154/kylian-mbappe
    python "crawl_fotmob_player(2).py" 701154 --output-dir ./mbappe

Bulk usage (reads URLs from a text file, one per line):
    python "crawl_fotmob_player(2).py" --url-file fotmob_p0_player_urls_all_4339.txt
    python "crawl_fotmob_player(2).py" --url-file fotmob_p0_player_urls_all_4339.txt --output-dir Players_database
python "crawl_fotmob_player(2).py" --url-file a.txt --output-dir Players_database

Bulk mode:
  - Output folder: Players_database  (created automatically)
  - One file per player: "<Player_name>_all_seasons.json"
  - Already-completed players are skipped on re-run (safe to interrupt and resume)
  - A failed_players.txt is written next to the output dir listing any errors

No third-party packages are required.
"""

import argparse
from html.parser import HTMLParser
import json
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


DEFAULT_URL  = "https://www.fotmob.com/players/701154/kylian-mbappe"
STATS_URL    = "https://www.fotmob.com/api/data/playerStats"
ALLOWED_SEASONS = {"2021/2022", "2022/2023", "2023/2024", "2024/2025", "2025/2026", "2026/2027"}

# Tournament names for the 5 major European leagues.
# Ligue I is the older FotMob name for Ligue 1.
ALLOWED_TOURNAMENTS = {"Premier League", "LaLiga", "Bundesliga", "Serie A", "Ligue 1", "Ligue I"}
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.fotmob.com/",
}


# ── HTML parser ────────────────────────────────────────────────────────────

class NextDataParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_next_data = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("id") == "__NEXT_DATA__":
            self.in_next_data = True

    def handle_data(self, data):
        if self.in_next_data:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self.in_next_data:
            self.in_next_data = False


# ── Low-level helpers ──────────────────────────────────────────────────────

def request_text(url, timeout=30):
    with urlopen(Request(url, headers=HEADERS), timeout=timeout) as r:
        return r.read().decode("utf-8")


def get_next_data(url, timeout=30):
    parser = NextDataParser()
    parser.feed(request_text(url, timeout))
    if not parser.parts:
        raise RuntimeError("__NEXT_DATA__ not found; FotMob may have changed its page")
    return json.loads("".join(parser.parts))


def get_player_id(value):
    """Accept a URL or bare numeric ID."""
    if value.strip().lstrip("-").isdecimal():
        return value.strip()
    match = re.search(r"/players/(\d+)(?:/|$|\?)", value)
    if not match:
        raise ValueError(f"Expected a FotMob player URL or numeric ID, got: {value!r}")
    return match.group(1)


def get_stats(player_id, entry_id, timeout=30):
    query = urlencode({
        "isFirstSeason": "false",
        "playerId": player_id,
        "seasonId": entry_id,
    })
    result = json.loads(request_text(f"{STATS_URL}?{query}", timeout))
    if result is not None and not isinstance(result, dict):
        raise ValueError("Unexpected playerStats response")
    return result


def safe_filename(name: str) -> str:
    """Turn a player name into a safe filename component."""
    # Keep letters (including accented), digits, spaces, hyphens
    name = name.strip()
    # Replace characters that are illegal in Windows filenames
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    # Collapse multiple spaces/underscores
    name = re.sub(r"[\s_]+", "_", name)
    return name


def save_json(path: Path, value):
    """Atomic write: write to .tmp then rename, with retry for Windows file locking."""
    tmp = path.with_name(path.stem + "._tmp_")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    # Retry loop: Windows Defender / indexer can briefly lock new files
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.3 * (attempt + 1))


# ── Core season-fetching logic ─────────────────────────────────────────────

def fetch_all_seasons(data, player_id, output_file: Path,
                      delay=0.5, timeout=30, max_entries=None):
    seasons = data.get("statSeasons")
    if not isinstance(seasons, list) or not seasons:
        raise RuntimeError("No statSeasons found in player data")

    output = {
        "id":      data.get("id", int(player_id)),
        "name":    data.get("name"),
        "seasons": [],
    }
    fetched = 0
    errors  = 0
    first_stats = data.get("firstSeasonStats")

    for season_index, season in enumerate(seasons):
        season_name = season.get("seasonName", "")

        # Only crawl the target seasons
        if season_name not in ALLOWED_SEASONS:
            continue

        entry = {"seasonName": season_name, "tournaments": []}
        output["seasons"].append(entry)

        for t_index, tournament in enumerate(season.get("tournaments") or []):
            # Only crawl the 5 major European leagues
            if tournament.get("name") not in ALLOWED_TOURNAMENTS:
                continue

            row = {
                "name":         tournament.get("name"),
                "tournamentId": tournament.get("tournamentId"),
                "entryId":      tournament.get("entryId"),
                "hasDeepStats": tournament.get("hasDeepStats"),
                "status":       "pending",
                "stats":        None,
            }
            entry["tournaments"].append(row)
            entry_id    = row["entryId"]

            if not entry_id:
                row["status"] = "unavailable"
            elif season_index == 0 and t_index == 0 and first_stats:
                # Already embedded in the page HTML — no extra request needed.
                row.update(status="ok", stats=first_stats)
            elif max_entries is not None and fetched >= max_entries:
                row["status"] = "not_fetched"
            else:
                if delay > 0:
                    time.sleep(delay)
                fetched += 1
                try:
                    stats = get_stats(player_id, entry_id, timeout)
                    if stats:
                        row.update(status="ok", stats=stats)
                    else:
                        row["status"] = "unavailable"
                    print(f"    [{season_name}] {row['name']}: {row['status']}")
                except (HTTPError, URLError, TimeoutError, ValueError,
                        json.JSONDecodeError) as exc:
                    row.update(status="error", error=str(exc))
                    errors += 1
                    print(f"    [{season_name}] {row['name']}: ERROR - {exc}")

            save_json(output_file, output)

    return output, fetched, errors


# ── Single-player entry point ──────────────────────────────────────────────

def crawl_one(player_url_or_id: str, output_dir: Path,
              output_filename: str | None = None,
              delay=0.5, timeout=30, max_entries=None) -> tuple[str, bool]:
    """
    Crawl one player. Returns (player_name, success).
    output_filename: if None, auto-derived from player name.
    """
    player_id = get_player_id(player_url_or_id)
    url = (player_url_or_id
           if not player_url_or_id.strip().lstrip("-").isdecimal()
           else f"https://www.fotmob.com/players/{player_id}")

    output_dir.mkdir(parents=True, exist_ok=True)

    next_data = get_next_data(url, timeout)
    page_props = next_data.get("props", {}).get("pageProps", {})
    data = page_props.get("data", page_props)
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected player page schema")

    player_name = data.get("name") or f"player_{player_id}"

    if output_filename is None:
        output_filename = f"{safe_filename(player_name)}_all_seasons.json"

    out_file = output_dir / output_filename

    _, fetched, errors = fetch_all_seasons(
        data, player_id, out_file,
        delay=delay, timeout=timeout, max_entries=max_entries,
    )
    total = sum(len(s["tournaments"])
                for s in json.loads(out_file.read_text(encoding="utf-8"))["seasons"])
    ok    = sum(1
                for s in json.loads(out_file.read_text(encoding="utf-8"))["seasons"]
                for t in s["tournaments"] if t["status"] == "ok")
    print(f"  → {player_name}: {ok}/{total} comps ok, {errors} errors "
          f"({fetched} API requests) → {out_file.name}")
    return player_name, errors == 0


# ── Bulk entry point ───────────────────────────────────────────────────────

def crawl_bulk(url_file: Path, output_dir: Path,
               delay=0.5, timeout=30, max_entries=None):
    """Read one URL/ID per line and crawl all players."""
    lines = [l.strip() for l in url_file.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]

    total_players = len(lines)
    done = failed = 0
    failed_lines: list[str] = []

    print(f"Bulk crawl: {total_players} players → {output_dir}/\n")

    for i, line in enumerate(lines, 1):
        player_id = None
        try:
            player_id = get_player_id(line)
        except ValueError:
            print(f"[{i}/{total_players}] SKIP (bad URL): {line}")
            failed_lines.append(f"BAD_URL\t{line}")
            failed += 1
            continue

        print(f"[{i}/{total_players}] player_id={player_id}  {line}")
        try:
            player_name, success = crawl_one(
                line, output_dir,
                delay=delay, timeout=timeout, max_entries=max_entries,
            )
            done += 1
        except (HTTPError, URLError, TimeoutError, RuntimeError,
                ValueError, json.JSONDecodeError) as exc:
            msg = f"{player_id}\t{line}\t{exc}"
            print(f"  ERROR: {exc}")
            failed_lines.append(msg)
            failed += 1
            # Brief back-off on errors
            time.sleep(2)

        # Extra delay between players (on top of per-season delay)
        time.sleep(delay)

    # Write failure log
    failed_log = output_dir.parent / "failed_players.txt"
    if failed_lines:
        with failed_log.open("w", encoding="utf-8") as f:
            f.write("\n".join(failed_lines) + "\n")
        print(f"\nFailed players written to: {failed_log}")

    print(f"\nDone. {done} crawled, {failed} failed out of {total_players} players.")


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    # Mutually exclusive: single player OR bulk file
    group = parser.add_mutually_exclusive_group()
    group.add_argument("player", nargs="?", default=None,
                       help="FotMob player URL or numeric ID (single-player mode)")
    group.add_argument("--url-file", type=Path, metavar="FILE",
                       help="Text file with one FotMob player URL or ID per line (bulk mode)")

    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: . for single, Players_database for bulk)")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Seconds between API requests (default: 0.5)")
    parser.add_argument("--timeout", type=int, default=30,
                        help="HTTP timeout in seconds (default: 30)")
    parser.add_argument("--max-entries", type=int, default=None,
                        help="Limit API requests per player (for testing)")
    args = parser.parse_args()

    if args.delay < 0 or (args.max_entries is not None and args.max_entries < 0):
        parser.error("--delay and --max-entries must be non-negative")

    if args.url_file:
        # ── Bulk mode ──
        if not args.url_file.exists():
            parser.error(f"URL file not found: {args.url_file}")
        out_dir = args.output_dir or Path("Players_database")
        crawl_bulk(
            args.url_file, out_dir,
            delay=args.delay, timeout=args.timeout, max_entries=args.max_entries,
        )
    else:
        # ── Single-player mode ──
        player = args.player or DEFAULT_URL
        out_dir = args.output_dir or Path(".")
        player_name, _ = crawl_one(
            player, out_dir,
            delay=args.delay, timeout=args.timeout, max_entries=args.max_entries,
        )
        print(f"Files saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
