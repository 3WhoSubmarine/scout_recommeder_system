import os
"""
crawl_playerelo.py

Crawler for the PlayerElo REST API (https://data-api.playerelo.football).
API key: Bearer token, passed as Authorization header.

Endpoints covered:
  GET /v1/players              – search players by name
  GET /v1/players/{id}         – player profile + current ratings
  GET /v1/players/{id}/history – Elo history over time
  GET /v1/players/{id}/value   – market-value estimate
  GET /v1/players/{id}/trend   – form/trend analysis
  GET /v1/players/{id}/style   – playing-style profile
  GET /v1/clubs/{id}           – club profile
  GET /v1/clubs/{id}/players   – squad ratings
  GET /v1/leagues              – all leagues
  GET /v1/leagues/{id}/players – league rankings
  GET /v1/predictions          – upcoming match predictions
  GET /v1/fixtures             – upcoming fixtures
  GET /v1/usage                – API quota usage

Usage examples
--------------
  # Search and fetch a player
  python crawl_playerelo.py --player "Mbappe"

  # Fetch by player id
  python crawl_playerelo.py --player-id 54808

  # Fetch club squad
  python crawl_playerelo.py --club "Real Madrid"

  # Fetch predictions for LaLiga today
  python crawl_playerelo.py --predictions --league SPA1

  # Save all output to a folder
  python crawl_playerelo.py --player "Mbappe" --out-dir ./playerelo_data

  # Show API usage
  python crawl_playerelo.py --usage
"""

import json
import time
import argparse
import urllib.request
import urllib.parse
import urllib.error
import ssl
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_KEY = os.environ.get("PE_API_KEY")
BASE_URL = "https://data-api.playerelo.football"

# The API server has an expired TLS cert — disable verification.
# Remove / change this once the cert is renewed.
_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode    = ssl.CERT_NONE

RATE_LIMIT_DELAY = 0.5   # seconds between requests (be polite)


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------

def _request(path: str, params: dict | None = None, retries: int = 3) -> dict | list:
    """
    Make a GET request to the PlayerElo API.
    Returns the parsed JSON body.
    Raises on non-2xx after retries.
    """
    qs = ("?" + urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})) if params else ""
    url = BASE_URL + path + qs

    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Accept":        "application/json",
                "User-Agent":    "crawl_playerelo/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            body = e.read(500).decode(errors="replace")
            if e.code == 429:
                wait = 60
                print(f"  Rate-limited (429). Waiting {wait}s …")
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code} for {url}: {body}") from e
        except urllib.error.URLError as e:
            if attempt < retries:
                print(f"  Network error ({e.reason}), retry {attempt}/{retries} …")
                time.sleep(2 ** attempt)
            else:
                raise

    raise RuntimeError(f"Gave up after {retries} retries for {url}")


def _paginate(path: str, params: dict | None = None, limit: int = 100) -> list:
    """Collect all pages from a paginated endpoint."""
    params = dict(params or {})
    params["limit"] = limit
    params["offset"] = 0
    results = []
    while True:
        page = _request(path, params)
        if isinstance(page, list):
            results.extend(page)
            if len(page) < limit:
                break
            params["offset"] += limit
        elif isinstance(page, dict) and "data" in page:
            chunk = page["data"]
            results.extend(chunk)
            if len(chunk) < limit:
                break
            params["offset"] += limit
        else:
            results.append(page)
            break
        time.sleep(RATE_LIMIT_DELAY)
    return results


# ---------------------------------------------------------------------------
# High-level fetch functions
# ---------------------------------------------------------------------------

def search_players(name: str, limit: int = 10) -> list:
    """
    Search players by name. Returns a list of player stubs.
    Tries the exact query first, then a few accent variants.
    """
    # Common accent substitutions for football names
    variants = [name]
    accent_map = {"e": "é", "a": "á", "o": "ó", "u": "ú", "i": "í", "n": "ñ"}
    for plain, accented in accent_map.items():
        if plain in name.lower() and accented not in name:
            v = name.lower().replace(plain, accented, 1).capitalize()
            if v not in variants:
                variants.append(v)
            # also try replacing last occurrence
            v2 = name[::-1].lower().replace(plain, accented, 1)[::-1]
            if v2 not in variants:
                variants.append(v2)

    for variant in variants:
        result = _request("/v1/players", {"search": variant, "limit": limit})
        if result:
            return result
        time.sleep(RATE_LIMIT_DELAY)
    return []


def get_player(player_id: int) -> dict:
    """Full player profile with current Elo, EAR, position, club."""
    return _request(f"/v1/players/{player_id}")


def get_player_history(player_id: int, from_date: str | None = None, to_date: str | None = None, context: str | None = None) -> list:
    """
    Elo history for a player.
    context: optional filter, e.g. 'SPA1' (league code) or 'CL'.
    """
    return _request(f"/v1/players/{player_id}/history", {
        "from": from_date, "to": to_date, "context": context
    })


def get_player_value(player_id: int) -> dict:
    """Market-value estimate from PlayerElo's model."""
    return _request(f"/v1/players/{player_id}/value")


def get_player_trend(player_id: int) -> dict:
    """Form / trend analysis (recent performance vs career)."""
    return _request(f"/v1/players/{player_id}/trend")


def get_player_style(player_id: int) -> dict:
    """Playing-style profile (positional, defensive, creative, etc.)."""
    return _request(f"/v1/players/{player_id}/style")


def get_player_opportunities(player_id: int, top_n: int = 10) -> list:
    """Transfer-fit opportunities: clubs where this player would thrive."""
    return _request(f"/v1/players/{player_id}/opportunities", {"top_n": top_n})


def get_club(team_id: int) -> dict:
    return _request(f"/v1/clubs/{team_id}")


def get_club_squad(team_id: int) -> list:
    """All rated players currently at the club."""
    return _paginate(f"/v1/clubs/{team_id}/players")


def get_club_style(team_id: int) -> dict:
    return _request(f"/v1/clubs/{team_id}/style")


def get_club_squad_gaps(team_id: int) -> dict:
    return _request(f"/v1/clubs/{team_id}/squad-gaps")


def search_clubs(name: str, limit: int = 10) -> list:
    return _request("/v1/clubs", {"search": name, "limit": limit})


def get_leagues() -> list:
    return _request("/v1/leagues")


def get_league_players(league_id: str, limit: int = 100) -> list:
    return _paginate(f"/v1/leagues/{league_id}/players", limit=limit)


def get_league(league_id: str) -> dict:
    return _request(f"/v1/leagues/{league_id}")


def get_predictions(league: str | None = None, match_date: str | None = None, limit: int = 50) -> list:
    """Upcoming match predictions. league: competition code (e.g. 'SPA1', 'ENG1')."""
    return _request("/v1/predictions", {
        "league": league,
        "date":   match_date or str(date.today()),
        "limit":  limit,
    })


def get_fixtures(league: str | None = None, match_date: str | None = None, limit: int = 50) -> list:
    return _request("/v1/fixtures", {
        "league": league,
        "date":   match_date or str(date.today()),
        "limit":  limit,
    })


def get_usage() -> dict:
    """Returns current API quota usage for this key."""
    return _request("/v1/usage")


# ---------------------------------------------------------------------------
# Fetch everything for a single player
# ---------------------------------------------------------------------------

def fetch_player_full(player_id: int) -> dict:
    """
    Collect all available data for one player.
    Returns a dict with keys: profile, history, value, trend, style, opportunities.
    """
    print(f"  Fetching player {player_id} …")
    data = {"player_id": player_id}

    data["profile"] = get_player(player_id)
    time.sleep(RATE_LIMIT_DELAY)

    try:
        data["history"] = get_player_history(player_id)
        time.sleep(RATE_LIMIT_DELAY)
    except Exception as e:
        print(f"    history: {e}")
        data["history"] = []

    try:
        data["value"] = get_player_value(player_id)
        time.sleep(RATE_LIMIT_DELAY)
    except Exception as e:
        print(f"    value: {e}")
        data["value"] = {}

    try:
        data["trend"] = get_player_trend(player_id)
        time.sleep(RATE_LIMIT_DELAY)
    except Exception as e:
        print(f"    trend: {e}")
        data["trend"] = {}

    try:
        data["style"] = get_player_style(player_id)
        time.sleep(RATE_LIMIT_DELAY)
    except Exception as e:
        print(f"    style: {e}")
        data["style"] = {}

    try:
        data["opportunities"] = get_player_opportunities(player_id)
        time.sleep(RATE_LIMIT_DELAY)
    except Exception as e:
        print(f"    opportunities: {e}")
        data["opportunities"] = []

    return data


def fetch_club_full(team_id: int) -> dict:
    """Collect profile, squad, style, and squad-gaps for a club."""
    print(f"  Fetching club {team_id} …")
    data = {"team_id": team_id}
    data["profile"]    = get_club(team_id);           time.sleep(RATE_LIMIT_DELAY)
    data["squad"]      = get_club_squad(team_id);     time.sleep(RATE_LIMIT_DELAY)
    data["style"]      = get_club_style(team_id);     time.sleep(RATE_LIMIT_DELAY)
    data["squad_gaps"] = get_club_squad_gaps(team_id); time.sleep(RATE_LIMIT_DELAY)
    return data


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def _save(data: dict | list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Crawl PlayerElo API and save results as JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--player",    metavar="NAME",  help="Search and fetch a player by name")
    p.add_argument("--player-id", metavar="ID",    type=int, help="Fetch a player by PlayerElo ID")
    p.add_argument("--club",      metavar="NAME",  help="Search and fetch a club by name")
    p.add_argument("--club-id",   metavar="ID",    type=int, help="Fetch a club by PlayerElo team ID")
    p.add_argument("--league",    metavar="CODE",  help="Fetch league info + top players (e.g. SPA1, ENG1, CL)")
    p.add_argument("--leagues",   action="store_true", help="List all available leagues")
    p.add_argument("--predictions", action="store_true", help="Fetch upcoming match predictions")
    p.add_argument("--fixtures",    action="store_true", help="Fetch upcoming fixtures")
    p.add_argument("--league-filter", metavar="CODE", help="League filter for --predictions / --fixtures")
    p.add_argument("--date",      metavar="YYYY-MM-DD", help="Date filter for --predictions / --fixtures")
    p.add_argument("--usage",     action="store_true", help="Show API quota usage")
    p.add_argument("--out-dir",   metavar="DIR",   default="./playerelo_data",
                   help="Output directory for JSON files (default: ./playerelo_data)")
    return p


def main():
    args = build_parser().parse_args()
    out = Path(args.out_dir)

    if args.usage:
        data = get_usage()
        print(json.dumps(data, indent=2))
        _save(data, out / "usage.json")
        return

    if args.player:
        print(f"Searching player: {args.player}")
        results = search_players(args.player)
        print(f"  Found {len(results)} result(s):")
        for r in results:
            pid  = r.get("player_id") or r.get("id")
            name = r.get("player_name") or r.get("name")
            elo  = r.get("elo")
            team = r.get("current_team", "")
            print(f"    [{pid}] {name}  elo={elo}  team={team}")
        if results:
            pid = results[0].get("player_id") or results[0].get("id")
            if pid:
                player_data = fetch_player_full(int(pid))
                slug = args.player.lower().replace(" ", "_")
                _save(player_data, out / f"player_{pid}_{slug}.json")

    if args.player_id:
        player_data = fetch_player_full(args.player_id)
        _save(player_data, out / f"player_{args.player_id}.json")

    if args.club:
        print(f"Searching club: {args.club}")
        results = search_clubs(args.club)
        print(f"  Found {len(results)} result(s):")
        for r in results:
            tid  = r.get("team_id") or r.get("id")
            name = r.get("team_name") or r.get("name")
            print(f"    [{tid}] {name}")
        if results:
            tid = results[0].get("team_id") or results[0].get("id")
            if tid:
                club_data = fetch_club_full(int(tid))
                slug = args.club.lower().replace(" ", "_")
                _save(club_data, out / f"club_{tid}_{slug}.json")

    if args.club_id:
        club_data = fetch_club_full(args.club_id)
        _save(club_data, out / f"club_{args.club_id}.json")

    if args.leagues:
        data = get_leagues()
        print(f"Leagues ({len(data)}):")
        for lg in data:
            print(f"  [{lg.get('id') or lg.get('code')}] {lg.get('name')}")
        _save(data, out / "leagues.json")

    if args.league:
        print(f"Fetching league: {args.league}")
        info = get_league(args.league)
        _save(info, out / f"league_{args.league}.json")
        players = get_league_players(args.league)
        _save(players, out / f"league_{args.league}_players.json")

    if args.predictions:
        data = get_predictions(league=args.league_filter, match_date=args.date)
        print(f"Predictions: {len(data)} matches")
        _save(data, out / "predictions.json")

    if args.fixtures:
        data = get_fixtures(league=args.league_filter, match_date=args.date)
        print(f"Fixtures: {len(data)} matches")
        _save(data, out / "fixtures.json")

    if not any([
        args.player, args.player_id, args.club, args.club_id,
        args.leagues, args.league, args.predictions, args.fixtures, args.usage,
    ]):
        build_parser().print_help()


if __name__ == "__main__":
    main()
