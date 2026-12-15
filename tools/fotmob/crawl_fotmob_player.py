"""Crawl FotMob player page: lấy JSON nhúng trong HTML (__NEXT_DATA__).

Dùng:
    pip install requests beautifulsoup4
    python crawl_fotmob_player.py https://www.fotmob.com/players/701154/kylian-mbappe
"""
import json
import sys

import requests
from bs4 import BeautifulSoup

URL = sys.argv[1] if len(sys.argv) > 1 else "https://www.fotmob.com/players/701154/kylian-mbappe"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def get_next_data(url: str) -> dict:
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    tag = soup.find("script", id="__NEXT_DATA__")
    if tag is None:
        raise RuntimeError("Không thấy __NEXT_DATA__ (có thể bị chặn hoặc FotMob đổi cấu trúc)")
    return json.loads(tag.string)


def main():
    nd = get_next_data(URL)
    # Lưu toàn bộ JSON để tự khám phá cấu trúc
    with open("player_raw.json", "w", encoding="utf-8") as f:
        json.dump(nd, f, ensure_ascii=False, indent=2)

    page_props = nd.get("props", {}).get("pageProps", {})
    data = page_props.get("data", page_props)
    print("Top-level keys:", list(data.keys()))

    # Các trường thường gặp (dùng .get để không vỡ nếu FotMob đổi schema)
    summary = {
        "id": data.get("id"),
        "name": data.get("name"),
        "birthDate": data.get("birthDate"),
        "primaryTeam": data.get("primaryTeam"),
        "positionDescription": data.get("positionDescription"),
        "playerInformation": data.get("playerInformation"),
        "mainLeague": data.get("mainLeague"),
        "careerHistory": data.get("careerHistory"),
        "recentMatches": data.get("recentMatches"),
        "traits": data.get("traits"),
    }
    with open("player_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Đã lưu player_raw.json và player_summary.json")


if __name__ == "__main__":
    main()
