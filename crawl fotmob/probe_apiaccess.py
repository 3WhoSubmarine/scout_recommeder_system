"""Fetch the /api-access page to understand the API structure."""
import urllib.request
import ssl
import re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

BASE = "https://playerelo.football"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"

for path in ["/api-access", "/api-access/docs", "/docs", "/api/docs"]:
    url = BASE + path
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10, context=ctx) as r:
            body = r.read(100000).decode(errors="replace")
            print(f"\n=== {path} ({len(body)} bytes) ===")
            # strip tags for readability
            text = re.sub(r'<[^>]+>', ' ', body)
            text = re.sub(r'\s+', ' ', text).strip()
            print(text[:5000])
    except Exception as e:
        print(f"FAIL {path}: {e}")
