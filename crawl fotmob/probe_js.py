"""Fetch Next.js JS chunks and search them for API endpoint patterns."""
import urllib.request
import ssl
import re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

BASE = "https://playerelo.football"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
DPL = "dpl_6j7mGddEJq5BGThLkZ7Mi5CUabGc"

# Fetch the main page to get all chunk names
def get(url, extra_headers=None):
    h = {"User-Agent": UA, "Accept": "*/*"}
    if extra_headers:
        h.update(extra_headers)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=10, context=ctx) as r:
        return r.read().decode(errors="replace")

html = get(BASE + "/")
chunks = re.findall(r'src=["\'](/_next/static/chunks/[^"\']+\.js[^"\']*)["\']', html)
print(f"Found {len(chunks)} JS chunks")

# Patterns we care about
PAT_API   = re.compile(r'["\'](/api/[A-Za-z0-9_/.-]+)["\']')
PAT_FETCH = re.compile(r'fetch\(["\'](https?://[^"\']{5,80})["\']')
PAT_AXIOS = re.compile(r'(?:axios|http)\.[a-z]+\(["\'](https?://[^"\']{5,80})["\']')
PAT_URL   = re.compile(r'["\'](https?://[a-z.]*playerelo[^"\']{3,100})["\']')
PAT_KEY   = re.compile(r'[Kk]ey|[Aa]uthorization|[Aa]pi.?[Kk]ey|[Bb]earer|[Hh]eader')

found_paths = set()
found_urls  = set()

# Try a few of the larger-looking chunks; stop after finding API paths
for chunk_path in chunks[:30]:
    url = BASE + chunk_path
    try:
        body = get(url)
    except Exception as e:
        print(f"  skip {chunk_path}: {e}")
        continue

    paths = PAT_API.findall(body)
    urls  = PAT_URL.findall(body)
    fets  = PAT_FETCH.findall(body)

    found_paths.update(paths)
    found_urls.update(urls)
    found_urls.update(fets)

    if paths or urls or fets:
        print(f"\n=== {chunk_path} ({len(body)} bytes) ===")
        print("  API paths:", paths[:15])
        print("  URLs:", (urls + fets)[:10])

        # Show surrounding context for API paths
        for p in paths[:5]:
            idx = body.find(f'"{p}"')
            if idx == -1:
                idx = body.find(f"'{p}'")
            if idx != -1:
                snippet = body[max(0, idx-120):idx+120]
                print(f"\n  Context for {p}:\n    {snippet}")

print("\n\n=== SUMMARY ===")
print("All API paths found:", sorted(found_paths))
print("All URLs found:", sorted(found_urls)[:30])
