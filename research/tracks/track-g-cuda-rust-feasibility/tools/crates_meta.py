#!/usr/bin/env python3
"""Read-only: query crates.io JSON API for crate metadata (license, versions, repo, downloads)."""
import sys, json, urllib.request
UA = {"User-Agent": "track-g-cuda-rust-feasibility (research; contact: local)"}
for name in sys.argv[1:]:
    try:
        req = urllib.request.Request(f"https://crates.io/api/v1/crates/{name}", headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.load(r)
        c = d["crate"]
        vs = [v for v in d.get("versions", []) if not v["yanked"]]
        stable = [v["num"] for v in vs if "-" not in v["num"]]
        print(f"{name:<22} max={c['max_version']:<14} newest_stable={stable[0] if stable else '-':<12} lic={c.get('license')!s:<22} total_dl={c.get('downloads')!s:<10} updated={c.get('updated_at','')[:10]} repo={c.get('repository')}")
        print(f"{'':<22} desc: {(c.get('description') or '')[:150]}")
    except Exception as e:
        print(f"{name:<22} ERROR {e}")
