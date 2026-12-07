#!/usr/bin/env python3
"""Link checker for this repository.

Default (offline): checks every internal Markdown link and #anchor, and maps
absolute links to this repository's own GitHub URLs (used in docs/index.html)
back to local files.

    python3 docs/check_links.py              # internal links only
    python3 docs/check_links.py --external   # also test external URLs (needs internet)

An HTTP success does not prove a source supports its claim; see SOURCES.md.
"""
import os, re, sys, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REPO_URL = "https://github.com/ishaan-shrivastava-cse/nptel-introduction-to-large-language-models/blob/main/"
SKIP_DIRS = {".git"}

def files(ext):
    for d, ds, fs in os.walk(ROOT):
        ds[:] = [x for x in ds if x not in SKIP_DIRS]
        for f in fs:
            if f.endswith(ext):
                yield os.path.join(d, f)

def slug(h):
    h = re.sub(r"[`*_]", "", h.strip().lower())
    h = re.sub(r"[^\w\- ]", "", h, flags=re.UNICODE)
    return h.replace(" ", "-")

def anchors(path):
    seen, out = {}, set()
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if m:
            s = slug(m.group(1))
            n = seen.get(s, 0)
            out.add(s if n == 0 else f"{s}-{n}")
            seen[s] = n + 1
    return out

def main():
    external = "--external" in sys.argv
    problems, n_links, ext_urls = [], 0, set()
    md_link = re.compile(r"\]\(([^)\s]+)\)")
    for f in files(".md"):
        rel = os.path.relpath(f, ROOT)
        in_code = False
        for i, line in enumerate(open(f, encoding="utf-8"), 1):
            if line.strip().startswith("```"):
                in_code = not in_code
            if in_code:
                continue
            for url in md_link.findall(line):
                n_links += 1
                if url.startswith(("http://", "https://")):
                    ext_urls.add(url); continue
                if url.startswith("mailto:"): continue
                path, _, frag = url.partition("#")
                target = f if path == "" else os.path.normpath(os.path.join(os.path.dirname(f), path))
                if not os.path.exists(target):
                    problems.append(f"{rel}:{i}: missing file {url}"); continue
                if frag and target.endswith(".md") and frag not in anchors(target):
                    problems.append(f"{rel}:{i}: missing anchor #{frag} in {os.path.relpath(target, ROOT)}")
    # html: href attributes
    for f in files(".html"):
        rel = os.path.relpath(f, ROOT)
        text = open(f, encoding="utf-8").read()
        for url in re.findall(r'href="([^"]+)"', text):
            n_links += 1
            if url.startswith(REPO_URL):
                local = os.path.join(ROOT, url[len(REPO_URL):].split("#")[0])
                if not os.path.exists(local):
                    problems.append(f"{rel}: repo link has no local file: {url}")
            elif url.startswith("http"):
                ext_urls.add(url)
            else:
                local = os.path.normpath(os.path.join(os.path.dirname(f), url.split("#")[0]))
                if not os.path.exists(local):
                    problems.append(f"{rel}: missing file {url}")
    # urls in SOURCES.md (tables) for external mode
    for u in re.findall(r"https?://[^\s|;)]+", open(os.path.join(ROOT, "SOURCES.md"), encoding="utf-8").read()):
        ext_urls.add(u)
    print(f"Internal check: {n_links} links examined, {len(problems)} problem(s).")
    for p in problems: print("  BROKEN:", p)
    failed_ext = 0
    if external:
        for u in sorted(ext_urls):
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    print(r.status, u)
            except Exception as e:
                failed_ext += 1
                print("FAIL", u, e)
        print(f"External check: {len(ext_urls)} URLs, {failed_ext} failed.")
    else:
        print(f"External URLs not tested ({len(ext_urls)} found); run with --external.")
    sys.exit(1 if problems else 0)

if __name__ == "__main__":
    main()
