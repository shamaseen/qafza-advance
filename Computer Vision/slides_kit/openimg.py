"""Fetch a photograph for a slide from Openverse, with its licence recorded.

Most pictures on the web cannot be put in teaching material: a figure lifted from a
paper or a blog is someone else's copyright, and a course that ships it is not yours to
give away. Openverse indexes the ones that can - Creative Commons and public domain,
from Flickr, Wikimedia, museums - and returns the attribution with every result.

    python3 openimg.py "capybara" --into "../Chapter 5/slides/images" --name capy
    python3 openimg.py "cracked concrete" --licences cc0,pdm --into images

Every download appends a line to CREDITS.md next to the image. Nothing is fetched
without that line, because the licence is the only reason the picture may be used.

No API key is needed. Anonymous use is rate limited; this is a once-per-image tool.
"""
import argparse
import json
import os
import sys
import urllib.parse
import urllib.request

API = "https://api.openverse.org/v1/images/"
AGENT = {"User-Agent": "qafza-course-slides/1.0 (teaching material)"}
CC_URL = "https://creativecommons.org/licenses/%s/%s/"


def search(query, licences="cc0,pdm,by,by-sa", size=None, n=8):
    params = {"q": query, "license": licences, "page_size": n, "format": "json"}
    if size:
        params["size"] = size
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers=AGENT)
    with urllib.request.urlopen(req, timeout=30) as fh:
        return json.load(fh)["results"]


def attribution(item):
    """The line the licence actually requires: title, creator, licence, and where from."""
    lic, ver = item.get("license", "?"), item.get("license_version", "")
    name = "CC %s %s" % (lic.upper(), ver) if lic not in ("pdm", "cc0") else lic.upper()
    url = item.get("license_url") or (CC_URL % (lic, ver) if ver else "")
    return "%s by %s - %s%s - via %s (%s)" % (
        item.get("title") or "untitled", item.get("creator") or "unknown", name,
        " <%s>" % url if url else "", item.get("source", "openverse"),
        item.get("foreign_landing_url", ""))


def fetch(item, into, name):
    os.makedirs(into, exist_ok=True)
    ext = os.path.splitext(urllib.parse.urlparse(item["url"]).path)[1] or ".jpg"
    path = os.path.join(into, name + ext)
    req = urllib.request.Request(item["url"], headers=AGENT)
    with urllib.request.urlopen(req, timeout=60) as fh, open(path, "wb") as out:
        out.write(fh.read())

    credits = os.path.join(into, "CREDITS.md")
    first = not os.path.exists(credits)
    with open(credits, "a", encoding="utf-8") as fh:
        if first:
            fh.write("# Picture credits\n\nEvery photograph in this folder that came from "
                     "outside the course, with the licence that lets it be here.\n\n")
        fh.write("- `%s` - %s\n" % (os.path.basename(path), attribution(item)))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("query")
    ap.add_argument("--into", default="images")
    ap.add_argument("--name", default=None, help="file name without the extension")
    ap.add_argument("--licences", default="cc0,pdm,by,by-sa",
                    help="cc0 and pdm need no credit line; by and by-sa do")
    ap.add_argument("--size", default="large", choices=["small", "medium", "large"])
    ap.add_argument("-n", type=int, default=8, help="how many results to list")
    ap.add_argument("--pick", type=int, default=None, help="download this result")
    args = ap.parse_args(argv)

    results = search(args.query, args.licences, args.size, args.n)
    if not results:
        print("nothing found under those licences")
        return 1
    for i, item in enumerate(results):
        print("%2d  %-44s %-8s %s" % (i, (item.get("title") or "")[:44],
                                      item.get("license", ""), item.get("creator", "")[:24]))
    if args.pick is None:
        print("\nrun again with --pick N --name <file> to download one")
        return 0
    item = results[args.pick]
    path = fetch(item, args.into, args.name or args.query.replace(" ", "_"))
    print("\nsaved %s" % path)
    print("credit: %s" % attribution(item))
    return 0


if __name__ == "__main__":
    sys.exit(main())
