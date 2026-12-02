"""Check every DOI in the bibliography against Crossref (title, first author, year, journal, volume, pages).

Usage: python tests/check_references.py <path/to/references.bib> [output.md] [main.bbl]
       (with main.bbl, only the references cited in the article are checked)
Writes a Markdown report; entries without a DOI (books, data sets) are listed for manual checking.
No personal information is sent: requests carry a generic user agent only.
"""
import sys, re, json, time, difflib, unicodedata
from pathlib import Path
import requests

UA = {"User-Agent": "bibliography-check/1.0"}


def parse_bib(text):
    out = []
    text = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("%"))
    for chunk in re.split(r"\n(?=@)", "\n" + text):
        m = re.match(r"\s*@(\w+)\{([^,]+),(.*)\}\s*$", chunk, flags=re.S)
        if not m:
            continue
        typ, key, body = m.group(1), m.group(2).strip(), m.group(3)
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", body):
            fields[fm.group(1).lower()] = fm.group(2)
        out.append((typ, key, fields))
    return out


def norm(s):
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s or "")
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def cited_keys(bbl):
    """Keys of the references actually printed in the article (from the BibTeX .bbl file)."""
    txt = Path(bbl).read_text(encoding="utf-8")
    return [m.group(1) for m in re.finditer(r"\\bibitem\s*(?:\[(?:[^\[\]]|\[[^\]]*\])*\])?\s*\{([^}]+)\}", txt)]


def main(bib, out_md, bbl=None):
    entries = parse_bib(Path(bib).read_text(encoding="utf-8"))
    scope = "all entries of the .bib file"
    if bbl:
        keys = set(cited_keys(bbl))
        entries = [e for e in entries if e[1] in keys]
        scope = f"the {len(keys)} references cited in the article (from `{Path(bbl).name}`)"
    rows, problems, nodoi = [], [], []
    for typ, key, f in entries:
        doi = f.get("doi")
        if not doi:
            nodoi.append((key, typ, f.get("title", "")))
            continue
        for attempt in range(4):
            try:
                r = requests.get(f"https://api.crossref.org/works/{doi}", headers=UA, timeout=30)
                break
            except Exception:
                time.sleep(2)
        if r.status_code != 200:
            problems.append(f"{key}: DOI {doi} not found in Crossref (HTTP {r.status_code})")
            rows.append((key, doi, "NOT FOUND", "", "", "", ""))
            continue
        m = r.json()["message"]
        t_cr = (m.get("title") or [""])[0]
        sim = difflib.SequenceMatcher(None, norm(t_cr), norm(f.get("title", ""))).ratio()
        fam = [a.get("family", "") for a in m.get("author", [])]
        first_bib = norm(f.get("author", "").split(" and ")[0].split(",")[0])
        auth_ok = (not fam) or (norm(fam[0]) in first_bib or first_bib in norm(fam[0]))   # some records (e.g. Econometrica) carry no author list
        yr = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        yr_pub = (m.get("published-print", {}).get("date-parts") or [[None]])[0][0]
        year_ok = str(f.get("year", "")) in (str(yr), str(yr_pub))
        vol_ok = (not f.get("volume")) or str(m.get("volume", "")) == f.get("volume", "")
        pg_bib = f.get("pages", "").replace("--", "-")
        pg_cr = m.get("page", "") or m.get("article-number", "")
        pg_ok = (not pg_bib) or pg_bib == pg_cr or pg_bib.split("-")[0] == str(pg_cr).split("-")[0]
        status = "OK" if sim > 0.85 and auth_ok and year_ok and vol_ok and pg_ok else "CHECK"
        if status != "OK":
            problems.append(f"{key}: title sim {sim:.2f}, first author {'ok' if auth_ok else fam[:1]}, year {f.get('year')} vs {yr}/{yr_pub}, "
                            f"volume {f.get('volume')} vs {m.get('volume')}, pages {pg_bib} vs {pg_cr}; Crossref title: {t_cr}")
        rows.append((key, doi, status, f"{sim:.2f}", (m.get("container-title") or [""])[0], f"{m.get('volume', '')}", f"{pg_cr}"))
        time.sleep(0.2)
    lines = ["# Bibliography check against Crossref", "", f"Source: `{bib}`; scope: {scope}: {len(entries)} entries, {len(rows)} with DOI, "
             f"{len(nodoi)} without DOI.", "",
             "| Key | DOI | Status | Title similarity | Journal (Crossref) | Vol. | Pages |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} | {e} | {g} | {h} |" for a, b, c, d, e, g, h in rows]
    lines += ["", "## Entries flagged for attention", ""] + ([f"- {p}" for p in problems] or ["- none"])
    lines += ["", "## Entries without DOI (checked manually)", ""] + [f"- `{k}` ({t}): {ti}" for k, t, ti in nodoi]
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-(len(problems) + len(nodoi) + 6):]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "reference_check.md", sys.argv[3] if len(sys.argv) > 3 else None)
