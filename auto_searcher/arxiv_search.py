"""arXiv search via the public Atom API. No fabricated sources."""

from __future__ import annotations

import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from typing import List


ATOM_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_LAST_CALL_AT = [0.0]
_MIN_INTERVAL = 3.5  # arXiv API recommends >= 3 s between calls.


@dataclass
class Paper:
    arxiv_id: str
    title: str
    authors: List[str]
    summary: str
    published: str
    link: str
    primary_category: str

    def to_dict(self) -> dict:
        return asdict(self)


def _pace():
    delta = time.time() - _LAST_CALL_AT[0]
    if delta < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - delta)
    _LAST_CALL_AT[0] = time.time()


def search(query: str, max_results: int = 8, timeout: int = 12,
           retries: int = 2) -> List[Paper]:
    """Hit the arXiv API with pacing + retry. Returns [] on permanent failure."""
    q = urllib.parse.quote(query)
    url = (
        f"http://export.arxiv.org/api/query?search_query={q}"
        f"&start=0&max_results={max_results}&sortBy=relevance&sortOrder=descending"
    )
    payload = None
    for attempt in range(retries):
        _pace()
        req = urllib.request.Request(url, headers={"User-Agent": "auto-searcher/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = resp.read()
                break
        except Exception as exc:
            backoff = 2.0 * (2 ** attempt)
            print(f"  [arxiv] attempt {attempt+1}/{retries} FAILED query='{query[:60]}' "
                  f"err={type(exc).__name__}: {str(exc)[:80]} ; backoff {backoff:.1f}s")
            time.sleep(backoff)
    if payload is None:
        return []

    root = ET.fromstring(payload)
    out: List[Paper] = []
    for entry in root.findall("a:entry", ATOM_NS):
        link_el = entry.find("a:id", ATOM_NS)
        title_el = entry.find("a:title", ATOM_NS)
        summary_el = entry.find("a:summary", ATOM_NS)
        pub_el = entry.find("a:published", ATOM_NS)
        cat_el = entry.find("arxiv:primary_category", ATOM_NS)
        authors = [a.findtext("a:name", default="", namespaces=ATOM_NS) or ""
                   for a in entry.findall("a:author", ATOM_NS)]
        link = (link_el.text or "").strip() if link_el is not None else ""
        m = re.search(r"abs/([\w.\-]+)$", link)
        arxiv_id = m.group(1) if m else link
        out.append(Paper(
            arxiv_id=arxiv_id,
            title=(title_el.text or "").strip().replace("\n", " ") if title_el is not None else "",
            authors=authors,
            summary=(summary_el.text or "").strip().replace("\n", " ") if summary_el is not None else "",
            published=(pub_el.text or "").strip() if pub_el is not None else "",
            link=link,
            primary_category=(cat_el.attrib.get("term") if cat_el is not None else "") or "",
        ))
    return out


# Mechanism-keyword vocabulary. Hits in abstracts trigger candidate matches.
MECHANISM_KEYWORDS = {
    "reservoir": ["reservoir computing", "echo state", "liquid state machine"],
    "random_features": ["random feature", "random projection", "random fourier"],
    "wasserstein": ["optimal transport", "wasserstein", "sliced wasserstein"],
    "automaton": ["cellular automaton", "cellular automata", "wolfram rule"],
    "symbolic_dynamics": ["symbolic dynamics", "ordinal pattern", "permutation entropy"],
    "walsh_hadamard": ["walsh", "hadamard transform", "rademacher"],
    "binary_embedding": ["binary embedding", "locality sensitive", "minhash", "simhash"],
    "persistent_homology": ["persistent homology", "topological data analysis", "betti number"],
    "diffusion_maps": ["diffusion map", "spectral embedding"],
    "phase_retrieval": ["phase retrieval", "ptychograph"],
    "graph_signal": ["graph signal", "graph fourier", "graph wavelet"],
    "reaction_diffusion": ["reaction-diffusion", "morphogenesis", "turing pattern"],
}


def extract_mechanisms(papers: List[Paper]) -> List[dict]:
    """Rule-based extraction from abstracts. No vibes — keyword presence only."""
    found = []
    for p in papers:
        text = (p.title + " " + p.summary).lower()
        for mech_key, kws in MECHANISM_KEYWORDS.items():
            for kw in kws:
                if kw in text:
                    found.append({
                        "mechanism": mech_key,
                        "keyword": kw,
                        "arxiv_id": p.arxiv_id,
                        "title": p.title,
                        "category": p.primary_category,
                        "link": p.link,
                    })
                    break
    return found
