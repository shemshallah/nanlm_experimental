"""Corpus source catalogue.

Every entry is a public HuggingFace dataset that streams without credentials.
The list deliberately mixes books, encyclopedic prose, web text, news, code,
science, poetry, and several languages.  A 10B-bit run needs roughly 0.4-1.2
GB of payload text after the noise ratio is applied, so the defaults fetch a
little over 1 GB and cap each source independently.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str
    path: str
    config: str | None
    split: str
    field: str
    kind: str
    lang: str
    target_mb: float
    max_docs: int = 20_000
    min_chars: int = 80


SOURCES: tuple[Source, ...] = (
    # ------------------------------------------------------------------
    # books and long-form prose
    # ------------------------------------------------------------------
    Source("pg19", "emozilla/pg19", None, "train", "text", "book", "en", 180, 4000),
    Source("gutenberg", "manu/project_gutenberg", None, "en", "text", "book", "en", 120, 3000),
    Source("bookcorpus", "lucadiliello/bookcorpusopen", None, "train", "text", "book", "en", 100, 4000),
    # ------------------------------------------------------------------
    # encyclopedic prose, multilingual
    # ------------------------------------------------------------------
    Source("wikipedia_en", "wikimedia/wikipedia", "20231101.en", "train", "text", "encyclopedia", "en", 110, 12_000),
    Source("wikipedia_fr", "wikimedia/wikipedia", "20231101.fr", "train", "text", "encyclopedia", "fr", 30, 6_000),
    Source("wikipedia_de", "wikimedia/wikipedia", "20231101.de", "train", "text", "encyclopedia", "de", 30, 6_000),
    Source("wikipedia_es", "wikimedia/wikipedia", "20231101.es", "train", "text", "encyclopedia", "es", 30, 6_000),
    Source("wikipedia_it", "wikimedia/wikipedia", "20231101.it", "train", "text", "encyclopedia", "it", 25, 6_000),
    Source("wikipedia_pt", "wikimedia/wikipedia", "20231101.pt", "train", "text", "encyclopedia", "pt", 25, 6_000),
    Source("wikipedia_nl", "wikimedia/wikipedia", "20231101.nl", "train", "text", "encyclopedia", "nl", 20, 5_000),
    Source("wikipedia_pl", "wikimedia/wikipedia", "20231101.pl", "train", "text", "encyclopedia", "pl", 20, 5_000),
    Source("wikipedia_ru", "wikimedia/wikipedia", "20231101.ru", "train", "text", "encyclopedia", "ru", 25, 5_000),
    Source("wikipedia_ja", "wikimedia/wikipedia", "20231101.ja", "train", "text", "encyclopedia", "ja", 25, 5_000),
    Source("wikipedia_zh", "wikimedia/wikipedia", "20231101.zh", "train", "text", "encyclopedia", "zh", 25, 5_000),
    # ------------------------------------------------------------------
    # web, news, dialogue-adjacent prose
    # ------------------------------------------------------------------
    Source("wikitext", "Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text", "encyclopedia", "en", 80, 60_000),
    Source("fineweb", "HuggingFaceFW/fineweb", "sample-10BT", "train", "text", "web", "en", 140, 40_000),
    Source("openwebtext", "Skylion007/openwebtext", None, "train", "text", "web", "en", 90, 20_000),
    Source("cc_news", "vblagoje/cc_news", None, "train", "text", "news", "en", 70, 30_000),
    # ------------------------------------------------------------------
    # science, poetry, code
    # ------------------------------------------------------------------
    Source("arxiv", "open-index/open-arxiv", None, "train", "abstract", "science", "en", 55, 40_000),
    Source("poetry", "merve/poetry", None, "train", "text", "poetry", "en", 20, 12_000),
    Source("code", "codeparrot/codeparrot-clean", None, "train", "content", "code", "en", 90, 12_000),
)


def by_name(name: str) -> Source:
    for s in SOURCES:
        if s.name == name:
            return s
    raise KeyError(f"unknown source {name!r}")
