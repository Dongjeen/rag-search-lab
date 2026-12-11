"""Load the Namhae tourist-attraction table and turn each row into a searchable document."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CSV_PATH = DATA_DIR / "namhae_attractions.csv"


@dataclass(frozen=True)
class Doc:
    id: int  # the dataset's own row number (연번), used as the label in the query set
    name: str
    address: str
    category: str  # 문화재구분: 관광지, 보물, 기념물 ...
    themes: str
    parking: bool
    description: str
    lat: float
    lon: float

    @property
    def text(self) -> str:
        """What the retrievers index. The name is included twice: it is the strongest signal."""
        parts = [self.name, self.name, self.address, self.category, self.themes, self.description]
        return " ".join(p for p in parts if p)

    @property
    def embed_text(self) -> str:
        """A cleaner text for the semantic model: only the name and the description.

        The address and the theme list (봄, 여름, 가을, 친구, 연인 ...) are nearly the same for
        every place. For a place without a description they are most of `text`, which makes all
        such places look alike to an embedding model. Keyword search is not hurt by them (common
        words get a low idf), so BM25 keeps using `text`.
        """
        return f"{self.name}. {self.description}" if self.description else self.name


def _clean(value) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def load_docs(path: Path = CSV_PATH) -> list[Doc]:
    df = pd.read_csv(path, encoding="utf-8")
    docs = []
    for _, r in df.iterrows():
        docs.append(
            Doc(
                id=int(r["연번"]),
                name=_clean(r["관광지명"]),
                address=_clean(r["주소"]),
                category=_clean(r["문화재구분"]),
                themes=_clean(r["관광테마"]),
                parking=_clean(r["주차장 여부"]) == "Y",
                description=_clean(r["상세내용"]).replace('""', '"'),
                lat=float(r["위도"]),
                lon=float(r["경도"]),
            )
        )
    return docs
