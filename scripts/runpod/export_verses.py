"""Exporta a lista de versos para o lote do RunPod (`chant_batch.py --verses ...`).

Lê `data/structured/gita_chapter_*_sa.json` (DharmicData, ODbL — texto sânscrito aberto, já no
corpus; NUNCA a Vedabase/BBT) e grava um JSONL pequeno com os pādas de cada verso, no mesmo
formato que o app usa para montar a letra (um pāda por linha; `key` = verse_id do app).
O arquivo vai para a pod por scp; ele não entra no git (`data/runpod/` está no .gitignore).

    python scripts/runpod/export_verses.py [--out data/runpod/gita_all.jsonl] [--source structured|app] [--compare]

`--source structured` (padrão): o verso inteiro, direto dos JSON do DharmicData.
`--source app`: a letra exatamente como o app a monta hoje (índice -> verse_service.padas_of; só no Mac,
com o índice carregado). ATENÇÃO: em muitos versos do Gītā o chunk do índice traz só a 1ª metade do
verso; a chave de cache do app depende da letra, então MP3 gerados a partir do `structured` só
tocam no app depois que o índice/letra do app for corrigido (ver docs/RUNPOD.md). `--compare` conta
quantos versos diferem entre as duas fontes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN = REPO_ROOT / "data" / "structured"
DEFAULT_OUT = REPO_ROOT / "data" / "runpod" / "gita_all.jsonl"

_DANDA_RE = re.compile(r"[।॥|]+")
_DIGIT_RE = re.compile(r"[0-9०-९]")
_ACCENT_RE = re.compile(r"[॒॑]")


def split_padas(text: str) -> list[str]:
    """Divide pelos daṇḍas; descarta o número do verso (`।।12.13।।`)."""
    parts = [p.strip() for p in _DANDA_RE.split(text or "")]
    return [p for p in parts if p and not _DIGIT_RE.search(p)]


def gita_records(structured_dir: Path) -> list[dict]:
    out: list[dict] = []
    for path in sorted(structured_dir.glob("gita_chapter_*_sa.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        chapter = int(doc["chapter"])
        license_ = str(doc.get("license") or "")
        for v in doc.get("verses", []):
            padas = split_padas(str(v.get("text") or ""))
            if not padas:
                continue
            n = int(v["verse"])
            out.append(
                {
                    "key": f"BG.{chapter}.{n}",
                    "locator": f"BG {chapter}.{n}",
                    "title": f"BG {chapter}.{n}",
                    "padas": padas,
                    "reference": " ".join(padas),
                    "license": license_,
                    "source": "DharmicData",
                    "source_url": doc.get("source_url") or "",
                }
            )
    return out


def app_lines_record(rec: dict) -> dict | None:
    """Mesmo verso, com os pādas que o app usa (índice local). None se o verso não está no índice."""
    from vedic_pipeline.api.verse_service import get_verse, padas_of

    bundle = get_verse(rec["key"])
    if not bundle:
        return None
    padas = [p.get("sa") or p.get("iast") or "" for p in padas_of(bundle)]
    if not any(padas):
        return None
    return {**rec, "padas": padas, "reference": " ".join(p.get("sa") or "" for p in padas_of(bundle))}


def compare(recs: list[dict]) -> tuple[int, int, int]:
    """(iguais, diferentes, ausentes no índice) entre a letra completa e a do app."""
    from vedic_pipeline.llm import chant

    same = diff = missing = 0
    for r in recs:
        a = app_lines_record(r)
        if a is None:
            missing += 1
        elif chant.lyric_lines(padas=a["padas"]) == chant.lyric_lines(padas=r["padas"]):
            same += 1
        else:
            diff += 1
    return same, diff, missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--structured-dir", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--source", choices=["structured", "app"], default="structured")
    ap.add_argument("--compare", action="store_true", help="só compara structured x app e sai")
    args = ap.parse_args(argv)
    recs = gita_records(args.structured_dir)
    if args.compare:
        sys.path.insert(0, str(REPO_ROOT))
        same, diff, missing = compare(recs)
        print(f"letra do app = letra completa: {same} | diferente (app trunca): {diff} | fora do índice: {missing}")
        return 0
    if args.source == "app":
        sys.path.insert(0, str(REPO_ROOT))
        mapped = [app_lines_record(r) for r in recs]
        skipped = sum(m is None for m in mapped)
        recs = [m for m in mapped if m is not None]
        if skipped:
            print(f"aviso: {skipped} versos fora do índice foram omitidos", file=sys.stderr)
    if not recs:
        print(f"nenhum verso em {args.structured_dir}/gita_chapter_*_sa.json", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(recs)} versos (licença {recs[0]['license']}) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
