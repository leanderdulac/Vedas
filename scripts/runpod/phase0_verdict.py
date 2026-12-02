"""Veredito go/no-go da fase 0 (teste de 1 h na RunPod), a partir do `batch_log.jsonl`.

GO só se, nos versos pedidos:
  - todos os versos terminaram e o worker rodou em CUDA;
  - mediana de s/tomada (sem a 1ª, que carrega os modelos) <= 20 s;
  - mediana do CER escolhido <= 0,28 (faixa do Mac: 0,04–0,28) e no máx. 1 verso com CER > 0,4.

    python scripts/runpod/phase0_verdict.py --log /workspace/vedas-out/phase0/batch_log.jsonl \
        --keys BG.12.13,BG.12.8,BG.15.15,BG.18.66,BG.13.15
Saída: 0 = GO, 10 = NO-GO.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

MAX_TAKE_S = 20.0
CER_MAC_LOW, CER_MAC_HIGH = 0.04, 0.28
CER_BAD = 0.4
MAX_BAD_VERSES = 1
# Referência no Mac (M-series, MPS/MLX): 30–40 s por tomada; BG 12.13 melhor-de-3 = CER 0,185.
MAC_REF = {"BG.12.13": 0.185}


def read_log(path: Path) -> list[dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def evaluate(entries: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    by_key: dict[str, dict[str, Any]] = {}
    for e in entries:  # a última entrada de cada verso vale
        if e.get("key") in keys:
            by_key[e["key"]] = e
    done = {k: e for k, e in by_key.items() if e.get("status") == "done"}
    secs = [s for e in entries if e.get("key") in keys for s in e.get("take_secs", [])]
    warm = secs[1:] if len(secs) > 1 else []
    cers = [e["chosen_cer"] for e in done.values() if isinstance(e.get("chosen_cer"), (int, float))]
    devices = {e.get("device") for e in done.values()}
    reasons: list[str] = []
    if len(done) < len(keys):
        reasons.append(f"só {len(done)}/{len(keys)} versos terminaram")
    if devices and devices != {"cuda"}:
        reasons.append(f"worker não rodou só em CUDA ({sorted(map(str, devices))})")
    if not warm:
        reasons.append("sem tomadas suficientes para medir s/tomada")
    med_take = statistics.median(warm) if warm else None
    if med_take is not None and med_take > MAX_TAKE_S:
        reasons.append(f"mediana {med_take:.1f}s/tomada > {MAX_TAKE_S:.0f}s")
    if not cers:
        reasons.append("sem CER (STT não rodou)")
    med_cer = statistics.median(cers) if cers else None
    if med_cer is not None and med_cer > CER_MAC_HIGH:
        reasons.append(f"CER mediano {med_cer:.3f} > {CER_MAC_HIGH} (faixa do Mac)")
    n_bad = sum(1 for c in cers if c > CER_BAD)
    if n_bad > MAX_BAD_VERSES:
        reasons.append(f"{n_bad} versos com CER > {CER_BAD}")
    return {
        "go": not reasons,
        "reasons": reasons,
        "done": len(done),
        "expected": len(keys),
        "first_take_s": secs[0] if secs else None,
        "median_take_s": med_take,
        "max_take_s": max(warm) if warm else None,
        "median_cer": med_cer,
        "cers": {k: e.get("chosen_cer") for k, e in done.items()},
        "cost_usd": entries[-1].get("cost_usd") if entries else None,
        "devices": sorted(map(str, devices)),
    }


def render(r: dict[str, Any]) -> str:
    def f(x: Any, fmt: str = "{:.1f}") -> str:
        return "n/d" if x is None else fmt.format(x)

    lines = [
        "=" * 60,
        f"FASE 0 — versos prontos: {r['done']}/{r['expected']} | device: {', '.join(r['devices']) or 'n/d'}",
        f"  s/tomada: 1ª (carrega modelos) {f(r['first_take_s'])}s | mediana {f(r['median_take_s'])}s"
        f" | máx. {f(r['max_take_s'])}s  (critério ≤ {MAX_TAKE_S:.0f}s; Mac 30–40s)",
        f"  CER escolhido: mediana {f(r['median_cer'], '{:.3f}')} (faixa do Mac {CER_MAC_LOW}–{CER_MAC_HIGH})",
    ]
    for k, c in r["cers"].items():
        ref = f"  [Mac {MAC_REF[k]}]" if k in MAC_REF else ""
        lines.append(f"    {k}: {f(c, '{:.3f}')}{ref}")
    lines.append(f"  custo estimado até aqui: US$ {f(r['cost_usd'], '{:.3f}')}")
    if r["go"]:
        lines += ["RESULTADO: GO — vale decidir o lote do Gītā com estes números.", "=" * 60]
    else:
        lines += ["RESULTADO: NO-GO — " + "; ".join(r["reasons"]), "  -> pare a pod (sync_back.sh antes) e fique no Mac.", "=" * 60]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--keys", required=True)
    args = ap.parse_args(argv)
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    try:
        entries = read_log(args.log)
    except OSError as exc:
        print(f"RESULTADO: NO-GO — sem log ({exc})")
        return 10
    result = evaluate(entries, keys)
    print(render(result))
    return 0 if result["go"] else 10


if __name__ == "__main__":
    sys.exit(main())
