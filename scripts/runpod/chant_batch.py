"""Lote de canto do Vedas (melhor de N) para a pod da RunPod — ou para um teste no Mac.

Gera o canto de uma lista de versos com a MESMA receita, o MESMO nome de cache e o MESMO
formato de metadados do app (`vedic_pipeline/llm/chant.py`): `<key>_chant_<digest>.mp3` +
`.json` (seed escolhida, CER, transcrição de cada tomada). Os arquivos copiados para
`data/audio/` do Mac tocam direto no app. Reusa `chant._run_take` (worker ACE-Step + Demucs +
tanpura) e `chant.transcribe`/`chant.cer` (STT do xAI).

Garantias:
- recusa fontes licenciadas/Vedabase/BBT (e qualquer licença que não seja aberta conhecida);
- retomável: verso já `final` é pulado; tomadas já feitas de um verso interrompido são reusadas;
- tetos duros: `--max-hours`, `--max-verses` (e `--max-usd`); `STOP` na pasta de saída para parar;
- regra de pausa: se >10% dos versos (mín. 10) saírem com CER > 0.4 depois do melhor de N, pausa;
- checkpoint a cada 50 versos (`batch_state.json` + `--checkpoint-cmd` opcional);
- custo estimado corrente: pod US$ 0,25/h + STT US$ 0,10/h de áudio. A XAI_API_KEY vem só do
  ambiente e nunca é gravada nem impressa.

Códigos de saída: 0 terminou · 2 erro de uso/preparo · 3 pausado pela regra de CER ·
4 teto atingido (horas/versos/US$/STOP) · 5 falhas seguidas · 6 não está em CUDA (--require-cuda).

    python scripts/runpod/chant_batch.py --verses data/runpod/gita_all.jsonl --out /workspace/vedas-out/gita \
        --device cuda --require-cuda --takes 3 --max-hours 14 --max-verses 700 --max-usd 4
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

EXIT_OK, EXIT_USAGE, EXIT_PAUSED, EXIT_CAP, EXIT_FAILURES, EXIT_NOT_CUDA = 0, 2, 3, 4, 5, 6

POD_USD_PER_HOUR = 0.25
STT_USD_PER_AUDIO_HOUR = 0.10
CER_BAD = 0.4
PAUSE_RATE = 0.10
PAUSE_MIN_SAMPLE = 10
CHECKPOINT_EVERY = 50
MAX_CONSECUTIVE_FAILURES = 3

# Licenças abertas aceitas (normalizadas). Todo o resto é recusado.
ALLOWED_LICENSES = frozenset(
    {
        "odbl", "cc0", "cc-by", "cc-by-4.0", "cc-by-sa", "cc-by-sa-4.0",
        "public-domain", "pd", "mit", "apache-2.0", "bsd-3-clause", "ofl",
    }
)  # fmt: skip
# Marcas que recusam o verso mesmo que a licença pareça aberta.
DENY_MARKERS = (
    "bbt", "vedabase", "bhaktivedanta", "permission-pending", "restricted",
    "proprietary", "all-rights", "noncommercial", "non-commercial", "-nc", "nc-",
)  # fmt: skip


class LicenseRefused(Exception):
    """A lista contém fonte licenciada/restrita: nada é gerado."""


def load_chant() -> Any:
    """`vedic_pipeline.llm.chant` sem rodar `vedic_pipeline/llm/__init__` (que puxa o RAG todo
    e não existe no venv do ACE-Step da pod)."""
    import importlib

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if "vedic_pipeline.llm" not in sys.modules:
        pkg = types.ModuleType("vedic_pipeline.llm")
        pkg.__path__ = [str(REPO_ROOT / "vedic_pipeline" / "llm")]
        sys.modules["vedic_pipeline.llm"] = pkg
    return importlib.import_module("vedic_pipeline.llm.chant")


chant = load_chant()


@dataclass
class Verse:
    key: str
    lines: list[str]
    reference: str
    title: str
    license: str
    source: str = ""


# ----------------------------------------------------------------- licença


def license_problem(rec: dict[str, Any]) -> str | None:
    """Motivo da recusa (ou None se o registro é de fonte aberta conhecida)."""
    if rec.get("restricted_source"):
        return f"restricted_source={rec['restricted_source']!r}"
    lic = str(rec.get("license") or "").strip().lower()
    blob = " ".join(
        str(rec.get(k) or "") for k in ("license", "source", "source_url", "license_note")
    ).lower()
    for marker in DENY_MARKERS:
        if marker in blob:
            return f"fonte/licença restrita ({marker!r} em {blob[:80]!r})"
    if lic not in ALLOWED_LICENSES:
        return f"licença {lic or '(vazia)'!r} não é uma licença aberta conhecida"
    return None


def check_input_path(path: Path) -> None:
    parts = [p.lower() for p in path.resolve().parts]
    if any("vedabase" in p or p == "raw" for p in parts):
        raise LicenseRefused(f"{path}: caminho de dados brutos/Vedabase não pode ir para a pod")


def load_verses(path: Path, keys: list[str] | None = None) -> list[Verse]:
    check_input_path(path)
    verses: list[Verse] = []
    refused: list[str] = []
    want = set(keys) if keys else None
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        rec = json.loads(raw)
        problem = license_problem(rec)
        if problem:  # confere TODA a lista (mesmo versos filtrados por --keys)
            refused.append(f"linha {n} ({rec.get('key')}): {problem}")
            continue
        key = str(rec.get("key") or "").strip()
        if not key:
            raise ValueError(f"linha {n}: sem 'key'")
        if want is not None and key not in want:
            continue
        lines = chant.lyric_lines(padas=rec.get("padas")) or chant.lyric_lines(
            text=str(rec.get("text") or "")
        )
        if not lines:
            raise ValueError(f"{key}: verso sem linhas para cantar")
        reference = str(rec.get("reference") or " ".join(rec.get("padas") or []))
        verses.append(
            Verse(
                key=key,
                lines=lines,
                reference=reference,
                title=str(rec.get("title") or key),
                license=str(rec.get("license")),
                source=str(rec.get("source") or ""),
            )
        )
    if refused:
        shown = "\n  ".join(refused[:5])
        raise LicenseRefused(
            f"{len(refused)} registro(s) recusado(s) — só fontes abertas vão para a pod:\n  {shown}"
        )
    if want is not None:
        missing = sorted(want - {v.key for v in verses})
        if missing:
            raise ValueError(f"versos não encontrados na lista: {', '.join(missing)}")
        order = {k: i for i, k in enumerate(keys or [])}
        verses.sort(key=lambda v: order.get(v.key, 1 << 30))
    seen: set[str] = set()
    dup = [v.key for v in verses if v.key in seen or seen.add(v.key)]  # type: ignore[func-returns-value]
    if dup:
        raise ValueError(f"chaves duplicadas: {', '.join(dup[:5])}")
    return verses


# ---------------------------------------------------------------- utilidades


def audio_seconds(path: str | Path) -> float:
    """Duração do áudio (para o custo do STT): ffprobe; senão ~64 kbps (8000 B/s)."""
    if shutil.which("ffprobe"):
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "csv=p=0", str(path)],
                capture_output=True, text=True, timeout=30, check=True,
            ).stdout.strip()  # fmt: skip
            return max(0.0, float(out))
        except (subprocess.SubprocessError, ValueError, OSError):
            pass
    try:
        return Path(path).stat().st_size / 8000.0
    except OSError:
        return 0.0


def estimate_cost(
    pod_seconds: float, stt_audio_seconds: float, *, pod_rate: float, stt_rate: float
) -> dict[str, float]:
    pod = pod_seconds / 3600.0 * pod_rate
    stt = stt_audio_seconds / 3600.0 * stt_rate
    return {"pod_usd": round(pod, 4), "stt_usd": round(stt, 4), "total_usd": round(pod + stt, 4)}


def is_done(dest: Path) -> bool:
    meta = chant.chant_meta(dest)
    return (
        meta.get("status") == "final"
        and dest.exists()
        and dest.stat().st_size > 1000
        and bool(meta.get("takes"))
    )


def pause_check(
    cers: dict[str, float], *, bad: float, rate: float, min_sample: int
) -> tuple[bool, str]:
    """Regra de pausa: >`rate` dos versos pontuados com CER escolhida > `bad` (mín. amostra)."""
    scored = len(cers)
    if scored < min_sample:
        return False, ""
    n_bad = sum(1 for c in cers.values() if c > bad)
    if n_bad / scored > rate:
        return True, f"{n_bad}/{scored} versos com CER > {bad} (limite {rate:.0%})"
    return False, ""


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- um verso

LAST_REPLY: dict[str, Any] = {}


def install_reply_capture() -> None:
    """Guarda a última resposta do worker (timings, device) sem mexer no app."""
    orig = chant._WORKER.request

    def request(payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        reply = orig(payload, timeout)
        LAST_REPLY.clear()
        LAST_REPLY.update(reply)
        return reply

    chant._WORKER.request = request


def _sidecar(tdir: Path, seed: int) -> Path:
    return tdir / f"s{seed}.take.json"


def _load_take(tdir: Path, seed: int) -> dict[str, Any] | None:
    try:
        t = json.loads(_sidecar(tdir, seed).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if Path(t.get("mp3", "")).exists() and Path(t.get("vocal", "")).exists():
        return t
    return None


@dataclass
class VerseResult:
    key: str
    status: str  # done | failed
    chosen_seed: int | None = None
    chosen_cer: float | None = None
    take_secs: list[float] = field(default_factory=list)
    take_cers: dict[int, float | None] = field(default_factory=dict)
    timings: list[dict[str, Any]] = field(default_factory=list)
    device: str | None = None
    stt_audio_s: float = 0.0
    stt_error: str | None = None
    wall_s: float = 0.0
    error: str | None = None


def process_verse(
    verse: Verse,
    *,
    takes: int,
    use_stt: bool,
    log: Callable[[str], None],
    clock: Callable[[], float] = time.monotonic,
) -> VerseResult:
    """Melhor de N de um verso; instala MP3 + JSON no formato do app."""
    t0 = clock()
    dest = chant.cache_path(verse.key, verse.lines)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tdir = chant._takes_dir(dest)
    tdir.mkdir(parents=True, exist_ok=True)
    res = VerseResult(key=verse.key, status="failed")
    got: list[dict[str, Any]] = []
    for seed in chant.take_seeds(takes):
        take = _load_take(tdir, seed)
        if take is None:
            LAST_REPLY.clear()
            try:
                take = chant._run_take(verse.key, verse.lines, seed, dest, verse.title)
            except Exception as exc:  # noqa: BLE001
                log(f"  tomada seed={seed} de {verse.key} falhou: {type(exc).__name__}: {exc}")
                res.error = f"{type(exc).__name__}: {exc}"[:300]
                continue
            take["timings"] = dict(LAST_REPLY.get("timings") or {})
            take["device"] = LAST_REPLY.get("device")
            _atomic_json(_sidecar(tdir, seed), take)
        got.append(take)
        res.take_secs.append(float(take.get("secs") or 0.0))
        res.timings.append({"seed": seed, **(take.get("timings") or {})})
        res.device = take.get("device") or res.device
    if len(got) < takes:  # melhor de N só vale com as N tomadas; as feitas ficam para a retomada
        res.error = res.error or "tomadas incompletas"
        res.error = f"{len(got)}/{takes} tomadas ({res.error})"
        res.wall_s = clock() - t0
        return res

    chosen = got[0]
    if use_stt:
        try:
            for t in got:
                if t.get("cer") is None:
                    t["transcript"] = chant.transcribe(t["vocal"])
                    t["cer"] = chant.cer(verse.reference, t["transcript"], verse.lines)
                    res.stt_audio_s += audio_seconds(t["vocal"])
                    _atomic_json(_sidecar(tdir, t["seed"]), t)
            chosen = min(got, key=lambda t: (t["cer"], got.index(t)))
        except Exception as exc:  # noqa: BLE001
            res.stt_error = f"{type(exc).__name__}: {exc}"[:200]
            log(f"  STT falhou para {verse.key} ({res.stt_error}); fica a primeira tomada")
            chosen = got[0]
    for t in got:
        res.take_cers[t["seed"]] = t.get("cer")

    if Path(chosen["mp3"]).resolve() != dest.resolve():
        chant._install(chosen["mp3"], dest)
    scored = use_stt and res.stt_error is None
    meta = {
        "key": verse.key,
        "status": "final",
        "n_takes": takes,
        "chosen_seed": chosen["seed"],
        "chosen_cer": chosen.get("cer") if scored else None,
        "takes": [{k: t.get(k) for k in ("seed", "cer", "transcript", "secs")} for t in got],
        "recipe_version": chant.RECIPE["version"],
        "stt_error": res.stt_error,
        "origin": {"tool": "scripts/runpod/chant_batch.py", "device": res.device},
    }
    chant._write_meta(dest, meta)
    shutil.rmtree(tdir, ignore_errors=True)
    res.status = "done"
    res.chosen_seed = chosen["seed"]
    res.chosen_cer = meta["chosen_cer"]
    res.wall_s = clock() - t0
    return res


# ------------------------------------------------------------------- lote


@dataclass
class BatchConfig:
    out_dir: Path
    takes: int = 3
    use_stt: bool = True
    max_hours: float | None = None
    max_verses: int | None = None
    max_usd: float | None = None
    checkpoint_every: int = CHECKPOINT_EVERY
    checkpoint_cmd: str | None = None
    pod_rate: float = POD_USD_PER_HOUR
    stt_rate: float = STT_USD_PER_AUDIO_HOUR
    cer_bad: float = CER_BAD
    pause_rate: float = PAUSE_RATE
    pause_min: int = PAUSE_MIN_SAMPLE
    ignore_pause: bool = False
    require_cuda: bool = False
    max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES


@dataclass
class BatchOutcome:
    exit_code: int
    reason: str
    processed: int
    skipped: int
    failed: int
    remaining: int
    cost: dict[str, float]


def _read_state(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_batch(
    verses: list[Verse],
    cfg: BatchConfig,
    *,
    log: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
    should_stop: Callable[[], bool] = lambda: False,
) -> BatchOutcome:
    out = cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    state_path, log_path = out / "batch_state.json", out / "batch_log.jsonl"
    prior = _read_state(state_path).get("cumulative", {})
    prior_pod_s = float(prior.get("pod_seconds", 0.0))
    prior_stt_s = float(prior.get("stt_audio_seconds", 0.0))
    t0 = clock()
    stt_s = 0.0
    processed = skipped = failed = consecutive = 0
    cers: dict[str, float] = {}
    todo: list[Verse] = []
    for v in verses:
        dest = chant.cache_path(v.key, v.lines)
        if is_done(dest):
            skipped += 1
            c = chant.chant_meta(dest).get("chosen_cer")
            if isinstance(c, (int, float)):
                cers[v.key] = float(c)
        else:
            todo.append(v)
    log(f"{len(verses)} versos na lista: {skipped} já prontos, {len(todo)} a gerar")

    def cost() -> dict[str, float]:
        return estimate_cost(
            prior_pod_s + (clock() - t0), prior_stt_s + stt_s,
            pod_rate=cfg.pod_rate, stt_rate=cfg.stt_rate,
        )  # fmt: skip

    def write_state(reason: str, paused: bool = False) -> None:
        _atomic_json(
            state_path,
            {
                "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "recipe_version": chant.RECIPE["version"],
                "takes": cfg.takes,
                "verses_in_list": len(verses),
                "done_total": skipped + processed,
                "failed_this_run": failed,
                "paused": paused,
                "reason": reason,
                "cumulative": {
                    "pod_seconds": round(prior_pod_s + (clock() - t0), 1),
                    "stt_audio_seconds": round(prior_stt_s + stt_s, 1),
                },
                "cost_usd": cost(),
                "scored_verses": len(cers),
                "bad_cer_verses": sum(1 for c in cers.values() if c > cfg.cer_bad),
            },
        )

    def finish(code: int, reason: str, remaining: int, paused: bool = False) -> BatchOutcome:
        write_state(reason, paused)
        c = cost()
        log(f"FIM: {reason} | feitos {processed}, pulados {skipped}, falhos {failed}, "
            f"restam {remaining} | custo≈US$ {c['total_usd']:.3f} "
            f"(pod {c['pod_usd']:.3f} + STT {c['stt_usd']:.3f})")  # fmt: skip
        return BatchOutcome(code, reason, processed, skipped, failed, remaining, c)

    # a regra de pausa também vale para o que já estava pronto (retomada)
    if not cfg.ignore_pause:
        stop_now, why = pause_check(
            cers, bad=cfg.cer_bad, rate=cfg.pause_rate, min_sample=cfg.pause_min
        )
        if stop_now:
            return finish(EXIT_PAUSED, f"PAUSADO: {why} (use --ignore-pause para seguir)", len(todo), True)

    verse_walls: list[float] = []
    for idx, v in enumerate(todo):
        remaining = len(todo) - idx
        if should_stop() or (out / "STOP").exists():
            return finish(EXIT_CAP, "parado por pedido (STOP/Ctrl-C)", remaining)
        if cfg.max_verses is not None and processed >= cfg.max_verses:
            return finish(EXIT_CAP, f"teto --max-verses={cfg.max_verses}", remaining)
        avg = sum(verse_walls) / len(verse_walls) if verse_walls else 0.0
        if cfg.max_hours is not None and (clock() - t0) + avg > cfg.max_hours * 3600:
            return finish(EXIT_CAP, f"teto --max-hours={cfg.max_hours}", remaining)
        if cfg.max_usd is not None:
            nxt = estimate_cost(avg, 0, pod_rate=cfg.pod_rate, stt_rate=cfg.stt_rate)["total_usd"]
            if cost()["total_usd"] + nxt > cfg.max_usd:
                return finish(EXIT_CAP, f"teto --max-usd={cfg.max_usd}", remaining)

        res = process_verse(v, takes=cfg.takes, use_stt=cfg.use_stt, log=log, clock=clock)
        stt_s += res.stt_audio_s
        verse_walls.append(res.wall_s)
        c = cost()
        entry = {
            "key": v.key, "status": res.status, "chosen_seed": res.chosen_seed,
            "chosen_cer": res.chosen_cer, "take_secs": res.take_secs,
            "take_cers": {str(k): x for k, x in res.take_cers.items()},
            "timings": res.timings, "device": res.device, "verse_wall_s": round(res.wall_s, 1),
            "stt_audio_s": round(res.stt_audio_s, 1), "stt_error": res.stt_error,
            "error": res.error, "cost_usd": c["total_usd"], "t": time.strftime("%H:%M:%S"),
        }  # fmt: skip
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

        if res.status == "done":
            processed += 1
            consecutive = 0
            if isinstance(res.chosen_cer, (int, float)):
                cers[v.key] = float(res.chosen_cer)
            marker = out / ".first_take_ok"
            if res.device and not marker.exists():
                _atomic_json(marker, {"device": res.device, "secs": res.take_secs[:1]})
            secs = "/".join(f"{s:.0f}s" for s in res.take_secs)
            cer_txt = "n/d" if res.chosen_cer is None else f"{res.chosen_cer:.3f}"
            eta_h = (len(todo) - idx - 1) * (sum(verse_walls) / len(verse_walls)) / 3600
            log(f"[{skipped + processed}/{len(verses)}] {v.key} CER={cer_txt} seed={res.chosen_seed} "
                f"tomadas={secs} verso={res.wall_s:.0f}s | custo≈US$ {c['total_usd']:.3f} "
                f"(pod {c['pod_usd']:.3f}+STT {c['stt_usd']:.3f}) | resta≈{eta_h:.2f}h")  # fmt: skip
            if cfg.require_cuda and res.device != "cuda":
                return finish(EXIT_NOT_CUDA, f"worker rodou em {res.device!r}, não em cuda", remaining - 1)
            if cfg.checkpoint_every and processed % cfg.checkpoint_every == 0:
                write_state(f"checkpoint {processed}")
                log(f"== checkpoint: {processed} versos nesta rodada ==")
                if cfg.checkpoint_cmd:
                    rc = subprocess.run(cfg.checkpoint_cmd, shell=True, check=False).returncode  # noqa: S602
                    if rc:
                        log(f"   (checkpoint-cmd saiu com {rc}; segue)")
            if not cfg.ignore_pause:
                stop_now, why = pause_check(
                    cers, bad=cfg.cer_bad, rate=cfg.pause_rate, min_sample=cfg.pause_min
                )
                if stop_now:
                    return finish(EXIT_PAUSED, f"PAUSADO: {why}", remaining - 1, True)
        else:
            failed += 1
            consecutive += 1
            log(f"[falhou] {v.key}: {res.error}")
            if consecutive >= cfg.max_consecutive_failures:
                return finish(EXIT_FAILURES, f"{consecutive} versos seguidos falharam", remaining - 1)

    return finish(EXIT_OK, "lista concluída", 0)


# -------------------------------------------------------------- preparo/CLI


def preflight_device(device: str, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Pergunta ao python do ACE-Step o que o torch enxerga (falha cedo e com clareza)."""
    py = chant.acestep_python()
    if py is None or not py.exists():
        raise SystemExit(f"python do ACE-Step ausente ({py}); rode scripts/runpod/bootstrap.sh")
    code = (
        "import json,torch;d={'torch':torch.__version__,'cuda_build':torch.version.cuda,"
        "'cuda':torch.cuda.is_available(),"
        "'mps':bool(getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())};"
        "d['gpu']=torch.cuda.get_device_name(0) if d['cuda'] else None;print(json.dumps(d))"
    )
    out = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=120, check=False)
    if out.returncode:
        raise SystemExit(f"torch não importa no venv do ACE-Step:\n{out.stderr[-600:]}")
    info = json.loads(out.stdout.strip().splitlines()[-1])
    log(f"torch {info['torch']} (CUDA build {info['cuda_build']}) cuda={info['cuda']} "
        f"mps={info['mps']} gpu={info['gpu']}")  # fmt: skip
    if device == "cuda" and not info["cuda"]:
        raise SystemExit("--device cuda, mas torch.cuda.is_available() é falso: ver docs/RUNPOD.md (fallback cu130)")
    if device == "mps" and not info["mps"]:
        raise SystemExit("--device mps, mas o MPS não está disponível")
    return info


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--verses", type=Path, required=True, help="JSONL (export_verses.py)")
    ap.add_argument("--out", type=Path, required=True, help="pasta de saída (estilo data/audio)")
    ap.add_argument("--keys", help="só estas chaves, separadas por vírgula (ex.: BG.12.13,BG.2.47)")
    ap.add_argument("--takes", type=int, default=3, help="tomadas por verso (1–6; padrão 3)")
    ap.add_argument("--max-hours", type=float, help="teto de horas desta rodada")
    ap.add_argument("--max-verses", type=int, help="teto de versos gerados nesta rodada")
    ap.add_argument("--max-usd", type=float, help="teto do custo estimado acumulado")
    ap.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    ap.add_argument("--checkpoint-cmd", help="comando shell a cada checkpoint (ex.: rsync/tar)")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--require-cuda", action="store_true", help="aborta se não rodar em CUDA")
    ap.add_argument("--acestep-dir", type=Path, help="checkout do ACE-Step (padrão: $VEDIC_ACESTEP_DIR)")
    ap.add_argument("--no-stt", action="store_true", help="sem STT/CER (usa a 1ª tomada)")
    ap.add_argument("--ignore-pause", action="store_true", help="ignora a regra de pausa por CER")
    ap.add_argument("--pod-usd-per-hour", type=float, default=POD_USD_PER_HOUR)
    ap.add_argument("--stt-usd-per-audio-hour", type=float, default=STT_USD_PER_AUDIO_HOUR)
    ap.add_argument("--plan", action="store_true", help="só mostra o plano e a estimativa")
    ap.add_argument("--est-take-s", type=float, default=20.0, help="s/tomada para a estimativa do --plan")
    ap.add_argument("--skip-preflight", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 1 <= args.takes <= 6:
        print("--takes deve estar entre 1 e 6", file=sys.stderr)
        return EXIT_USAGE
    out_dir = args.out.resolve()
    verses_path = args.verses.resolve()
    os.chdir(REPO_ROOT)
    try:
        keys = [k.strip() for k in args.keys.split(",") if k.strip()] if args.keys else None
        verses = load_verses(verses_path, keys)
    except LicenseRefused as exc:
        print(f"RECUSADO: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (ValueError, OSError) as exc:
        print(f"lista de versos inválida: {exc}", file=sys.stderr)
        return EXIT_USAGE

    os.environ["VEDIC_CHANT_TAKES"] = str(args.takes)  # mesma chave de cache do app
    if args.acestep_dir:
        os.environ["VEDIC_ACESTEP_DIR"] = str(args.acestep_dir.expanduser())
    os.environ["VEDIC_CHANT_DEVICE"] = args.device
    chant.AUDIO_DIR = out_dir

    if args.plan:
        todo = [v for v in verses if not is_done(chant.cache_path(v.key, v.lines))]
        secs = len(todo) * args.takes * args.est_take_s
        audio_h = len(todo) * args.takes * 30 / 3600  # ~30 s de voz por tomada
        c = estimate_cost(secs, audio_h * 3600, pod_rate=args.pod_usd_per_hour,
                          stt_rate=args.stt_usd_per_audio_hour)  # fmt: skip
        print(f"{len(verses)} versos, {len(todo)} a gerar × {args.takes} tomadas × {args.est_take_s:.0f}s"
              f" ≈ {secs / 3600:.1f} h; custo≈US$ {c['total_usd']:.2f}")  # fmt: skip
        return EXIT_OK

    use_stt = not args.no_stt
    if use_stt and not os.environ.get("XAI_API_KEY"):
        print("XAI_API_KEY ausente no ambiente (só por env, nunca em arquivo). "
              "Exporte-a ou use --no-stt.", file=sys.stderr)  # fmt: skip
        return EXIT_USAGE
    missing = chant.missing_requirements()
    if missing:
        print("faltam peças do canto: " + "; ".join(missing) + "\nrode scripts/runpod/bootstrap.sh (pod) "
              "ou scripts/setup_chant.sh (Mac)", file=sys.stderr)  # fmt: skip
        return EXIT_USAGE
    if not args.skip_preflight:
        try:
            preflight_device(args.device if args.device != "auto" else ("cuda" if args.require_cuda else "auto"))
        except SystemExit as exc:
            print(exc, file=sys.stderr)
            return EXIT_USAGE

    stop = {"flag": False}

    def on_signal(signum: int, _frame: Any) -> None:
        if stop["flag"]:
            raise KeyboardInterrupt
        stop["flag"] = True
        print("\nsinal recebido: termino o verso atual e paro (de novo = parar já)", flush=True)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    install_reply_capture()

    cfg = BatchConfig(
        out_dir=out_dir, takes=args.takes, use_stt=use_stt, max_hours=args.max_hours,
        max_verses=args.max_verses, max_usd=args.max_usd,
        checkpoint_every=args.checkpoint_every, checkpoint_cmd=args.checkpoint_cmd,
        pod_rate=args.pod_usd_per_hour, stt_rate=args.stt_usd_per_audio_hour,
        ignore_pause=args.ignore_pause, require_cuda=args.require_cuda,
    )  # fmt: skip
    try:
        outcome = run_batch(verses, cfg, log=lambda m: print(m, flush=True),
                            should_stop=lambda: stop["flag"])  # fmt: skip
    finally:
        chant.shutdown_worker()
    return outcome.exit_code


if __name__ == "__main__":
    sys.exit(main())
