"""Lote de canto da RunPod (scripts/runpod/chant_batch.py): licença, retomada, tetos, pausa."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from vedic_pipeline.llm import chant

_SPEC = importlib.util.spec_from_file_location(
    "chant_batch", Path(__file__).resolve().parents[1] / "scripts" / "runpod" / "chant_batch.py"
)
cb = importlib.util.module_from_spec(_SPEC)
sys.modules["chant_batch"] = cb  # @dataclass precisa do módulo registrado
_SPEC.loader.exec_module(cb)

GOOD = "अद्वेष्टा सर्वभूतानां मैत्रः करुण एव च"
BAD = "क"


def rec(key: str, **kw) -> dict:
    base = {
        "key": key,
        "title": key,
        "padas": [f"{GOOD}", "निर्ममो निरहङ्कारः"],
        "reference": GOOD,
        "license": "odbl",
        "source": "DharmicData",
        "source_url": "https://github.com/bhavykhatri/DharmicData",
    }
    base.update(kw)
    return base


def write_list(path: Path, recs: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    return path


class Env:
    """Mocks do worker/STT: cada tomada leva 30 s no relógio falso e grava arquivos pequenos."""

    def __init__(self, monkeypatch, tmp_path: Path):
        self.t = 0.0
        self.calls: list[tuple[str, int]] = []
        self.stt_calls = 0
        self.transcripts: dict[tuple[str, int], str] = {}  # (key, seed) -> transcrição
        self.fail: set[tuple[str, int]] = set()
        self.current_key = ""
        self.device = "cuda"
        monkeypatch.setattr(chant, "AUDIO_DIR", tmp_path / "audio")
        monkeypatch.setenv("VEDIC_CHANT_TAKES", "3")
        monkeypatch.setattr(chant, "_run_take", self.run_take)
        monkeypatch.setattr(chant, "transcribe", self.transcribe)
        monkeypatch.setattr(cb, "audio_seconds", lambda _p: 30.0)

    def clock(self) -> float:
        return self.t

    def run_take(self, key, lines, seed, dest, title):
        self.calls.append((key, seed))
        if (key, seed) in self.fail:
            raise RuntimeError("worker caiu")
        self.t += 30.0
        tdir = chant._takes_dir(dest)
        tdir.mkdir(parents=True, exist_ok=True)
        mp3, vocal = tdir / f"s{seed}.mp3", tdir / f"s{seed}_vocal.mp3"
        mp3.write_bytes(f"MP3-{key}-{seed}".encode() * 200)
        vocal.write_bytes(f"{key}|{seed}".encode() * 200)
        cb.LAST_REPLY.update({"timings": {"acestep_s": 20.0}, "device": self.device})
        return {"seed": seed, "mp3": str(mp3), "vocal": str(vocal), "secs": 30.0}

    def transcribe(self, vocal):
        self.stt_calls += 1
        key, seed = Path(vocal).read_bytes()[: len(Path(vocal).read_bytes()) // 200].decode().split("|")
        return self.transcripts.get((key, int(seed)), BAD)


@pytest.fixture
def env(monkeypatch, tmp_path):
    cb.LAST_REPLY.clear()
    return Env(monkeypatch, tmp_path)


def run(env, tmp_path, recs, **kw):
    lst = write_list(tmp_path / "v.jsonl", recs)
    verses = cb.load_verses(lst)
    cfg = cb.BatchConfig(out_dir=tmp_path / "audio", **kw)
    logs: list[str] = []
    out = cb.run_batch(verses, cfg, log=logs.append, clock=env.clock)
    return out, verses, logs


# ------------------------------------------------------------------ licença


@pytest.mark.parametrize(
    "bad",
    [
        {"license": "bbt-permission-pending"},
        {"restricted_source": "vedabase-sb-ptbr"},
        {"source_url": "https://vedabase.io/pt-br/library/sb/1/2/6/"},
        {"license": "cc-by-nc"},
        {"license": ""},
        {"license": "proprietary"},
    ],
)
def test_refuses_licensed_sources(tmp_path, bad):
    lst = write_list(tmp_path / "v.jsonl", [rec("BG.1.1"), rec("SB.1.2.6", **bad)])
    with pytest.raises(cb.LicenseRefused):
        cb.load_verses(lst)


def test_refusal_checks_whole_list_even_when_keys_filter(tmp_path):
    lst = write_list(tmp_path / "v.jsonl", [rec("BG.1.1"), rec("SB.1.2.6", license="bbt")])
    with pytest.raises(cb.LicenseRefused):
        cb.load_verses(lst, ["BG.1.1"])


def test_refuses_raw_or_vedabase_paths(tmp_path):
    d = tmp_path / "data" / "raw" / "vedabase_sb_ptbr"
    d.mkdir(parents=True)
    lst = write_list(d / "v.jsonl", [rec("BG.1.1")])
    with pytest.raises(cb.LicenseRefused):
        cb.load_verses(lst)


def test_open_licenses_pass_and_keys_filter_orders(tmp_path):
    lst = write_list(
        tmp_path / "v.jsonl",
        [rec("BG.1.1"), rec("BG.2.2", license="CC-BY-SA"), rec("BG.3.3", license="cc0")],
    )
    verses = cb.load_verses(lst, ["BG.3.3", "BG.1.1"])
    assert [v.key for v in verses] == ["BG.3.3", "BG.1.1"]
    with pytest.raises(ValueError, match="não encontrados"):
        cb.load_verses(lst, ["BG.9.9"])


# ---------------------------------------------------- melhor de 3, formato do app


def test_best_of_3_and_app_cache_format(env, tmp_path):
    env.transcripts[("BG.12.13", 33)] = BAD
    env.transcripts[("BG.12.13", 44)] = GOOD  # melhor
    env.transcripts[("BG.12.13", 77)] = GOOD[:10]
    out, verses, _ = run(env, tmp_path, [rec("BG.12.13")])
    assert out.exit_code == cb.EXIT_OK and out.processed == 1
    dest = chant.cache_path("BG.12.13", verses[0].lines)  # mesmo nome do app
    assert dest.exists() and dest.name.startswith("BG.12.13_chant_")
    meta = chant.chant_meta(dest)
    assert meta["status"] == "final" and meta["n_takes"] == 3
    assert meta["chosen_seed"] == 44 and meta["chosen_cer"] == 0.0
    assert [t["seed"] for t in meta["takes"]] == [33, 44, 77]
    assert all({"seed", "cer", "transcript", "secs"} <= set(t) for t in meta["takes"])
    assert meta["recipe_version"] == chant.RECIPE["version"]
    assert dest.read_bytes().startswith(b"MP3-BG.12.13-44")  # instalou a tomada escolhida
    assert not chant._takes_dir(dest).exists()  # temporários limpos
    assert chant.get_cached_chant("BG.12.13", verses[0].lines) == dest  # o app enxerga


def test_log_and_first_take_marker(env, tmp_path):
    out, _, _ = run(env, tmp_path, [rec("BG.1.1")])
    line = json.loads((tmp_path / "audio" / "batch_log.jsonl").read_text().splitlines()[0])
    assert line["take_secs"] == [30.0, 30.0, 30.0] and line["device"] == "cuda"
    assert line["timings"][0]["acestep_s"] == 20.0 and line["cost_usd"] > 0
    assert json.loads((tmp_path / "audio" / ".first_take_ok").read_text())["device"] == "cuda"


# ------------------------------------------------------------------ retomada


def test_resume_skips_done_verses(env, tmp_path):
    recs = [rec("BG.1.1"), rec("BG.1.2")]
    run(env, tmp_path, recs)
    n = len(env.calls)
    out, _, _ = run(env, tmp_path, recs)
    assert len(env.calls) == n and out.skipped == 2 and out.processed == 0
    assert out.exit_code == cb.EXIT_OK


def test_interrupted_verse_reuses_finished_takes(env, tmp_path):
    env.fail.add(("BG.1.1", 77))
    out, _, _ = run(env, tmp_path, [rec("BG.1.1")])
    assert out.failed == 1 and out.processed == 0  # 2/3 tomadas: não vira final
    first = list(env.calls)
    env.fail.clear()
    out, verses, _ = run(env, tmp_path, [rec("BG.1.1")])
    assert out.processed == 1
    assert env.calls[len(first) :] == [("BG.1.1", 77)]  # só a tomada que faltava
    assert chant.chant_meta(chant.cache_path("BG.1.1", verses[0].lines))["status"] == "final"


# -------------------------------------------------------------------- tetos


def test_max_verses_cap(env, tmp_path):
    out, _, _ = run(env, tmp_path, [rec(f"BG.1.{i}") for i in range(1, 6)], max_verses=2)
    assert out.exit_code == cb.EXIT_CAP and out.processed == 2 and out.remaining == 3
    assert "max-verses" in out.reason


def test_max_hours_cap_uses_projected_verse_time(env, tmp_path):
    # cada verso = 3 tomadas × 30 s = 90 s; teto 0,06 h = 216 s -> 2 versos (180 s), o 3º estouraria
    out, _, _ = run(
        env, tmp_path, [rec(f"BG.1.{i}") for i in range(1, 6)], max_hours=0.06
    )
    assert out.exit_code == cb.EXIT_CAP and out.processed == 2 and "max-hours" in out.reason


def test_max_usd_cap(env, tmp_path):
    out, _, _ = run(
        env, tmp_path, [rec(f"BG.1.{i}") for i in range(1, 6)], max_usd=0.02, pod_rate=3600.0 / 90 * 0.01
    )
    assert out.exit_code == cb.EXIT_CAP and "max-usd" in out.reason
    assert out.processed < 5 and out.cost["total_usd"] <= 0.03


def test_stop_file(env, tmp_path):
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "STOP").write_text("")
    out, _, _ = run(env, tmp_path, [rec("BG.1.1")])
    assert out.exit_code == cb.EXIT_CAP and env.calls == []


def test_cost_estimate_formula():
    c = cb.estimate_cost(3600, 3600, pod_rate=0.25, stt_rate=0.10)
    assert c == {"pod_usd": 0.25, "stt_usd": 0.1, "total_usd": 0.35}


# ----------------------------------------------------------- regra de pausa


def bad_all(env, n, bad_from=0):
    keys = [f"BG.2.{i}" for i in range(1, n + 1)]
    for i, k in enumerate(keys):
        for seed in (33, 44, 77):
            env.transcripts[(k, seed)] = GOOD if i < bad_from else BAD
    return [rec(k) for k in keys]


def test_pause_rule_triggers_over_10_percent(env, tmp_path):
    recs = bad_all(env, 12, bad_from=0)  # todos ruins
    out, _, _ = run(env, tmp_path, recs)
    assert out.exit_code == cb.EXIT_PAUSED and out.processed == 10  # amostra mínima = 10
    assert json.loads((tmp_path / "audio" / "batch_state.json").read_text())["paused"] is True


def test_pause_rule_allows_exactly_10_percent(env, tmp_path):
    keys = [f"BG.2.{i}" for i in range(1, 21)]
    for i, k in enumerate(keys):
        for seed in (33, 44, 77):
            env.transcripts[(k, seed)] = BAD if i in (10, 19) else GOOD  # 2 de 20 = 10% (regra corrente: >10%)
    out, _, _ = run(env, tmp_path, [rec(k) for k in keys])
    assert out.exit_code == cb.EXIT_OK and out.processed == 20


def test_pause_needs_min_sample_and_can_be_ignored(env, tmp_path):
    out, _, _ = run(env, tmp_path, bad_all(env, 5))  # 5 ruins < amostra mínima
    assert out.exit_code == cb.EXIT_OK
    out, _, _ = run(env, tmp_path, bad_all(env, 12), ignore_pause=True)
    assert out.exit_code == cb.EXIT_OK


def test_pause_persists_on_resume_until_ignored(env, tmp_path):
    recs = bad_all(env, 12)
    run(env, tmp_path, recs)
    out, _, _ = run(env, tmp_path, recs)  # retoma: os 10 prontos ainda pesam
    assert out.exit_code == cb.EXIT_PAUSED and out.processed == 0
    out, _, _ = run(env, tmp_path, recs, ignore_pause=True)
    assert out.exit_code == cb.EXIT_OK and out.processed == 2


def test_pause_check_unit():
    assert cb.pause_check({}, bad=0.4, rate=0.1, min_sample=10) == (False, "")
    cers = {str(i): 0.1 for i in range(9)} | {"x": 0.9}  # 1/10 = 10%: ainda ok
    assert cb.pause_check(cers, bad=0.4, rate=0.1, min_sample=10)[0] is False
    cers["y"] = 0.8  # 2/11 > 10%
    assert cb.pause_check(cers, bad=0.4, rate=0.1, min_sample=10)[0] is True


# ------------------------------------------------- checkpoint, falhas, CUDA


def test_checkpoint_every_n(env, tmp_path):
    marker = tmp_path / "ck.txt"
    out, _, logs = run(
        env,
        tmp_path,
        [rec(f"BG.1.{i}") for i in range(1, 6)],
        checkpoint_every=2,
        checkpoint_cmd=f"echo x >> {marker}",
    )
    assert out.processed == 5 and marker.read_text().count("x") == 2  # após o 2º e o 4º
    assert sum("checkpoint" in m for m in logs) == 2
    st = json.loads((tmp_path / "audio" / "batch_state.json").read_text())
    assert st["done_total"] == 5 and st["cumulative"]["pod_seconds"] > 0


def test_consecutive_failures_abort(env, tmp_path):
    recs = [rec(f"BG.1.{i}") for i in range(1, 8)]
    for r in recs:
        env.fail.add((r["key"], 33))
    out, _, _ = run(env, tmp_path, recs)
    assert out.exit_code == cb.EXIT_FAILURES and out.failed == 3


def test_require_cuda_aborts_on_other_device(env, tmp_path):
    env.device = "mps"
    out, _, _ = run(env, tmp_path, [rec("BG.1.1"), rec("BG.1.2")], require_cuda=True)
    assert out.exit_code == cb.EXIT_NOT_CUDA and out.processed == 1


def test_stt_error_keeps_first_take(env, tmp_path, monkeypatch):
    def boom(_p):
        raise RuntimeError("401")

    monkeypatch.setattr(chant, "transcribe", boom)
    out, verses, _ = run(env, tmp_path, [rec("BG.1.1")])
    meta = chant.chant_meta(chant.cache_path("BG.1.1", verses[0].lines))
    assert out.processed == 1 and meta["chosen_seed"] == 33 and meta["chosen_cer"] is None
    assert "401" in meta["stt_error"]


def test_no_stt_mode_skips_scoring(env, tmp_path):
    out, _, _ = run(env, tmp_path, [rec("BG.1.1")], use_stt=False, takes=1)
    assert env.stt_calls == 0 and out.processed == 1 and out.cost["stt_usd"] == 0


def test_export_verses_pada_split():
    spec = importlib.util.spec_from_file_location(
        "export_verses",
        Path(__file__).resolve().parents[1] / "scripts" / "runpod" / "export_verses.py",
    )
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    assert ev.split_padas("अ ब।क ख॥ ग घ।।12.13।।") == ["अ ब", "क ख", "ग घ"]


# ------------------------------------------------------------ veredito fase 0


def _verdict():
    spec = importlib.util.spec_from_file_location(
        "phase0_verdict",
        Path(__file__).resolve().parents[1] / "scripts" / "runpod" / "phase0_verdict.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _entries(secs, cers, device="cuda"):
    keys = [f"BG.{i}" for i in range(len(cers))]
    return keys, [
        {"key": k, "status": "done", "chosen_cer": c, "take_secs": [secs] * 3, "device": device,
         "cost_usd": 0.05}
        for k, c in zip(keys, cers, strict=True)
    ]  # fmt: skip


def test_phase0_go():
    pv = _verdict()
    keys, ent = _entries(15.0, [0.1, 0.2, 0.25, 0.18, 0.3])
    r = pv.evaluate(ent, keys)
    assert r["go"] and r["median_take_s"] == 15.0 and r["median_cer"] == 0.2


@pytest.mark.parametrize(
    ("secs", "cers", "device", "why"),
    [
        (25.0, [0.1] * 5, "cuda", "s/tomada"),
        (15.0, [0.4, 0.5, 0.35, 0.33, 0.1], "cuda", "CER"),
        (15.0, [0.1, 0.5, 0.6, 0.1, 0.1], "cuda", "CER > 0.4"),
        (15.0, [0.1] * 5, "cpu", "CUDA"),
    ],
)
def test_phase0_no_go(secs, cers, device, why):
    pv = _verdict()
    keys, ent = _entries(secs, cers, device)
    r = pv.evaluate(ent, keys)
    assert not r["go"] and any(why in x for x in r["reasons"])


def test_phase0_no_go_when_verses_missing(tmp_path):
    pv = _verdict()
    keys, ent = _entries(10.0, [0.1, 0.1])
    r = pv.evaluate(ent, keys + ["BG.99"])
    assert not r["go"] and "2/3" in r["reasons"][0]
    log = tmp_path / "l.jsonl"
    log.write_text("\n".join(json.dumps(e) for e in ent))
    assert pv.main(["--log", str(log), "--keys", ",".join(keys + ["BG.99"])]) == 10
    assert pv.main(["--log", str(log), "--keys", ",".join(keys)]) == 0
    assert pv.main(["--log", str(tmp_path / "nope"), "--keys", "BG.1"]) == 10
