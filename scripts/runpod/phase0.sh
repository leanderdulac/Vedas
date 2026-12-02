#!/usr/bin/env bash
# Fase 0 — teste de ~1 h na RunPod: 5 versos do Gītā em melhor-de-3 na GPU, com veredito go/no-go.
#
#   bash scripts/runpod/phase0.sh
#
# Pré-requisitos: bootstrap.sh já rodou; a lista de versos está em data/runpod/gita_all.jsonl
# (gerada no Mac por scripts/runpod/export_verses.py e enviada por scp); XAI_API_KEY no ambiente.
#
# Tetos: o lote para sozinho em 0,75 h (--max-hours) e o script inteiro em 55 min; watchdog de 45 min:
# se nenhuma tomada terminou em CUDA até lá, aborta (NO-GO). Custo de pod no teste ≈ US$ 0,19 + STT < US$ 0,02.
# Critério GO: mediana <= 20 s/tomada (sem a 1ª, que carrega modelos) e CER mediano <= 0,28 (faixa do Mac 0,04–0,28),
# no máx. 1 verso com CER > 0,4.
# Saída: 0 = GO | 10 = NO-GO | 11 = watchdog (ACE-Step não rodou em CUDA em 45 min) | 12 = pré-requisito.
set -Eeuo pipefail
set +x

say() { printf '\033[1m[fase0]\033[0m %s\n' "$*"; }
die() { printf '\033[31m[fase0] ERRO:\033[0m %s\n' "$*" >&2; exit 12; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
[ -f "$HERE/.runpod_env" ] && source "$HERE/.runpod_env"
: "${VEDIC_ACESTEP_DIR:?rode scripts/runpod/bootstrap.sh antes}"
PY="$VEDIC_ACESTEP_DIR/.venv/bin/python"
[ -x "$PY" ] || die "venv do ACE-Step ausente: rode scripts/runpod/bootstrap.sh"
[ -n "${XAI_API_KEY:-}" ] || die "XAI_API_KEY não definida (export no terminal da pod; nunca em arquivo)"

VERSES="${PHASE0_VERSES_FILE:-$HERE/data/runpod/gita_all.jsonl}"
[ -f "$VERSES" ] || die "falta $VERSES. No Mac: python scripts/runpod/export_verses.py && scp -P <PORTA> data/runpod/gita_all.jsonl root@<IP>:$HERE/data/runpod/"
OUT="${PHASE0_OUT:-/workspace/vedas-out/phase0}"
KEYS="${PHASE0_KEYS:-BG.12.13,BG.12.8,BG.15.15,BG.18.66,BG.13.15}"
N_KEYS="$(awk -F, '{print NF}' <<<"$KEYS")"
WATCHDOG_S="${PHASE0_WATCHDOG_S:-2700}"   # 45 min
HARD_S="${PHASE0_HARD_S:-3300}"           # 55 min
mkdir -p "$OUT"
LOG="$OUT/phase0.log"
START=$SECONDS

say "versos: $KEYS | saída: $OUT | watchdog ${WATCHDOG_S}s | teto ${HARD_S}s"
"$PY" - <<'PYEOF' || die "torch não enxerga a GPU: rode bootstrap.sh de novo / veja docs/RUNPOD.md"
import torch
print(f"  torch {torch.__version__} (CUDA {torch.version.cuda}) | cuda={torch.cuda.is_available()} | "
      f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")
raise SystemExit(0 if torch.cuda.is_available() else 1)
PYEOF

stop_batch() {  # mata o grupo (lote + worker); o setsid fez do lote líder do grupo
  kill -TERM -- "-$BPID" 2>/dev/null || kill -TERM "$BPID" 2>/dev/null || true
  sleep 3
  kill -KILL -- "-$BPID" 2>/dev/null || kill -KILL "$BPID" 2>/dev/null || true
}

run_attempt() {  # $1 = rótulo; usa VEDIC_CHANT_LM_BACKEND do ambiente
  say "tentativa: $1"
  setsid "$PY" "$HERE/scripts/runpod/chant_batch.py" \
    --verses "$VERSES" --keys "$KEYS" --out "$OUT" \
    --device cuda --require-cuda --takes 3 --max-hours 0.75 --max-verses "$N_KEYS" \
    --acestep-dir "$VEDIC_ACESTEP_DIR" >>"$LOG" 2>&1 &
  BPID=$!
  while kill -0 "$BPID" 2>/dev/null; do
    sleep 5
    el=$((SECONDS - START))
    if [ "$el" -ge "$HARD_S" ]; then
      say "teto de ${HARD_S}s atingido: encerrando"; stop_batch
      RC=124; return
    fi
    if [ "$el" -ge "$WATCHDOG_S" ] && ! grep -q '"device": "cuda"' "$OUT/.first_take_ok" 2>/dev/null; then
      say "WATCHDOG: ${el}s sem nenhuma tomada concluída em CUDA: abortando"
      stop_batch
      RC=11; return
    fi
  done
  wait "$BPID" && RC=0 || RC=$?
}

tail -F "$LOG" 2>/dev/null &
TAILPID=$!
trap 'kill "$TAILPID" 2>/dev/null || true' EXIT

RC=0
run_attempt "vLLM (padrão do ACE-Step em CUDA)"
# falha antes de qualquer tomada em CUDA e sem watchdog: refaz uma vez com o backend pt (PyTorch puro)
if [ "$RC" -ne 0 ] && [ "$RC" -ne 11 ] && [ "$RC" -ne 124 ] && [ ! -f "$OUT/.first_take_ok" ] \
   && [ $((SECONDS - START)) -lt "$WATCHDOG_S" ]; then
  say "falhou (código $RC) antes da 1ª tomada; tentando LM em PyTorch puro (VEDIC_CHANT_LM_BACKEND=pt)"
  VEDIC_CHANT_LM_BACKEND=pt run_attempt "LM backend pt"
fi
sleep 1; kill "$TAILPID" 2>/dev/null || true

echo
if [ "$RC" -eq 11 ]; then
  say "NO-GO (watchdog): o ACE-Step não rodou em CUDA em $((WATCHDOG_S / 60)) min. Veja $LOG."
  say "PARE/TERMINE A POD AGORA (copie antes: bash scripts/runpod/sync_back.sh pack $OUT)."
  exit 11
fi
set +e
"$PY" "$HERE/scripts/runpod/phase0_verdict.py" --log "$OUT/batch_log.jsonl" --keys "$KEYS"
V=$?
set -e
echo "  tempo total do teste: $(((SECONDS - START) / 60)) min (pod ≈ US\$ $(awk -v s=$((SECONDS - START)) 'BEGIN{printf "%.3f", s/3600*0.25}'))"
echo "  log completo: $LOG | por verso: $OUT/batch_log.jsonl"
echo
echo ">>> NÃO ESQUEÇA: a pod continua cobrando US\$ 0,25/h até você PARAR/TERMINAR."
echo ">>> 1) bash $HERE/scripts/runpod/sync_back.sh pack $OUT   2) baixe os arquivos   3) Stop/Terminate no painel da RunPod."
exit "$V"
