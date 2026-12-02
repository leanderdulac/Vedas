#!/usr/bin/env bash
# Traz os resultados da pod para o Mac (a pod é efêmera: o disco some quando ela é terminada).
#
# NA POD  — empacota (MP3 + JSON + logs) e imprime os comandos para o Mac:
#     bash scripts/runpod/sync_back.sh pack [pasta_do_lote]         (padrão: /workspace/vedas-out/gita; fase 0: .../phase0)
# NO MAC — puxa pelo SSH da RunPod (rsync; ou scp do .tar) e confere os SHA-256:
#     scripts/runpod/sync_back.sh pull <IP> <PORTA> [pasta_remota] [destino_local]
#        padrão: pasta_remota=/workspace/vedas-out/gita/   destino_local=data/audio/
#     Chave: usa o ssh-agent/`-i` padrão; para outra chave: SSH_KEY=~/.ssh/minha_chave
# Os arquivos têm o nome do cache do app (<key>_chant_<digest>.mp3/.json): copiados para data/audio/ tocam direto.
set -Eeuo pipefail
set +x

say() { printf '\033[1m[sync]\033[0m %s\n' "$*"; }
die() { printf '\033[31m[sync] ERRO:\033[0m %s\n' "$*" >&2; exit 1; }

reminder() {
  echo
  echo ">>> LEMBRETE: só depois de conferir os arquivos no Mac, PARE ou TERMINE a pod (painel RunPod > Pods > Stop/Terminate)."
  echo ">>> 'Stop' mantém o disco cobrando um valor pequeno; 'Terminate' apaga tudo e para a cobrança."
}

cmd="${1:-}"; shift || true
case "$cmd" in
pack)
  SRC="${1:-/workspace/vedas-out/gita}"
  [ -d "$SRC" ] || die "pasta $SRC não existe"
  STAMP="$(date +%Y%m%d_%H%M%S)"
  TAR="/workspace/vedas-results-$STAMP.tar"
  (cd "$SRC" && find . -type f \( -name '*.mp3' -o -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '.first_take_ok' \) \
     ! -path '*/chant_takes/*' -print0 | sort -z | xargs -0 sha256sum > "/workspace/vedas-results-$STAMP.sha256")
  N_MP3="$(grep -c '\.mp3$' "/workspace/vedas-results-$STAMP.sha256" || true)"
  [ "$N_MP3" -gt 0 ] || die "nenhum MP3 em $SRC: nada para copiar"
  tar -C "$SRC" --exclude='chant_takes' -cf "$TAR" . # (a pasta do lote é plana: extrai direto em data/audio/)
  cp "/workspace/vedas-results-$STAMP.sha256" "$SRC/MANIFEST.sha256"
  say "empacotado: $TAR ($(du -h "$TAR" | cut -f1)), $N_MP3 MP3"
  echo
  echo "No Mac (IP e PORTA do botão Connect > 'SSH over exposed TCP'):"
  echo "  scripts/runpod/sync_back.sh pull <IP> <PORTA> $SRC/ data/audio/        # rsync da pasta"
  echo "  # ou, só o .tar:   scp -P <PORTA> root@<IP>:$TAR ~/Downloads/ && tar -xf ~/Downloads/$(basename "$TAR") -C data/audio/"
  echo "  # ou, sem SSH:     na pod 'runpodctl send $TAR' e no Mac 'runpodctl receive <código>'"
  echo "  # ou, pelo Jupyter/Web Terminal da RunPod: baixe $TAR pelo navegador"
  reminder
  ;;
pull)
  IP="${1:?uso: sync_back.sh pull <IP> <PORTA> [pasta_remota] [destino_local]}"
  PORT="${2:?falta a PORTA}"
  REMOTE="${3:-/workspace/vedas-out/gita/}"
  DEST="${4:-data/audio/}"
  SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new)
  [ -n "${SSH_KEY:-}" ] && SSH+=(-i "$SSH_KEY")
  mkdir -p "$DEST"
  say "rsync root@$IP:$REMOTE -> $DEST (sem apagar nada local; ignora chant_takes/)"
  rsync -av --partial --exclude 'chant_takes/' --exclude 'chant_worker.log' \
    -e "${SSH[*]}" "root@$IP:$REMOTE" "$DEST"
  MAN="$DEST/MANIFEST.sha256"
  if [ -f "$MAN" ]; then
    say "conferindo SHA-256 do manifesto"
    (cd "$DEST" && grep -E '\.(mp3|json)$' MANIFEST.sha256 | shasum -a 256 -c --quiet) \
      && say "todos os arquivos conferem" || die "SHA-256 não confere: rode o pull de novo"
  else
    say "sem MANIFEST.sha256 nessa pasta (rode 'pack' na pod primeiro para ter a conferência)"
  fi
  say "MP3 em $DEST: $(find "$DEST" -maxdepth 1 -name '*_chant_*.mp3' | wc -l | tr -d ' ')"
  reminder
  ;;
*)
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
  ;;
esac
