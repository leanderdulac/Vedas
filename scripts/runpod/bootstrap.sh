#!/usr/bin/env bash
# Prepara a pod da RunPod para o canto do Vedas (ACE-Step 1.5 + Demucs). Idempotente: pode rodar de novo.
#
#   git clone -b wip/fala-midia-lexical-2026-10 https://github.com/leanderdulac/Vedas.git /workspace/Vedas
#   bash /workspace/Vedas/scripts/runpod/bootstrap.sh
#
# O que faz (e falha cedo, com mensagem clara, se algo não bater):
#   1. confere GPU/driver/disco/ferramentas (instala ffmpeg e uv se faltarem);
#   2. clona/atualiza o repositório na branch certa;
#   3. clona o ACE-Step 1.5 no MESMO commit que scripts/setup_chant.sh fixa e roda `uv sync --frozen`
#      num venv próprio (NÃO usa o torch 2.8 da imagem: o ACE-Step fixa torch 2.10.0+cu128);
#   4. confere torch/CUDA e roda um kernel de teste na GPU; se falhar, instala torch 2.10.0+cu130 no venv;
#   5. instala Demucs 4.1.0 e httpx sem mexer no torch (constraints);
#   6. baixa os pesos do ACE-Step (~9,4 GB, Hugging Face) e o htdemucs, no disco da pod;
#   7. baixa a tanpura (CC BY 4.0) com checagem de SHA-256.
# A XAI_API_KEY só é conferida no ambiente: nunca é gravada em arquivo nem impressa.
#
# Variáveis opcionais: VEDAS_REPO_URL, VEDAS_BRANCH, VEDAS_HOME, ACESTEP_DIR, VEDAS_PY (3.11),
# VEDAS_TORCH_FALLBACK_INDEX, VEDAS_ALLOW_NO_GPU=1 (só para ensaio sem GPU), MIN_FREE_GB (30).
set -Eeuo pipefail
set +x # nunca eco de comandos: o ambiente tem a XAI_API_KEY

say() { printf '\033[1m[bootstrap]\033[0m %s\n' "$*"; }
warn() { printf '\033[33m[bootstrap] AVISO:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[31m[bootstrap] ERRO:\033[0m %s\n' "$*" >&2; exit 1; }
trap 'die "falhou na linha $LINENO (passo acima). Rode de novo: o script é idempotente."' ERR

REPO_URL="${VEDAS_REPO_URL:-https://github.com/leanderdulac/Vedas.git}"
BRANCH="${VEDAS_BRANCH:-wip/fala-midia-lexical-2026-10}"
VEDAS_HOME="${VEDAS_HOME:-/workspace/Vedas}"
ACESTEP_DIR="${ACESTEP_DIR:-/workspace/ACE-Step-1.5}"
PY_PRIMARY="${VEDAS_PY:-3.11}"          # 3.11 = única versão com o wheel pré-compilado do flash-attn
PY_FALLBACK="3.12"                       # sem flash-attn: o nano-vllm usa SDPA (mais lento, funciona)
TORCH_FALLBACK_INDEX="${VEDAS_TORCH_FALLBACK_INDEX:-https://download.pytorch.org/whl/cu130}"
MIN_FREE_GB="${MIN_FREE_GB:-30}"
ENV_FILE="$VEDAS_HOME/.runpod_env"       # só caminhos (sem segredo)

export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/uv-cache}"
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300
mkdir -p "$(dirname "$VEDAS_HOME")" "$HF_HOME" "$UV_CACHE_DIR"

# ---------------------------------------------------------------- 1. ambiente
say "1/7 conferindo a máquina"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/  GPU: /'
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  case "$GPU_NAME" in *"RTX 2000 Ada"*) ;; *) warn "GPU é '$GPU_NAME', não a RTX 2000 Ada do plano" ;; esac
elif [ "${VEDAS_ALLOW_NO_GPU:-0}" = "1" ]; then
  warn "sem nvidia-smi (VEDAS_ALLOW_NO_GPU=1): só ensaio, o canto não vai rodar em CUDA"
else
  die "nvidia-smi não encontrado: esta pod não tem GPU NVIDIA visível. Pare a pod (ela cobra) e crie outra."
fi
FREE_GB="$(df -Pk "$(dirname "$VEDAS_HOME")" | awk 'NR==2{print int($4/1048576)}')"
[ "$FREE_GB" -ge "$MIN_FREE_GB" ] || die "só ${FREE_GB} GB livres em $(dirname "$VEDAS_HOME") (precisa de ${MIN_FREE_GB}): aumente o disco da pod"
say "  disco livre: ${FREE_GB} GB | RAM: $(free -g | awk '/Mem:/{print $2}') GB | CPUs: $(nproc)"
if [ -z "${XAI_API_KEY:-}" ]; then
  warn "XAI_API_KEY não está definida no ambiente: o melhor-de-3 (STT) não vai rodar. Defina como variável da pod ou 'export XAI_API_KEY=...' (nunca em arquivo)."
else
  say "  XAI_API_KEY: definida (${#XAI_API_KEY} caracteres; valor não é impresso nem gravado)"
fi

need_apt=()
command -v git >/dev/null || need_apt+=(git)
command -v curl >/dev/null || need_apt+=(curl)
command -v ffmpeg >/dev/null || need_apt+=(ffmpeg)
if ! command -v rsync >/dev/null; then  # só o sync_back.sh pull precisa (opcional)
  if [ "$(id -u)" = 0 ]; then need_apt+=(rsync); else warn "rsync ausente (só o sync_back.sh pull usa)"; fi
fi
if [ "${#need_apt[@]}" -gt 0 ]; then
  [ "$(id -u)" = 0 ] || die "faltam ${need_apt[*]} e não sou root para instalar (apt)"
  say "  instalando via apt: ${need_apt[*]} libsndfile1"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq "${need_apt[@]}" libsndfile1 >/dev/null
fi
command -v ffprobe >/dev/null || warn "ffprobe ausente: o custo do STT será estimado pelo tamanho do arquivo"
if ! command -v uv >/dev/null; then
  say "  instalando uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || python3 -m pip install -q uv
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
command -v uv >/dev/null || die "uv não instalou (https://docs.astral.sh/uv/)"

# ---------------------------------------------------------------- 2. repositório
say "2/7 repositório ($BRANCH)"
if [ ! -d "$VEDAS_HOME/.git" ]; then
  git clone --branch "$BRANCH" "$REPO_URL" "$VEDAS_HOME"
else
  if [ -n "$(git -C "$VEDAS_HOME" status --porcelain --untracked-files=no)" ]; then
    warn "$VEDAS_HOME tem mudanças locais: não atualizo (git pull pulado)"
  else
    git -C "$VEDAS_HOME" fetch --quiet origin "$BRANCH"
    git -C "$VEDAS_HOME" checkout --quiet "$BRANCH"
    git -C "$VEDAS_HOME" merge --ff-only --quiet "origin/$BRANCH" || warn "branch local divergiu; mantida como está"
  fi
fi
say "  commit: $(git -C "$VEDAS_HOME" log --oneline -1)"

# ---------------------------------------------------------------- 3. ACE-Step
say "3/7 ACE-Step 1.5 (commit fixado em scripts/setup_chant.sh)"
COMMIT="$(sed -n 's/^COMMIT="\([0-9a-f]\{40\}\)".*/\1/p' "$VEDAS_HOME/scripts/setup_chant.sh")"
[ -n "$COMMIT" ] || die "não achei COMMIT= em scripts/setup_chant.sh"
ACE_URL="$(sed -n 's/^REPO_URL="\(.*\)"/\1/p' "$VEDAS_HOME/scripts/setup_chant.sh")"
[ -d "$ACESTEP_DIR/.git" ] || git clone --quiet "$ACE_URL" "$ACESTEP_DIR"
git -C "$ACESTEP_DIR" fetch --quiet origin
git -C "$ACESTEP_DIR" checkout --quiet "$COMMIT"
say "  ACE-Step em $COMMIT"
PIN="$(sed -n 's/.*"torch==\(2\.[0-9.]*+cu1[0-9]*\); sys_platform == .linux. and platform_machine == .x86_64.*/\1/p' "$ACESTEP_DIR/pyproject.toml" | head -1)"
say "  torch fixado pelo ACE-Step para linux/x86_64: ${PIN:-?} (a imagem traz outro torch; o venv é isolado e não o usa)"
sync_venv() { (cd "$ACESTEP_DIR" && uv sync --frozen --python "$1"); }
if ! sync_venv "$PY_PRIMARY"; then
  warn "uv sync com Python $PY_PRIMARY falhou; tentando $PY_FALLBACK (sem flash-attn: SDPA, mais lento)"
  rm -rf "$ACESTEP_DIR/.venv"
  sync_venv "$PY_FALLBACK" || die "uv sync falhou nas duas versões de Python. Veja a saída acima (rede/PyPI/pytorch.org?)"
fi
PY="$ACESTEP_DIR/.venv/bin/python"
say "  venv: $("$PY" --version) em $ACESTEP_DIR/.venv"

# ---------------------------------------------------------------- 4. torch / CUDA
say "4/7 torch/CUDA dentro do venv"
check_torch() {
  "$PY" - <<'PYEOF'
import sys, torch
print(f"  torch.__version__   = {torch.__version__}")
print(f"  torch.version.cuda  = {torch.version.cuda}")
ok = torch.cuda.is_available()
print(f"  cuda disponível     = {ok}")
if not ok:
    sys.exit(3)
p = torch.cuda.get_device_properties(0)
print(f"  GPU                 = {p.name} (sm_{p.major}{p.minor}, {p.total_memory / 2**30:.1f} GB)")
a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
float((a @ a).float().sum())  # falha aqui se o wheel não tem kernel para esta GPU/driver
print("  kernel bf16 na GPU  = ok")
PYEOF
}
if [ -z "$(command -v nvidia-smi || true)" ]; then
  warn "sem GPU: pulando o teste de CUDA (ensaio)"
elif ! check_torch; then
  warn "torch do venv NÃO enxerga/roda na GPU. Fallback: torch 2.10.0 + $TORCH_FALLBACK_INDEX dentro do venv"
  uv pip uninstall --python "$PY" flash-attn >/dev/null 2>&1 || true   # wheel é cu128: não casa com cu130
  uv pip install --python "$PY" --reinstall torch==2.10.0 torchaudio==2.10.0 torchvision==0.25.0 \
    --index-url "$TORCH_FALLBACK_INDEX" || die "fallback de torch não instalou"
  check_torch || die "torch segue sem rodar na GPU (driver antigo demais para CUDA 12.8/13.0?). Rode 'nvidia-smi' e veja docs/RUNPOD.md; pare a pod se não resolver."
  echo "torch-fallback=$TORCH_FALLBACK_INDEX" > "$ACESTEP_DIR/.vedas-torch-fallback"
fi

# ---------------------------------------------------------------- 5. demucs + httpx
say "5/7 Demucs 4.1.0 + httpx (sem alterar o torch)"
TORCH_V="$("$PY" -c 'import torch; print(torch.__version__.split("+")[0])')"
TA_V="$("$PY" -c 'import torchaudio; print(torchaudio.__version__.split("+")[0])')"
printf 'torch==%s\ntorchaudio==%s\n' "$TORCH_V" "$TA_V" > "$ACESTEP_DIR/.vedas-constraints.txt"
uv pip install --python "$PY" -c "$ACESTEP_DIR/.vedas-constraints.txt" "demucs==4.1.0" "httpx>=0.27" >/dev/null
"$PY" -c "import demucs, httpx; print('  demucs/httpx ok')"
"$PY" -c "import torch; print('  torch depois do demucs:', torch.__version__)"

# ---------------------------------------------------------------- 6. pesos
say "6/7 pesos (Hugging Face, no disco da pod)"
have_ckpt() { [ -d "$ACESTEP_DIR/checkpoints/acestep-v15-turbo" ] && [ -d "$ACESTEP_DIR/checkpoints/acestep-5Hz-lm-1.7B" ] && [ -d "$ACESTEP_DIR/checkpoints/vae" ]; }
if have_ckpt; then
  say "  checkpoints já presentes"
else
  (cd "$ACESTEP_DIR" && "$PY" -c "from acestep.model_downloader import download_main_model as d; print(d(prefer_source='huggingface'))") \
    || die "download dos pesos falhou (huggingface.co acessível? disco cheio?)"
  have_ckpt || die "faltam checkpoints em $ACESTEP_DIR/checkpoints depois do download"
fi
du -sh "$ACESTEP_DIR/checkpoints" | sed 's/^/  tamanho: /'
"$PY" -c "from demucs.pretrained import get_model; get_model('htdemucs'); print('  htdemucs ok')"

# ---------------------------------------------------------------- 7. tanpura
say "7/7 tanpura (CC BY 4.0, sankalp #155272) com SHA-256"
(cd "$VEDAS_HOME" && python3 scripts/fetch_tanpura.py) || die "tanpura não baixou ou o checksum não bateu"

# ---------------------------------------------------------------- saída
mkdir -p "$VEDAS_HOME/data/runpod" /workspace/vedas-out
cat > "$ENV_FILE" <<EOF
# gerado por scripts/runpod/bootstrap.sh — só caminhos, sem segredos
export VEDAS_HOME="$VEDAS_HOME"
export VEDIC_ACESTEP_DIR="$ACESTEP_DIR"
export HF_HOME="$HF_HOME"
export UV_CACHE_DIR="$UV_CACHE_DIR"
export PATH="\$HOME/.local/bin:\$HOME/.cargo/bin:\$PATH"
EOF
trap - ERR
echo
say "PRONTO. Próximos passos:"
echo "  1) (no Mac) envie a lista de versos:  scp -P <PORTA> data/runpod/gita_all.jsonl root@<IP>:$VEDAS_HOME/data/runpod/"
echo "  2) export XAI_API_KEY=...   # só no terminal da pod (ou variável da pod); nunca em arquivo"
echo "  3) bash $VEDAS_HOME/scripts/runpod/phase0.sh"
