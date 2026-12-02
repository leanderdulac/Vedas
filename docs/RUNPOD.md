# Canto do Vedas na RunPod (lote sob demanda)

Guia para o Leandro. **Nada aqui liga ou paga uma pod sozinho**: os scripts só rodam *dentro* da pod
que você mesmo criar. Preparado e testado só até onde dá sem GPU (ver "O que já foi validado").

## Em uma frase

Ligar a pod só para **cantar versos em lote** (melhor de 3 tomadas por verso) com a mesma receita do
app, trazer os MP3 para o Mac e **terminar a pod**. O resto do Vedas continua rodando no Mac, de graça.

## Plano em fases e custos

| Fase | O que | Tempo | Custo estimado | Teto |
|---|---|---|---|---|
| Preparo (Mac) | exportar a lista de versos | 1 min | 0 | — |
| Bootstrap (pod) | instalar ACE-Step/Demucs/pesos | 15–25 min | US$ 0,06–0,10 | — |
| **Fase 0** | 5 versos do Gītā, melhor de 3, veredito GO/NO-GO | ~15–25 min | US$ 0,06–0,10 + STT < 0,02 | para sozinha em 55 min; watchdog em 45 min |
| Fase 1 (só se GO) | Gītā inteiro (~700 versos) | 6–12 h | pod US$ 1,50–3,00 + STT ~2 | `--max-hours 14`, `--max-usd 4` |

Orçamento total da fase 0 (bootstrap + teste): **no máximo 1,5 h de pod = US$ 0,375**. Se passar disso, pare a pod.
Preço da pod: US$ 0,25/h (RTX 2000 Ada 16 GB). STT do xAI: US$ 0,10 por hora de áudio (~US$ 0,003 por verso).

## 1. Criar a pod (você, no painel da RunPod)

- GPU: **1× RTX 2000 Ada (16 GB)**, sob demanda (On-Demand, não Spot).
- Template: **RunPod PyTorch 2.8** (CUDA 13.2) — o torch da imagem **não é usado**: o ACE-Step instala o dele num venv próprio (veja "Compatibilidade").
- Disco do container: **50 GB** (precisa de ~30 GB livres: pesos 9,4 GB + venv ~10 GB). Disco é efêmero.
- Porta: marque "SSH over exposed TCP" (Connect → mostra `IP` e `PORTA`). Cole sua chave pública SSH nas Settings da RunPod.
- **Variável de ambiente da pod** (Environment Variables): `XAI_API_KEY`. Use, se puder, uma chave separada com limite de gasto.
  A chave só existe no ambiente; os scripts nunca a gravam nem a imprimem. Não coloque em arquivo nem no `git`.

## 2. No Mac: exportar a lista de versos e enviar

```bash
cd ~/Projetos/Vedas
.venv/bin/python scripts/runpod/export_verses.py                # -> data/runpod/gita_all.jsonl (701 versos, ODbL, ~400 KB)
.venv/bin/python scripts/runpod/export_verses.py --compare      # quantos versos o app canta "pela metade" (ver aviso abaixo)
```

Só texto sânscrito aberto (DharmicData, ODbL). **Nada da Vedabase/BBT**: o `chant_batch.py` recusa qualquer
registro com licença que não seja aberta conhecida, e qualquer caminho com `raw/` ou `vedabase`.

## 3. Na pod: bootstrap (uma vez; pode repetir, é idempotente)

No terminal da pod (Connect → Web Terminal ou SSH):

```bash
git clone -b wip/fala-midia-lexical-2026-10 https://github.com/leanderdulac/Vedas.git /workspace/Vedas
bash /workspace/Vedas/scripts/runpod/bootstrap.sh
```

Ele confere GPU/disco, instala `ffmpeg`/`uv`, cria o venv do ACE-Step no **mesmo commit** do Mac
(`ca1e85f`), mostra `torch.__version__`, `torch.version.cuda`, `cuda available` e o nome da GPU, roda um
kernel de teste na GPU, instala Demucs, baixa os pesos do Hugging Face e a tanpura (com SHA-256).
Se algo falhar, ele para com a mensagem do passo; rode de novo.

Envie a lista (do Mac): `scp -P <PORTA> data/runpod/gita_all.jsonl root@<IP>:/workspace/Vedas/data/runpod/`

## 4. Fase 0 — o teste (decide tudo)

```bash
export XAI_API_KEY=...        # só se não definiu como variável da pod
bash /workspace/Vedas/scripts/runpod/phase0.sh
```

Canta 5 versos (BG 12.13, 12.8, 15.15, 18.66, 13.15) em melhor de 3 (15 tomadas) na GPU e imprime o veredito:

- **GO** se: todos os versos terminaram em CUDA, **mediana ≤ 20 s por tomada** (sem a 1ª, que carrega os
  modelos; o Mac faz 30–40 s) e **CER mediano ≤ 0,28** (faixa do Mac 0,04–0,28; BG 12.13 no Mac: 0,185),
  com no máximo 1 verso com CER > 0,4.
- **NO-GO** caso contrário (a mensagem diz por quê). Vale o Mac; pare a pod.
- **Watchdog de 45 min**: se nenhuma tomada terminar em CUDA até lá, aborta (NO-GO, código 11). O script
  inteiro tem teto de 55 min. Se o vLLM falhar, ele tenta uma vez com `VEDIC_CHANT_LM_BACKEND=pt`.

Observação: o CER varia de rodada para rodada mesmo com a mesma seed (a geração não é determinística,
no Mac inclusive); por isso o melhor de 3 e a mediana. GPU e Mac não geram o mesmo áudio para a mesma seed.

Logs: `/workspace/vedas-out/phase0/phase0.log` e, por verso, `batch_log.jsonl` (s/tomada, CER, custo corrente).

## 5. Trazer os resultados e terminar a pod (**sempre**, GO ou NO-GO)

```bash
# na pod
bash /workspace/Vedas/scripts/runpod/sync_back.sh pack /workspace/vedas-out/phase0     # (fase 1: .../gita)
# no Mac (IP/PORTA do botão Connect)
scripts/runpod/sync_back.sh pull <IP> <PORTA> /workspace/vedas-out/phase0/ data/runpod/phase0_audio/
```

Alternativas: `scp -P <PORTA> root@<IP>:/workspace/vedas-results-*.tar ~/Downloads/`, `runpodctl send/receive`
ou baixar o `.tar` pelo navegador (Jupyter/Web Terminal). O `pull` confere os SHA-256.

**Depois de conferir os arquivos no Mac: Stop ou Terminate a pod** (painel RunPod → Pods).
*Stop* mantém o disco (cobra pouco); *Terminate* apaga tudo e encerra a cobrança. A pod cobra US$ 0,25/h até isso.

## 6. Fase 1 — Gītā inteiro (só depois de GO e da sua aprovação)

```bash
python /workspace/Vedas/scripts/runpod/chant_batch.py \
  --verses /workspace/Vedas/data/runpod/gita_all.jsonl --out /workspace/vedas-out/gita \
  --device cuda --require-cuda --takes 3 --max-hours 14 --max-verses 700 --max-usd 4 \
  --checkpoint-every 50
```

Use `tmux`/`nohup` (`nohup ... &`) para sobreviver à queda do terminal. Dá para ver o plano antes: `--plan --est-take-s 20`.

Critérios de parada (todos automáticos):

- `--max-hours 14`, `--max-verses 700`, `--max-usd 4` (custo estimado acumulado: pod + STT);
- **regra de pausa**: se mais de 10% dos versos (mínimo 10 pontuados) saírem com CER > 0,4 depois do melhor de 3, o lote pausa (código 3);
- 3 versos seguidos falhando (código 5); `--require-cuda` aborta se o worker não rodar em CUDA (6);
- parada manual: `touch /workspace/vedas-out/gita/STOP` (termina o verso atual) ou Ctrl-C.

Retomar é rodar o mesmo comando: o que já está `final` é pulado, e tomadas já geradas de um verso interrompido são reaproveitadas.
Estado e custo: `batch_state.json`. A cada 50 versos grava o checkpoint (e roda `--checkpoint-cmd`, se você passar um,
ex.: `--checkpoint-cmd "bash /workspace/Vedas/scripts/runpod/sync_back.sh pack /workspace/vedas-out/gita"` para ter um `.tar` fresco). Copie os resultados para o Mac **antes** de terminar a pod.

## O que já foi validado (e o que só dá na pod)

Validado no Mac/box, sem custo relevante: testes automáticos do lote (retomada, tetos, regra de pausa, recusa de fontes licenciadas,
checkpoint, custo, veredito da fase 0) com mocks; ensaio ponta a ponta no Mac (MPS) com 1 verso e 1 tomada
(worker real + Demucs + STT, custo < US$ 0,01); `bash -n` nos scripts; `uv sync --frozen` e instalação do Demucs
num Linux x86_64 sem GPU. **Só dá para validar na pod:** o torch/CUDA rodando na GPU, o vLLM do ACE-Step, flash-attn,
tempo real por tomada e CER em CUDA, VRAM (16 GB) e o `sync_back`.

## Compatibilidade CUDA / torch (risco principal)

- O ACE-Step 1.5 (commit `ca1e85f`) fixa, para Linux x86_64, **`torch==2.10.0+cu128`** (mais `torchaudio 2.10.0`, `torchvision 0.25.0`) no `uv.lock`.
  A imagem da pod traz torch 2.8 / CUDA 13.2: **não serve e não é usada** — o bootstrap cria um venv isolado (sem `--system-site-packages`).
- Os wheels `+cu128` trazem o próprio runtime CUDA 12.8; só precisam de um **driver NVIDIA ≥ 570**. Uma pod anunciada com CUDA 13.2 tem driver mais novo, então deve rodar.
  O que pode dar errado: driver antigo, ou kernel não compilado para a GPU (a RTX 2000 Ada é `sm_89`, suportada pelos wheels cu128).
- **Fallback** (automático no bootstrap, se `torch.cuda` não funcionar): reinstala no venv `torch 2.10.0 + cu130`
  (`https://download.pytorch.org/whl/cu130`) e desinstala o `flash-attn` (o wheel é cu128). Para forçar outro índice: `VEDAS_TORCH_FALLBACK_INDEX=...`.
- O wheel pré-compilado do `flash-attn` só existe para **Python 3.11**; o bootstrap usa 3.11 (o `uv` baixa) e, se falhar, 3.12 sem flash-attn (usa SDPA; funciona, mais lento).
- Memória: DiT turbo + LM 1.7B + VAE + Demucs em 16 GB é justo. O Demucs cai para CPU sozinho se faltar VRAM; o ACE-Step cai do vLLM para PyTorch se a VRAM livre for pouca.
- A pod tem 31 GB de RAM e 6 vCPU; o mix/loudnorm roda na CPU (alguns segundos por tomada).

## Aviso importante sobre os versos do Gītā no app

`export_verses.py --compare` mostrou que, **no índice atual do app, 488 dos 701 versos do Gītā têm a letra truncada**
(só a 1ª metade do verso nos capítulos 1–11; os capítulos 12–18 estão bem). O nome do cache do app depende da letra; portanto:

- MP3 gerados com a letra **completa** (`--source structured`, padrão) **não serão encontrados** pelo app nos versos truncados — ele geraria o dele, pela metade.
- Para o app tocar o que a pod gerar, é preciso **corrigir a letra do índice** (ver o separador `\n\n` entre as metades nos JSON de `data/structured`) e só então rodar o lote;
  ou gerar com `--source app` (a letra do app como está hoje, que canta meio verso — não recomendado).
- Por isso a fase 0 usa versos em que as duas letras são idênticas (capítulos 12–18).

## Segurança e licenças

- Só texto aberto vai para a pod; o lote **recusa** `restricted_source`, licenças não abertas (`bbt…`, `-nc`, `proprietary`, vazia…), URLs `vedabase` e caminhos `raw/`.
- Nada de pesos, áudio, dados, `.env` ou BBT/Vedabase no git (`data/runpod/` está no `.gitignore`). `VEDIC_ENABLE_RERANKER` continua `false`.
- Créditos obrigatórios ficam nos MP3 e na UI: ACE-Step 1.5 (MIT), Demucs (MIT), tanpura de sankalp (CC BY 4.0).
