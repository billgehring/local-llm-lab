#!/usr/bin/env bash
# =============================================================================
#  llm.sh: run local LLMs from the command line with llama.cpp and Unsloth.
#
#  Works on both machines (it detects which one it's on):
#    Linux workstation: 2x Quadro RTX 8000 (Turing, 48 GB each = 96 GB VRAM, NVLink),
#                       128 GB RAM. Usually reached over SSH.
#    MacBook Pro M2:    96 GB unified memory shared by the CPU and GPU (Metal).
#  Per-machine settings (paths, port, default model) go in config.local.sh
#  (copy config.local.sh.example). That file is not committed to git.
#
#  QUICK START (two SSH windows, or use tmux, see the bottom of this file):
#     Window 1:  ./llm.sh serve            # start the model server (default preset)
#     Window 2:  ./llm.sh chat             # chat with it in the terminal
#
#  OTHER COMMANDS:
#     ./llm.sh serve <preset>     start the server with another model/preset (list below)
#     ./llm.sh cli   <preset>     chat with no server at all (llama-cli, the simplest)
#     ./llm.sh ask "question"     one question to the running server, then exit
#     ./llm.sh bench <file.gguf>  measure raw speed (tokens/sec) with llama-bench
#     ./llm.sh studio             start Unsloth Studio (web UI), see the SSH tunnel notes
#     ./llm.sh uchat [hf-model]   Unsloth's own terminal chat ("unsloth chat")
#     ./llm.sh models             list downloaded models and disk use
#     ./llm.sh find <words>       search Hugging Face for GGUF models
#     ./llm.sh quants <repo>      list a repo's quants and their sizes
#     (README.md in this folder: how to try other models and other servers)
#     ./llm.sh status             is a server running? what's loaded? GPU memory?
#     ./llm.sh stop               stop a running llama-server
#     ./llm.sh presets            list the presets in this file
#
#  HOW IT FITS TOGETHER
#   * llama-server loads ONE model onto the GPUs and serves an OpenAI-compatible
#     API at http://127.0.0.1:8080 (plus a web chat UI at the same address).
#   * chat.py (next to this script) is a small terminal client for that API.
#     You can change sampling settings (temperature etc.) mid-chat without
#     reloading the model. It prints speed stats after every reply.
#   * Settings fall into two kinds:
#       LOAD-TIME (need a server restart): model, quant, context size (-c),
#         GPU split, KV-cache type, speculative decoding, batch sizes.
#       PER-REQUEST (change any time in chat.py): temp, top_p, top_k, min_p,
#         repeat penalties, max tokens, thinking on/off, system prompt.
#     The --temp/--top-p/... flags given to the server are only DEFAULTS.
# =============================================================================

# No "set -u": macOS ships bash 3.2, which treats an empty option list ("${EXTRA[@]}") as an error.
set -eo pipefail

# ---------- machine detection --------------------------------------------------
case "$(uname -s)" in
  Darwin) PLATFORM=mac ;;      # Apple Silicon: Metal GPU, unified memory
  *)      PLATFORM=linux ;;    # NVIDIA CUDA
esac

# ---------- defaults (override any of these in config.local.sh) ---------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"

# Hugging Face cache: where downloaded models go (they're 10-100+ GB each).
# Normally set in your shell startup file: ~/.bashrc on Linux, ~/.zshrc on the Mac (zsh is the
# Mac's default shell). If it's unset, Hugging Face uses ~/.cache/huggingface.
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# HF_TOKEN=hf_xxx   # needed only for gated models (e.g. some Llama/Gemma repos)

HOST=127.0.0.1   # only this machine can connect (safe). Reach it from another computer with
                 # an SSH tunnel (see the bottom of this file). 0.0.0.0 opens it to the network:
                 # NEVER do that with confidential data.
PORT=8080
if [[ $PLATFORM == mac ]]; then
  DEFAULT_PRESET=qwen4-q4      # the 62 GB Q8 needs the GPU memory limit raised (see README)
else
  DEFAULT_PRESET=qwen4
fi
LLAMA_BIN=""      # folder with llama-server/llama-cli; empty = search the usual places (below)

[[ -f "$SCRIPT_DIR/config.local.sh" ]] && source "$SCRIPT_DIR/config.local.sh"
export HF_HOME
[[ -n "${HF_TOKEN:-}" ]] && export HF_TOKEN
mkdir -p "$LOG_DIR"

# Find a llama.cpp program: $LLAMA_BIN first, then your own build, Unsloth's copy, Homebrew, PATH.
find_bin() {
  local d
  for d in "$LLAMA_BIN" "$HOME/llama.cpp/build/bin" "$HOME/.unsloth/llama.cpp/build/bin" \
           /opt/homebrew/bin /usr/local/bin; do
    [[ -n "$d" && -x "$d/$1" ]] && { echo "$d/$1"; return; }
  done
  command -v "$1" && return
  echo "Can't find $1. Install llama.cpp (Mac: brew install llama.cpp) or set LLAMA_BIN in config.local.sh" >&2
  return 1
}

need_jq() {
  command -v jq >/dev/null || { echo "This needs jq. Mac: brew install jq   Linux: sudo apt install jq" >&2; exit 1; }
}

# =============================================================================
#  PRESETS: pick a model and its load-time options.
#  Each preset sets:
#    MODEL   -hf "repo:QUANT"  (downloads on first use, cached afterwards), or
#            -m /path/to/file.gguf for a local file
#    CTX     context length in tokens (memory grows with this)
#    EXTRA   other llama-server flags for this model
#    SAMPLE  default sampling (the model card's recommended values)
#
#  Picking a QUANT ("UD-Q4_K_XL", "Q8_0", ...):
#    smaller number = smaller file + faster + slightly lower quality.
#    UD-* are Unsloth "Dynamic" quants (they keep important layers at higher precision).
#    Rule of thumb: Q8 is about lossless, Q6/Q5 are excellent, Q4_K_XL is the usual
#    sweet spot, Q3 and below lose quality. Full catalogue:
#    https://huggingface.co/unsloth  (open a repo, then "Files", to see the quants)
#
#  Rough size check: file size + KV cache + ~2 GB must fit in GPU memory:
#    Linux: ~94 GB (2 GPUs). Beyond that, "MoE offload" options spill into system RAM.
#    Mac:   by default macOS lets the GPU use ~75% of RAM: ~72 GB of 96. That can be raised
#           (README.md, "On the Mac"). There is no separate "RAM" to spill into, so a
#           model that doesn't fit needs a smaller quant.
#  Presets marked [Linux] are sized for the workstation and won't load on the Mac as written.
# =============================================================================
preset() {
  case "${1:-$DEFAULT_PRESET}" in

  # --- Your original command, as a preset (Qwen4 35B MoE, 3B active: fast) ------
  qwen4)            # ~62 GB file. [Linux] (Mac: only with the raised memory limit and a smaller -c)
    MODEL=(-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL)
    CTX=131072
    EXTRA=(--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
           --spec-type draft-mtp --spec-draft-n-max 2)
    SAMPLE=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;

  # Same model with a smaller quant: faster, leaves room for a bigger context.
  qwen4-q4)         # ~36 GB. Default on the Mac
    MODEL=(-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL)
    CTX=131072
    EXTRA=(--spec-type draft-mtp --spec-draft-n-max 2)
    SAMPLE=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;

  # --- Dense 27B: every weight is used for every token. Slower than MoE, often smarter per GB
  qwen38-27b)       # ~17 GB at Q4_K_XL, 31 GB at UD-Q8_K_XL
    MODEL=(-hf unsloth/Qwen3.8-27B-GGUF:UD-Q6_K_XL)
    CTX=131072
    EXTRA=()
    SAMPLE=(--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0)
    ;;

  # --- Google Gemma 4 ---------------------------------------------------------
  gemma4-moe)       # 26B MoE, 4B active: very fast. ~27 GB
    MODEL=(-hf unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q8_K_XL)
    CTX=131072
    EXTRA=()
    SAMPLE=(--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0)
    ;;
  gemma4-31b)       # dense 31B. ~27 GB at Q6
    MODEL=(-hf unsloth/gemma-4-31B-it-GGUF:UD-Q6_K_XL)
    CTX=65536
    EXTRA=()
    SAMPLE=(--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0)
    ;;

  # --- Coding model -----------------------------------------------------------
  coder)            # Qwen3-Coder 30B MoE. ~26 GB
    MODEL=(-hf unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q6_K_XL)
    CTX=131072
    EXTRA=(--spec-type ngram-simple)   # reuses repeated text as "free" draft tokens; good for code edits
    SAMPLE=(--temp 0.7 --top-p 0.8 --top-k 20 --repeat-penalty 1.05)
    ;;

  # --- OpenAI gpt-oss 20B (small, quick) ---------------------------------------
  gptoss20)         # ~13 GB
    MODEL=(-hf unsloth/gpt-oss-20b-GGUF:UD-Q8_K_XL)
    CTX=131072
    EXTRA=()
    SAMPLE=(--temp 1.0 --top-p 1.0 --top-k 0)
    ;;

  # --- Small and very fast: good for checking that everything works ---------
  small)            # Qwen3.5 9B, ~5 GB
    MODEL=(-hf unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL)
    CTX=32768
    EXTRA=()
    SAMPLE=(--temp 0.7 --top-p 0.8 --top-k 20)
    ;;

  # --- Big MoE that does NOT fully fit in VRAM: shows CPU/RAM offload -----------
  ornith-122b)      # 122B MoE. UD-Q4_K_XL is ~79 GB; too tight with a big context. [Linux]
    MODEL=(-hf unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL)
    CTX=65536
    # Put the expert weights of the first N layers in system RAM (CPU), the rest on GPU.
    # Raise N until it loads; lower it for more speed. --fit (on by default) also tries
    # to do this automatically.
    EXTRA=(--n-cpu-moe 8 -ctk q8_0 -ctv q8_0)
    SAMPLE=(--temp 0.7 --top-p 0.95 --top-k 40)
    ;;

  # --- A GGUF file you already have on disk ------------------------------------
  local)
    MODEL=(-m /path/to/your-model.gguf)
    CTX=32768
    EXTRA=()
    SAMPLE=()
    ;;

  # --- ANY Hugging Face GGUF repo: ./llm.sh serve hf user/repo-GGUF:QUANT ---
  hf)
    [[ -n "${2:-}" ]] || { echo "usage: $0 serve hf user/Repo-GGUF:QUANT"; exit 1; }
    MODEL=(-hf "$2")
    CTX=32768
    EXTRA=()
    SAMPLE=()        # empty: the server uses the model's built-in or llama.cpp defaults
    ;;

  *) echo "Unknown preset '$1'. Run: $0 presets"; exit 1 ;;
  esac
}

# =============================================================================
#  OPTIONS COMMON TO EVERY MODEL. Uncomment lines to experiment.
#  After changing anything here: stop the server (Ctrl-C) and run serve again.
# =============================================================================
common_server_opts() {
  OPTS=(
    --host "$HOST" --port "$PORT"
    -ngl all                 # put ALL layers on the GPUs (fastest). 'auto' lets llama.cpp decide.
    -c "$CTX"                # context window in tokens. Bigger uses more VRAM for the KV cache.
    --jinja                  # use the model's own chat template (on by default; harmless)
    --metrics                # enables http://127.0.0.1:8080/metrics (Prometheus counters)

    # ---- Multi-GPU (Linux: 2x RTX 8000 over NVLink; ignored on the Mac) ----
    # -sm layer              # DEFAULT: alternating layers on GPU0/GPU1. Robust, best for MoE.
    # -sm row                # split each weight matrix across both GPUs; NVLink helps.
                             #   Try it on DENSE models (qwen38-27b, gemma4-31b) and compare tok/s.
    # -sm tensor             # newer "tensor parallel" mode (EXPERIMENTAL). Worth a benchmark.
    # -sm none -mg 0         # one GPU only (GPU 0). Lets you run a second server on GPU 1:
                             #   CUDA_VISIBLE_DEVICES=1 ./llm.sh serve small  (change PORT too)
    # -ts 1,1                # how much goes to each GPU (e.g. -ts 3,2 to load GPU0 more)

    # ---- Memory / fitting ----------------------------------------------------
    # --fit off              # --fit is ON by default: it shrinks unset options to fit VRAM.
                             #   Turn it off to see exactly what YOUR settings need.
    # -ctk q8_0 -ctv q8_0    # KV cache in 8-bit: about half the memory of f16, tiny quality cost.
                             #   Lets you use about 2x the context. (q4_0 is smaller, more loss.)
    # -fa on                 # flash attention: 'auto' by default; works on Turing and Metal.
                             #   Needed for a quantized V cache (-ctv).
    # --cpu-moe              # put ALL MoE expert weights in RAM: huge models, slow
    # --n-cpu-moe 10         # experts of the first 10 layers in RAM (a partial offload)
    # --mlock                # pin the model in RAM so it never swaps (when using CPU offload)
    # --no-mmap              # read the whole file at start instead of memory-mapping it

    # ---- Throughput / latency ------------------------------------------------
    # -np 1                  # number of parallel chat "slots". 1 = all context for one user.
                             #   Default is auto. With -np 4 each slot gets CTX/4 unless --kv-unified.
    # -b 4096 -ub 1024       # bigger batches = faster PROMPT processing (long pastes) and more VRAM.
                             #   Defaults are -b 2048 -ub 512. Try -ub 1024 or 2048.
    # -t 12                  # CPU threads (matters only when part of the model is on the CPU)
    # --cache-ram 16384      # MiB of RAM for re-using prompt prefixes between requests

    # ---- Speculative decoding (faster generation, same output quality) ------
    # A small, fast predictor guesses the next few tokens and the big model checks them
    # in one pass. Watch "draft accepted" in chat.py stats; a low rate means no speedup.
    # --spec-type draft-mtp --spec-draft-n-max 2   # model's built-in MTP head (Qwen4, Gemma 4)
    # --spec-draft-n-max 3                          # draft more tokens (try 1-4)
    # --spec-type ngram-simple                      # no extra model; great when output repeats input
    # --spec-type draft-simple -hfd unsloth/Qwen3.5-0.8B-GGUF:Q8_0
                             # classic: a tiny model from the SAME family as the draft

    # ---- Thinking / reasoning models ------------------------------------------
    # --reasoning off              # turn off "thinking" for models that think (faster answers)
    # --reasoning-budget 2048      # cap thinking at N tokens
    # --reasoning-effort low       # for templates that support effort levels (e.g. gpt-oss)
    # --chat-template-kwargs '{"enable_thinking":false}'   # older Qwen-style switch

    # ---- Access ----------------------------------------------------------------
    # --api-key mysecret     # require a key (use it if you set HOST=0.0.0.0)
    # --no-webui             # disable the built-in browser chat UI
    # -a mymodel             # model name reported by the API
  )
}

# =============================================================================
#  Commands
# =============================================================================
cmd_serve() {
  preset "${1:-$DEFAULT_PRESET}" "${2:-}"
  common_server_opts
  local server; server=$(find_bin llama-server)
  local log="$LOG_DIR/server-$(date +%Y%m%d-%H%M%S).log"
  echo ">> llama-server  ${MODEL[*]}  ctx=$CTX"
  echo ">> API + web UI: http://$HOST:$PORT     log: $log"
  echo ">> First run downloads the model to $HF_HOME (this can take a while)."
  echo ">> Wait for 'server is listening', then run '$0 chat' in another window. Ctrl-C stops it."
  echo
  # Foreground. Prefer the background? Run it inside tmux (see the bottom of this file), or
  # replace the last line with:
  #   nohup "$server" ... > "$log" 2>&1 &
  "$server" "${MODEL[@]}" "${OPTS[@]}" "${EXTRA[@]}" "${SAMPLE[@]}" 2>&1 | tee "$log"
}

cmd_chat() {
  # All chat.py options:  python3 ./chat.py --help
  python3 "$SCRIPT_DIR/chat.py" --url "http://$HOST:$PORT" "$@"
  # Examples:
  #   ./llm.sh chat --temp 0.3 --system "You are a terse expert."
  #   ./llm.sh chat --no-think --max-tokens 512
}

cmd_ask() {
  python3 "$SCRIPT_DIR/chat.py" --url "http://$HOST:$PORT" --once "$*"
}

cmd_cli() {
  # llama-cli loads the model and chats directly, with no server and no client. The simplest way
  # to try a model, but you must restart it to change any setting.
  preset "${1:-small}" "${2:-}"
  "$(find_bin llama-cli)" "${MODEL[@]}" -ngl all -c "$CTX" "${EXTRA[@]}" "${SAMPLE[@]}" \
      --show-timings
      # -sys "You are a helpful assistant."   # system prompt
      # -mli                                  # multi-line input, for pasting long text (see llama-cli --help)
      # --reasoning off                       # no thinking
  # Inside llama-cli: type your message and press Enter. Ctrl-C interrupts a reply; Ctrl-D quits.
}

cmd_bench() {
  # llama-bench measures pure speed:
  #   pp512 = prompt processing (tokens/s reading your input)
  #   tg128 = text generation (tokens/s writing the answer; what you "feel")
  # It needs a local .gguf path. -hf files are cached under $HF_HOME/hub/models--*/snapshots/...
  local f="${1:-}"
  if [[ -z "$f" ]]; then
    echo "usage: $0 bench /path/to/model.gguf   (find paths with: $0 models)"; exit 1
  fi
  local split=()
  [[ $PLATFORM == linux ]] && split=(-sm layer,row)   # compare 2-GPU split modes in one run
  "$(find_bin llama-bench)" -m "$f" -ngl 999 -p 512,4096 -n 128 "${split[@]}"
      # Add any of these to the line above to compare settings:
      # -fa 0,1              # with and without flash attention
      # -ctk f16,q8_0 -ctv f16,q8_0
      # -ub 512,1024,2048    # micro-batch sweep (affects pp speed)
}

cmd_models() {
  # See README.md, "Reading 'llm.sh models'", for what each kind of file is.
  echo "== Hugging Face cache ($HF_HOME/hub): used by llama-server -hf, Unsloth Studio, Python"
  local d repo f rel tag path size
  [[ -d "$HF_HOME/hub" ]] || { echo "  (empty: nothing downloaded yet)"; }
  for d in "$HF_HOME"/hub/models--*/; do
    [[ -d "$d" ]] || continue
    d=${d%/}
    repo=$(basename "$d"); repo=${repo#models--}; repo=${repo/--//}
    printf '\n  %-50s %s total\n' "$repo" "$(du -shL "$d" 2>/dev/null | cut -f1)"
    # (portable: no GNU-only "find -printf", so this works on macOS too)
    find -L "$d/snapshots" -type f 2>/dev/null | sort |
    while read -r path; do
      size=$(wc -c < "$path" | tr -d ' ')
      rel=${path#"$d/snapshots/"}
      f=${rel#*/}                              # drop the snapshot hash folder
      case "$f" in
        *mmproj*)  tag="mmproj: image/audio add-on (not a model by itself)" ;;
        MTP/*|*mtp-*|*dflash*) tag="speculative-decoding helper (speed only)" ;;
        *-00001-of-*.gguf) tag="MAIN MODEL, part 1 (point -m here; other parts load automatically)" ;;
        *-of-*.gguf) tag="main model, later part" ;;
        *.gguf)    tag="MAIN MODEL" ;;
        *.safetensors) tag="weights, not GGUF (for transformers/vLLM, not llama.cpp)" ;;
        *)         tag="config / tokenizer" ;;
      esac
      printf '    %8.1f GB  %-60s %s\n' "$(awk "BEGIN{print $size/1e9}")" "$f" "$tag"
    done
  done
  echo
  echo "  Delete one:  rm -rf $HF_HOME/hub/models--<org>--<repo>   (or: hf cache rm model/<org>/<repo>)"
  if command -v ollama >/dev/null; then
    echo; echo "== Ollama (its own separate store and format)"; ollama list 2>/dev/null | sed 's/^/  /'
    echo "  Delete one:  ollama rm <name>"
  fi
  if [[ -x "$HOME/.lmstudio/bin/lms" ]]; then
    echo; echo "== LM Studio (its own separate store)"; "$HOME/.lmstudio/bin/lms" ls 2>/dev/null | sed -n '/^[A-Z]/,$p' | sed 's/^/  /'
  fi
}

cmd_find() {
  # Search Hugging Face for GGUF models.  e.g.  llm.sh find gemma   |  llm.sh find qwen unsloth
  local q="${1:-}" author="${2:-}"
  local url="https://huggingface.co/api/models?search=${q}%20GGUF&sort=downloads&direction=-1&limit=25"
  [[ -n "$author" ]] && url+="&author=$author"
  need_jq
  curl -s "$url" | jq -r '.[] | select(.id|test("GGUF";"i")) | "\(.downloads)\t\(.id)"' \
    | awk -F'\t' 'BEGIN{printf "%12s  %s\n","downloads","repo"} {printf "%12s  %s\n",$1,$2}'
  echo "Next: llm.sh quants <repo>   to see which quants exist and how big they are"
}

cmd_quants() {
  # List the quant choices in a GGUF repo, with total size (adds up split files).
  local repo="${1:?usage: llm.sh quants user/Repo-GGUF}"
  local base; base=$(basename "$repo"); base=${base%-GGUF}; base=${base%-gguf}
  need_jq
  curl -s "https://huggingface.co/api/models/$repo/tree/main?recursive=true" | jq -r --arg base "$base" '
    [ .[] | select(.path|endswith(".gguf")) | select(.path|test("mmproj|mtp-|dflash|MTP/")|not)
      | {q: (.path | if test("/") then split("/")[0]
                     else (sub("-0000[0-9]-of-.*";"") | sub("\\.gguf$";"")
                           | if startswith($base + "-") then .[($base|length)+1:] else split("-")|last end) end),
         s: .size} ]
    | group_by(.q) | map({q: .[0].q, gb: ((map(.s)|add)/1e9)}) | sort_by(.gb) | .[]
    | "\(.gb*10|floor/10) GB\t\(.q)"' | awk -F'\t' '{printf "%9s  %s\n",$1,$2}'
  echo
  if [[ $PLATFORM == mac ]]; then
    echo "Fits if size + context memory (a few GB to ~20 GB) < ~72 GB (the Mac's default GPU limit)."
  else
    echo "Fits fully on the GPUs if size + context memory (a few GB to ~20 GB) < ~94 GB."
  fi
  echo "Run it:  llm.sh serve hf $repo:<QUANT>      e.g.  llm.sh serve hf $repo:UD-Q4_K_XL"
}

cmd_status() {
  if curl -sf "http://$HOST:$PORT/health" >/dev/null; then
    echo "llama-server is UP at http://$HOST:$PORT"
    curl -s "http://$HOST:$PORT/v1/models" | python3 -c 'import sys,json; [print("  model:", m["id"]) for m in json.load(sys.stdin)["data"]]'
    curl -s "http://$HOST:$PORT/props" | python3 -c 'import sys,json; p=json.load(sys.stdin); print("  ctx per slot:", p.get("default_generation_settings",{}).get("n_ctx")); print("  slots:", p.get("total_slots"))' 2>/dev/null || true
  else
    echo "No llama-server responding on port $PORT"
  fi
  if [[ $PLATFORM == mac ]]; then
    local total limit
    total=$(( $(sysctl -n hw.memsize) / 1073741824 ))
    limit=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)
    echo "Mac: ${total} GB unified memory; GPU limit: $([[ $limit == 0 ]] && echo "macOS default (~75%)" || echo "$((limit/1024)) GB (raised)")"
    memory_pressure 2>/dev/null | tail -1
  else
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
  fi
  command -v ollama >/dev/null && { echo "Ollama models in memory:"; ollama ps 2>/dev/null | sed 's/^/  /'; }
  return 0
}

cmd_stop() { pkill -f "llama-server.*--port $PORT" && echo "stopped" || echo "nothing to stop"; }

cmd_studio() {
  # Unsloth Studio: web UI to download, chat with, and fine-tune models.
  # It only listens on localhost here (safer). View it from your laptop with an SSH tunnel:
  #     ssh -L 8888:localhost:8888 you@workstation      then open http://localhost:8888
  unsloth studio -H 127.0.0.1 -p 8888
  # unsloth studio -H 0.0.0.0 -p 8888      # what you ran before: open to the whole LAN
  # unsloth studio --parallel 1            # one chat slot = the full context for you
}

cmd_uchat() {
  # Unsloth's built-in terminal chat. Omit the model to pick from the ones you've downloaded.
  unsloth chat "$@"
  # Examples:
  #   unsloth chat unsloth/Qwen4-35B-A3B-GGUF --temperature 0.7 --max-seq-length 32768
  #   unsloth chat --system-prompt "Answer briefly." --max-new-tokens 512
  #   unsloth chat --help
}

cmd_presets() { sed -n '/^preset() {/,/^}/p' "$0" | grep -E '^  [a-z0-9-]+\)' | sed 's/)//'; }

case "${1:-help}" in
  serve)   shift; cmd_serve "$@" ;;
  chat)    shift; cmd_chat "$@" ;;
  ask)     shift; cmd_ask "$@" ;;
  cli)     shift; cmd_cli "$@" ;;
  bench)   shift; cmd_bench "$@" ;;
  models)  cmd_models ;;
  find)    shift; cmd_find "$@" ;;
  quants)  shift; cmd_quants "$@" ;;
  status)  cmd_status ;;
  stop)    cmd_stop ;;
  studio)  cmd_studio ;;
  uchat)   shift; cmd_uchat "$@" ;;
  presets) cmd_presets ;;
  *)       sed -n '2,45p' "$0" ;;
esac

# =============================================================================
#  WORKING OVER SSH (the workstation; on the Mac, just open two Terminal tabs)
# -----------------------------------------------------------------------------
#  1) tmux keeps the server running after you disconnect:
#        tmux new -s llm             # new session
#        ./llm.sh serve qwen4    # start the server
#        Ctrl-b then "               # split the window; in the new pane:
#        ./llm.sh chat
#        Ctrl-b d                    # detach (everything keeps running)
#        tmux attach -t llm          # come back later
#
#  2) Use a web UI (llama-server's own, or Unsloth Studio) from your laptop's browser
#     with an SSH tunnel. On your LAPTOP:
#        ssh -L 8080:localhost:8080 -L 8888:localhost:8888 you@workstation
#     then browse to http://localhost:8080 (llama-server) or http://localhost:8888 (Studio).
#     If you normally hop through another machine:  ssh -J you@jumphost -L ... you@workstation
#
#  3) Other OpenAI-compatible tools on your laptop (through the tunnel) can use:
#        base_url = http://localhost:8080/v1     api_key = anything (unless --api-key is set)
#
#  A SIMPLE TESTING ROUTINE
#   * Keep the prompts the same between runs. Write 3-5 test prompts that matter to you and
#     paste the same ones each time.
#   * SPEED: watch gen tok/s in chat.py (generation) and prompt tok/s (reading input).
#     Change one load-time option at a time (quant, -sm, -ctk/-ctv, spec-type...).
#   * QUALITY: in chat.py, /temp 0.3 vs /temp 1.0, /think off vs on, then /retry to
#     regenerate the same answer with new settings.
#   * Live GPU memory and use (another pane): Linux: nvidia-smi -l 2
#     Mac: Activity Monitor > Window > GPU History, or "brew install macmon" then: macmon
# =============================================================================
