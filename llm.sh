#!/usr/bin/env bash
# =============================================================================
#  llm.sh: ONE script to run local LLMs with llama.cpp, Ollama, LM Studio, MLX and Unsloth.
#
#  THE IDEA
#   All of these tools do the same two things: they load a model into GPU memory, and they
#   offer it at a local web address that speaks the same language (an "OpenAI-compatible
#   API"). A tool that does this is called a BACKEND here. So the routine never changes:
#
#     1)  ./llm.sh serve ...    load a model with ONE backend (table below)
#     2)  ./llm.sh chat         talk to it. It finds whichever backend has a model loaded.
#     3)  ./llm.sh stop         unload everything and free the GPU memory
#
#  STEP 1: PICK A BACKEND
#     ./llm.sh serve [preset]           llama.cpp    Most control and the best speed stats. Uses
#                                                    the PRESETS in this file (./llm.sh presets).
#                                                    Stays in the foreground: chat from a 2nd window.
#     ./llm.sh serve hf <repo>:<quant> [context]
#                                       llama.cpp    Any GGUF model on Hugging Face, no preset needed.
#                                                    context = how many tokens it can hold (default 32768).
#     ./llm.sh serve ollama <model>     Ollama       Easiest. Model names: ollama list
#     ./llm.sh serve lmstudio <model>   LM Studio    Model names: lms ls
#     ./llm.sh serve mlx <hf-repo>      MLX          Mac only (Apple's own format). Foreground.
#     ./llm.sh studio [preset] [--lan]  Unsloth Studio: a web page with its own chat (and fine-tuning).
#                                                    With a preset, that model and its settings are loaded
#                                                    for you; without one, you pick a model in the browser.
#                                                    --lan lets other devices on your network open it
#                                                    (http://<this machine>:8888). Not for confidential data.
#   No server at all, for a quick try:
#     ./llm.sh cli [preset]             llama.cpp's llama-cli, chatting directly in this window
#     ./llm.sh uchat [hf-model]         Unsloth's terminal chat ("unsloth chat")
#
#  STEP 2: TALK TO IT
#     ./llm.sh chat                     chat with whatever is loaded (chat.py, with speed stats)
#     ./llm.sh chat ollama [model]      name the backend yourself (llama, ollama, lmstudio, mlx)
#     ./llm.sh chat --resume [name]     continue a saved chat (chat-<name>.json; no name = the
#                                       last one used). It is saved again after every reply
#     ./llm.sh ask "question"           one question, one answer, then exit
#     ./llm.sh tavern                   SillyTavern: a chat page in the browser with characters,
#                                       saved chats and memory. It talks to whichever backend has
#                                       a model loaded, and tells you the address to give it
#     ./llm.sh image                    ComfyUI: the server that makes pictures (the texting app
#                                       sends it jobs). "image install" and "image download" set
#                                       it up; "image models" lists its files. See cmd_image()
#     ./llm.sh voice say|hear           speech for the texting app's voice notes: words to sound, and
#                                       sound to words ("voice download" first, one time)
#     ./llm.sh voice breeze|chatterbox  two more models that speak, to compare with the first
#                                       ("voice install breeze" or "... chatterbox" first, one time)
#     ./llm.sh face                     the model that draws a talking face for the texting app's
#                                       calls ("face install" first, one time). See cmd_face()
#     a browser at http://127.0.0.1:8080   llama.cpp only: llama-server's own chat page. It uses
#                                       the preset's settings (SSH tunnel: bottom of this file)
#
#  STEP 3: LOOK AROUND, CLEAN UP
#     ./llm.sh status                   what is running or loaded in each backend; GPU memory
#     ./llm.sh stop [backend]           unload models and free the GPUs (no name = all backends,
#                                       Unsloth Studio and ComfyUI included). "stop tavern" stops
#                                       SillyTavern, "stop image" just ComfyUI
#     ./llm.sh presets                  the llama.cpp presets: name, model, context size, notes
#     ./llm.sh models                   every model on disk, in all three stores, with sizes
#     ./llm.sh find <words>             search Hugging Face for GGUF models (--new: newest first,
#                                       --liked: most liked first; several words go in quotes)
#     ./llm.sh quants <repo>            list a repo's quants and their sizes
#     ./llm.sh download <repo>[:QUANT]  download a model into the Hugging Face cache, without
#                                       starting a server (add --dry-run to see sizes first)
#     ./llm.sh bench <file.gguf>        measure raw speed (tokens/sec) with llama-bench
#     ./llm.sh update-llama             update llama.cpp itself (the copy built from source in
#                                       ~/llama.cpp): build the newest version, test it, and keep
#                                       the previous one. --check only looks; --back goes back
#
#  GOOD TO KNOW
#   * Load ONE big model at a time. Two backends that both hold a model fight over GPU memory.
#   * Presets belong to llama.cpp only. Ollama and LM Studio keep their own model lists and
#     settings, so you give them a model name instead of a preset.
#   * Everything listens on 127.0.0.1 only: nothing is reachable from other computers, except
#     through an SSH tunnel (bottom of this file) or when you ask for it with "studio --lan".
#   * With llama.cpp, settings fall into two kinds:
#       LOAD-TIME (need a server restart): model, quant, context size (-c), GPU split,
#         KV-cache type, speculative decoding, batch sizes.
#       PER-REQUEST (change any time inside the chat): temp, top_p, top_k, min_p, repeat
#         penalties, max tokens, thinking on/off, system prompt.
#     The --temp/--top-p/... flags given to the server are only DEFAULTS.
#   * Works on both machines (it detects which one it's on). Per-machine settings go in
#     config.local.sh (copy config.local.sh.example). More help: README.md, and the notes on
#     SSH and tmux at the bottom of this file.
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
PORT=8080        # llama-server (llama.cpp)

# The other backends, each on its own port so they never collide with llama-server.
OLLAMA_PORT=11434       # Ollama's standard port
OLLAMA_KEEP_ALIVE=30m   # how long "serve ollama" keeps the model in memory before the first chat
LMS_PORT=1234           # LM Studio's standard port
LMS_CTX=""              # LM Studio context length in tokens; empty = LM Studio's own default
MLX_PORT=8081           # mlx_lm.server (Mac). Its own default, 8080, would clash with llama-server.
STUDIO_PORT=8888        # Unsloth Studio's web page
TAVERN_PORT=8000        # SillyTavern's web page (its standard port)
TAVERN_DIR="$HOME/SillyTavern"   # where SillyTavern was cloned (the folder with server.js)

# ComfyUI: the server that makes pictures ("./llm.sh image"). Linux only here.
COMFY_DIR="$HOME/ComfyUI"   # where ComfyUI was cloned (the folder with main.py)
COMFY_PORT=8188             # ComfyUI's standard port
COMFY_GPU=1                 # which graphics card it uses (0 = the first). One card is enough, and
                            # pinning it keeps it out of the way of the other card
COMFY_TAG=v0.49.3           # the ComfyUI release "image install" fetches. Move to a newer one on purpose:
                            # between releases, node names and settings can change
COMFY_TORCH="torch==2.15.0" # PyTorch for it, from the index below (cu132 = built for CUDA 13.2; the
COMFY_TORCH_INDEX="https://download.pytorch.org/whl/cu132"   # wheel brings its own CUDA files)
COMFY_WORK=""               # where ComfyUI keeps uploads, results and its own notes while running.
                            # Empty = /dev/shm/comfy-<you>: memory only, gone at reboot, so pictures
                            # are kept by the program that asked for them and nowhere else
# The model files "image download" fetches into the Hugging Face cache and links into ComfyUI:
# "<repo> <file>" per line. Qwen-Image 2.1 Turbo makes a picture from words and up to 10 reference
# pictures; Krea 2 Turbo makes one from words only, with a slightly more phone-like look.
# The int8 files are the kind that run fast on these 2018-generation cards (see README).
COMFY_FILES="Comfy-Org/Qwen-Image-2.1 diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors
Comfy-Org/Qwen-Image-2.1 text_encoders/qwen3vl_8b_int8_convrot.safetensors
Comfy-Org/Qwen-Image-2.1 vae/qwen_image_2.1_vae_bf16.safetensors
Comfy-Org/Krea-2 diffusion_models/krea2_turbo_int8_convrot.safetensors
Comfy-Org/Krea-2 text_encoders/qwen3vl_4b_int8_convrot.safetensors
Comfy-Org/Krea-2 vae/qwen_image_vae.safetensors"
# What "image files" and "image get" accept as a repository and as a file in it. Letters, digits,
# dot, dash and underscore only: these words end up in a web address and in a file name.
# Voices (cmd_voice): two small llama-servers of their own, beside the chat model's.
VOICE_SAY_PORT=8181         # the one that speaks: words in, sound out
VOICE_HEAR_PORT=8182        # the one that listens: sound in, words out
VOICE_IDLE=600              # seconds without work after which each gives its memory back
VOICE_SAY="ggml-org/VoxCPM2-GGUF VoxCPM2-BF16.gguf mmproj-VoxCPM2-BF16.gguf"                              # 5.0 GB, Apache 2.0
VOICE_HEAR="ggml-org/Qwen3-ASR-0.6B-GGUF Qwen3-ASR-0.6B-Q8_0.gguf mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"        # 1.0 GB, Apache 2.0
# Two more that speak, to compare with VoxCPM2. They are Python programs and cannot run in
# llama-server: each has a folder of its own under VOICE_DIR ("voice install <name>") and is
# put behind the same kind of address by voice_server.py, which has the details.
VOICE_DIR="$HOME/voice-engines"
VOICE_BREEZE_PORT=8183
VOICE_CHATTERBOX_PORT=8184
VOICE_BREEZE_REPO="BreezeBlue/Breeze-TTS-2"       # 7.2 GB. Its weights are for research and NON-COMMERCIAL use only
VOICE_BREEZE_CODE="https://github.com/breezeblue-ai/breeze-tts.git"    # the maker's code, Apache 2.0 ...
VOICE_BREEZE_COMMIT=a43d19e718b322e1cb3b2aa66f6d37d7945f4b21          # ... at the commit that was tried here
VOICE_BREEZE_NEEDS="torch==2.9.1 torchaudio==2.9.1 qwen-tts==0.1.1 transformers==4.57.3 huggingface-hub>=0.34 numpy>=2.0 soundfile>=0.13"
# The kind of numbers Breeze calculates with. Measured on the two RTX 8000 cards (24 Dec 2026):
#   float32   16 GB, about 2 s of work for a second of sound, told how to say it or not
#   bfloat16   8 GB (the maker's own choice), the same speed plain, but 5.5 s for a second of
#             sound when it is told how to say it: these cards have no bfloat16 of their own
#   float16   does not work: the numbers overflow and the clip fails
# auto = float32 when the freest card has 18 GB to spare at the moment the model is loaded,
# bfloat16 when it has not. Or name one of the two to have it always.
VOICE_BREEZE_NUMBERS=auto
# Breeze's fast paths (its maker's "--fast-all": the model's steps are recorded once and replayed).
# Counted on the two RTX 8000 cards, 29 Dec 2026, eight sentences of a call in an invented voice:
#   usual   1.86 s of work for a second of sound, the first sound after 0.39 s, 15 GB
#   fast    0.91 s of work for a second of sound, the first sound after 0.19 s, 24 GB (float32 numbers);
#           the same words (16 clips of 16). A load then takes about a minute (55 to 98 s in six
#           loads; the longest the first time ever, while it compiles: kept in $VOICE_DIR/breeze/compiled).
# So only the fast paths make sound quicker than it is played: a sentence of a call can then be
# heard while it is made. auto = when a request asks for them (the texting app's calls do, its
# voice notes do not) and a card has 24.6 GB to spare; the model is then loaded again that way.
# on = always (it loads that way from the start); off = never.
VOICE_BREEZE_FAST=auto
VOICE_CHATTERBOX_REPO="ResembleAI/chatterbox-turbo"   # 3.8 GB, MIT. About 3 GB of a card while it works
VOICE_CHATTERBOX_NEEDS="chatterbox-tts==0.1.7 setuptools<81"   # setuptools: its watermark part needs pkg_resources
# A face (cmd_face): the model that draws a talking face for the texting app's calls
# (SoulX-FlashHead Lite). Everything of it is in ONE folder: its maker's code, a Python of its own
# and the model's files (16 GB). The code runs shut in a box that sees that folder and the graphics
# cards and nothing else, with no network, and is asked through a socket file in the folder, not a
# port. face_server.py has the details.
FACE_DIR="$HOME/face-trial/flashhead"   # where the trial of 28 Dec 2026 put it; "face install" makes it if it is not there
FACE_IDLE=600               # seconds without work after which it ends and gives its memory back (about 6 GB)
FACE_CODE="https://github.com/Soul-AILab/SoulX-FlashHead"       # the maker's code, Apache 2.0 ...
FACE_COMMIT=8ca0f753181ec972eb6eff8455638f0878a74317            # ... at the commit that was tried here
FACE_REPO="Soul-AILab/SoulX-FlashHead-1_3B"     # the model: 7.8 GB with the two parts below, all in the data-only format
FACE_LISTENER_REPO="facebook/wav2vec2-base-960h"                # the part that reads the sound (Apache 2.0)
FACE_TORCH="torch==2.7.1 torchvision==0.22.1"                   # the versions the maker names, for CUDA 12.8
FACE_TORCH_INDEX="https://download.pytorch.org/whl/cu128"
# The kind of numbers it calculates with. Its makers ship bfloat16, which these cards of 2018 do
# slowly: 6 pictures a second. float16 gives 50 (25 are needed), and as proper a picture.
FACE_NUMBERS=float16
COMFY_REPO_OK='^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$'
COMFY_FILE_OK='^[A-Za-z0-9][A-Za-z0-9._/-]*[.]safetensors$'
# Civitai (https://civitai.com): the other large site for image models and add-ons. "image get
# <kind> civitai <number>" fetches from there; the number is a "model version id" (in a model
# page's address after modelVersionId=, or in the page's details). Some files can be fetched by
# anyone; for the others the site wants to know who asks. Then make a token on your account page
# there (https://civitai.com/user/account, "API Keys") and put it in config.local.sh:
#     CIVITAI_TOKEN="..."
# It is sent to civitai.com only, as a header, and never printed. config.local.sh is not in git.
CIVITAI_TOKEN=""
CIVITAI_SITE="https://civitai.com"     # the site's address; the token is sent here and nowhere else
CIVITAI_DIR="$HOME/.cache/civitai"     # where files fetched from Civitai are kept (linked into ComfyUI)
CIVITAI_ID_OK='^[0-9]{1,12}$'

if [[ $PLATFORM == mac ]]; then
  DEFAULT_PRESET=qwen4-q4      # the 62 GB Q8 needs the GPU memory limit raised (see README)
else
  DEFAULT_PRESET=qwen4
fi
LLAMA_BIN=""      # folder with llama-server/llama-cli; empty = search the usual places (below)
LLAMA_SRC="${LLAMA_SRC:-$HOME/llama.cpp}"   # llama.cpp's source, if you build it yourself ("update-llama" updates it)
LLAMA_TEST_GGUF=""  # a small .gguf file that "update-llama" loads to test a new build; empty = look for one
HF_CLI=""         # Hugging Face's "hf" tool, for "download"; empty = search the usual places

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

# ---------- the backends: is each one up, and what has it loaded? ---------------
# Every backend answers plain HTTP on this machine, so "is it up?" is a quick curl.
# "-m 2" = give up after 2 seconds, "-sf" = print nothing and fail on an error.
OLLAMA_URL="http://127.0.0.1:$OLLAMA_PORT"
LMS_URL="http://127.0.0.1:$LMS_PORT"
MLX_URL="http://127.0.0.1:$MLX_PORT"

# SillyTavern is a FRONT END, not a backend: it loads no model and uses no GPU memory. Its
# /version page names it, which tells it apart from anything else that might be on that port.
comfy_up() { curl -sf -m 2 "http://127.0.0.1:$COMFY_PORT/system_stats" 2>/dev/null | grep -q comfyui_version; }
comfy_clear() {   # throw away ComfyUI's working copies of uploads and results (the three folders it was given)
  local work; work=$(comfy_work)
  [[ -d "$work" ]] && rm -rf "$work/input" "$work/output" "$work/temp"
  return 0
}
comfy_work() { if [[ -n "$COMFY_WORK" ]]; then echo "$COMFY_WORK"; elif [[ -d /dev/shm ]]; then echo "/dev/shm/comfy-$(id -un)"; else echo "${TMPDIR:-/tmp}/comfy-$(id -un)"; fi; }
tavern_up() { curl -sf -m 2 "http://127.0.0.1:$TAVERN_PORT/version" 2>/dev/null | grep -q SillyTavern; }

is_backend() { case "${1:-}" in llama|ollama|lmstudio|mlx) return 0 ;; esac; return 1; }

# LM Studio's command-line tool. It is often not on the PATH, so look in its home too.
lms_bin() {
  if [[ -x "$HOME/.lmstudio/bin/lms" ]]; then echo "$HOME/.lmstudio/bin/lms"; return; fi
  command -v lms 2>/dev/null
}

llama_up()  { curl -sf -m 2 "http://$HOST:$PORT/health" >/dev/null 2>&1; }
# llama-server only answers once its model is loaded. Before that (downloading, loading) the
# process exists but "up" is false, so look for the process too.
llama_starting() { pgrep -f "llama-server.*--port $PORT" >/dev/null 2>&1; }
ollama_up() { curl -sf -m 2 "$OLLAMA_URL/api/version"   >/dev/null 2>&1; }
lms_up()    { curl -sf -m 2 "$LMS_URL/v1/models"        >/dev/null 2>&1; }
mlx_up()    { curl -sf -m 2 "$MLX_URL/v1/models"        >/dev/null 2>&1; }
studio_up() { curl -sf -m 2 "http://127.0.0.1:$STUDIO_PORT/api/health" >/dev/null 2>&1; }

# Names of the models a backend has in memory right now, one per line (nothing = none).
# Ollama is a service that is always running, so "up" tells you little: what matters is
# whether a model is loaded. The same goes for LM Studio's background helper.
ollama_loaded() {
  curl -sf -m 2 "$OLLAMA_URL/api/ps" 2>/dev/null | python3 -c '
import sys, json
for m in json.load(sys.stdin).get("models", []):
    print(m["name"])' 2>/dev/null || true
}
lms_loaded() {   # chat models only: an embedding model can't hold a conversation
  local lms; lms=$(lms_bin) || return 0
  "$lms" ps --json 2>/dev/null | python3 -c '
import sys, json
for m in json.load(sys.stdin):
    if m.get("type", "llm") == "llm":
        print(m["identifier"])' 2>/dev/null || true
}
# mlx_lm.server is started with "--model NAME"; read NAME back from the process list.
mlx_model() {
  ps -axo command 2>/dev/null | grep '[m]lx_lm.server' | sed -n 's/.*--model \([^ ]*\).*/\1/p' | head -1 || true
}

# Which backend should "chat" and "ask" talk to? The first one that has a model ready.
detect_backend() {
  if llama_up; then echo llama; return; fi
  if mlx_up;   then echo mlx; return; fi
  if [[ -n "$(ollama_loaded)" ]]; then echo ollama; return; fi
  if lms_up && [[ -n "$(lms_loaded)" ]]; then echo lmstudio; return; fi
  return 0
}

# Two big models at once fight over GPU memory (the second one loads slowly, or partly on the
# CPU). Before loading with one backend, say so if another one already holds a model.
warn_if_busy() {   # $1 = the backend about to be used
  local me="$1" busy="" m
  if [[ $me != llama ]] && { llama_up || llama_starting; }; then busy+="     llama-server on port $PORT        free it:  $0 stop llama"$'\n'; fi
  if [[ $me != mlx ]] && mlx_up; then    busy+="     MLX server on port $MLX_PORT          free it:  $0 stop mlx"$'\n'; fi
  if [[ $me != studio ]] && studio_up; then
    busy+="     Unsloth Studio on port $STUDIO_PORT (it may hold a model)   free it:  $0 stop studio"$'\n'
  fi
  if [[ $me != ollama ]]; then
    m=$(ollama_loaded | tr '\n' ' ')
    [[ -n "$m" ]] && busy+="     Ollama: $m      free it:  $0 stop ollama"$'\n'
  fi
  if [[ $me != lmstudio ]]; then
    m=$(lms_loaded | tr '\n' ' ')
    [[ -n "$m" ]] && busy+="     LM Studio: $m      free it:  $0 stop lmstudio"$'\n'
  fi
  if [[ -n "$busy" ]]; then
    echo "!! Another backend already has a model in memory:"
    printf '%s' "$busy"
    echo "   Loading a second big model makes both slow. Continuing anyway; Ctrl-C to cancel."
    echo
  fi
  return 0
}

need_jq() {
  command -v jq >/dev/null || { echo "This needs jq. Mac: brew install jq   Linux: sudo apt install jq" >&2; exit 1; }
}

# =============================================================================
#  PRESETS: pick a model and its load-time options. For llama.cpp only ("serve" and "cli").
#  Ollama and LM Studio keep their own model lists, so they take a model name instead.
#  The comment after each name is what "./llm.sh presets" prints as the note.
#  Each preset sets:
#    MODEL   -hf "repo:QUANT"  (downloads on first use, cached afterwards), or
#            -m /path/to/file.gguf for a local file
#    CTX     context length in tokens (memory grows with this)
#    EXTRA   other llama-server flags for this model
#    SAMPLE  default sampling (the model card's recommended values)
#    SYSTEM_FILE  (optional) a text file holding the system prompt: the standing instructions
#            or persona. "serve" tells you the chat command that sends it; "cli" loads it itself.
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
  SYSTEM_FILE=""    # optional: a text file with the system prompt for this preset (see "creative")
  case "${1:-$DEFAULT_PRESET}" in

  # --- Your original command, as a preset (Qwen4 35B MoE, 3B active: fast) ------
  qwen4)            # ~62 GB file. [Linux] (Mac: only with the raised memory limit and a smaller -c)
    MODEL=(-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL)
    CTX=131072
    EXTRA=(--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
           --spec-type draft-mtp --spec-draft-n-max 2)
    SAMPLE=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  # --- Persona / role-play chat: the same model as qwen4, tuned for lively, varied replies.
  # Settings suggested by Qwen4 itself for a flirtatious direct-message chat with an imaginary
  # partner. The thinking behind them:
  #   * top-k and top-p are switched off, so no word is ruled out just for being unusual;
  #   * min-p then removes only the really unlikely words (below 5% of the top choice);
  #   * DRY ("don't repeat yourself") penalizes re-using whole phrases from earlier in the
  #     chat, which is what makes long role-play go stale. It replaces the older repeat penalty.
  creative)         # Qwen4 Q8 for persona chat: loose sampling + DRY anti-repetition. Persona text: rp.txt
    MODEL=(-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL)
    CTX=32768
    EXTRA=(
      -fa on -ctk q8_0 -ctv q8_0     # context memory in 8-bit instead of 16 (needs flash attention on)
      -np 1                          # one conversation at a time, so it gets the whole context
      # Not in Qwen4's list, but worth trying (remove the "#" to switch one on):
      # --spec-type draft-mtp --spec-draft-n-max 2   # faster replies, same quality (as in "qwen4")
      # --reasoning off              # no "thinking" before each reply: quicker, more like a real DM
    )
    SAMPLE=(
      --temp 1.0
      --top-k 0 --top-p 1.0          # 0 and 1.0 mean "off"
      --min-p 0.05
      --dry-multiplier 0.7 --dry-base 1.75 --dry-allowed-length 2
      --repeat-penalty 1.0 --repeat-last-n 512     # 1.0 = off, so the 512 has no effect (see next line)
      # --dry-penalty-last-n 512     # how far back DRY looks for repeats (default: only 64 tokens)
    )
    # The persona ("system prompt") is a plain text file next to llm.sh. llama-server has no
    # option to load one, so the chat sends it:  ./llm.sh chat --system-file rp.txt
    SYSTEM_FILE=rp.txt
    ;;

  creativea)         # Qwen4 Q8 for persona chat: loose sampling + DRY anti-repetition. Persona text: rp.txt
    MODEL=(-hf huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF )
    CTX=32768
    EXTRA=(
      -fa on -ctk q8_0 -ctv q8_0     # context memory in 8-bit instead of 16 (needs flash attention on)
      -np 1                          # one conversation at a time, so it gets the whole context
      # Not in Qwen4's list, but worth trying (remove the "#" to switch one on):
      # --spec-type draft-mtp --spec-draft-n-max 2   # faster replies, same quality (as in "qwen4")
      # --reasoning off              # no "thinking" before each reply: quicker, more like a real DM
    )
    SAMPLE=(
      --temp 1.0
      --top-k 0 --top-p 1.0          # 0 and 1.0 mean "off"
      --min-p 0.05
      --dry-multiplier 0.7 --dry-base 1.75 --dry-allowed-length 2
      --repeat-penalty 1.0 --repeat-last-n 512     # 1.0 = off, so the 512 has no effect (see next line)
      # --dry-penalty-last-n 512     # how far back DRY looks for repeats (default: only 64 tokens)
    )
    # The persona ("system prompt") is a plain text file next to llm.sh. llama-server has no
    # option to load one, so the chat sends it:  ./llm.sh chat --system-file rp.txt
    SYSTEM_FILE=rp.txt
    ;;

  creativeo)         # using Obliteratus
    MODEL=(-hf OBLITERATUS/Qwen4-35B-A3B-OBLITERATED-GGUF  )
    CTX=32768
    EXTRA=(
      -fa on -ctk q8_0 -ctv q8_0     # context memory in 8-bit instead of 16 (needs flash attention on)
      -np 1                          # one conversation at a time, so it gets the whole context
      # Not in Qwen4's list, but worth trying (remove the "#" to switch one on):
      # --spec-type draft-mtp --spec-draft-n-max 2   # faster replies, same quality (as in "qwen4")
      # --reasoning off              # no "thinking" before each reply: quicker, more like a real DM
    )
    SAMPLE=(
      --temp 1.0
      --top-k 0 --top-p 1.0          # 0 and 1.0 mean "off"
      --min-p 0.05
      --dry-multiplier 0.7 --dry-base 1.75 --dry-allowed-length 2
      --repeat-penalty 1.0 --repeat-last-n 512     # 1.0 = off, so the 512 has no effect (see next line)
      # --dry-penalty-last-n 512     # how far back DRY looks for repeats (default: only 64 tokens)
    )
    # The persona ("system prompt") is a plain text file next to llm.sh. llama-server has no
    # option to load one, so the chat sends it:  ./llm.sh chat --system-file rp.txt
    SYSTEM_FILE=rp.txt
    ;;


  # --- Mistral 5 Nano ("NemoChonk"): 95B MoE, 7B active. Needs a llama.cpp from 17 Dec 2026
  # or later (./llm.sh update-llama). Both presets are set up for persona chat, like "creative":
  #   * Sampling is what Mistral recommends for this model at every thinking level (temp 1.0,
  #     top-p 1.0, min-p 0.005), plus DRY against phrases repeating in a long chat. DRY looks
  #     back 2048 tokens here; its default of 64 is too short to notice a phrase from earlier.
  #   * Context is cheap for this model: only 8 of its 40 layers keep a per-token memory, about
  #     1 GB per 128k tokens. So it gets 128k, with no need for the 8-bit cache "creative" uses.
  #   * Thinking: it always thinks before a reply. There are three levels (low, high, max) and
  #     no "off". Left at the model's default (high) here, so a chat program can choose per
  #     request; the texting app's "thinking off" asks for "low". For low all the time, add:
  #       --reasoning-effort low
  #   * Picture reading is on: the model's add-on file for it (3.4 GB, "mmproj") is loaded with
  #     the model, so the texting app can show it photos. To leave it out and save the memory,
  #     add the line  --no-mmproj  to EXTRA.
  #   * --spec-type draft-mtp: the model's own next-few-tokens guesser, for speed. Same output.
  #     If replies are not faster with it (compare tok/s in chat.py), take the line out.
  mistral5)         # Mistral 5 Nano Q4, ~53 GB, for persona chat: maker's sampling + DRY. Persona text: rp.txt
    MODEL=(-hf unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q4_K_XL)
    CTX=131072
    EXTRA=(
      -np 1                          # one conversation at a time, so it gets the whole context
      --spec-type draft-mtp          # fetches a 3.5 GB helper file from the same repo on first use
      # Unsloth's chat template, with one line added so long chats don't wait before each reply
      # (the reason is written at the top of that file). "mistral5a" has a different template
      # inside it, which doesn't have the problem.
      --chat-template-file "$SCRIPT_DIR/templates/mistral5-unsloth.jinja"
    )
    SAMPLE=(
      --temp 1.0
      --top-k 0 --top-p 1.0          # 0 and 1.0 mean "off"
      --min-p 0.005
      --dry-multiplier 0.7 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 2048
    )
    SYSTEM_FILE=rp.txt
    ;;
  # The same model with its refusals removed ("abliterated") by the Heretic method: the edit
  # is chosen to change the model's other behaviour as little as possible, and this one
  # publishes its measurements (model card on Hugging Face). MXFP4_MOE keeps the experts in
  # Mistral's own 4-bit format, so it is the counterpart of the Q4 above, not a smaller copy.
  mistral5a)        # Mistral 5 Nano abliterated (Heretic), ~55 GB, for persona chat. Persona text: rp.txt
    MODEL=(-hf synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF:MXFP4_MOE)
    CTX=131072
    EXTRA=(
      -np 1
      --spec-type draft-mtp          # built into this file: nothing extra to fetch
    )
    SAMPLE=(
      --temp 1.0
      --top-k 0 --top-p 1.0
      --min-p 0.005
      --dry-multiplier 0.7 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 2048
    )
    SYSTEM_FILE=rp.txt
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
  local)            # a .gguf file already on disk. Edit the path in llm.sh first.
    MODEL=(-m /path/to/your-model.gguf)
    CTX=32768
    EXTRA=()
    SAMPLE=()
    ;;

  # --- ANY Hugging Face GGUF repo: ./llm.sh serve hf user/repo-GGUF:QUANT ---
  hf)               # any GGUF repo on Hugging Face:  serve hf user/Repo-GGUF:QUANT [context]
    [[ -n "${2:-}" && "${2:-}" != -* ]] || { echo "usage: $0 serve hf user/Repo-GGUF:QUANT [context size in tokens]"; exit 1; }
    MODEL=(-hf "$2")
    CTX=32768
    if [[ -n "${3:-}" ]]; then        # an optional third word: the context size
      case "$3" in
        *[!0-9]*) echo "The context size must be a whole number of tokens, such as 65536 (got '$3')."; exit 1 ;;
      esac
      CTX=$3
    fi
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
  # The first word picks the backend. Anything else is a llama.cpp preset name.
  case "${1:-}" in
    ollama)   shift; serve_ollama "$@" ;;
    lmstudio) shift; serve_lmstudio "$@" ;;
    mlx)      shift; serve_mlx "$@" ;;
    llama)    shift; serve_llama "$@" ;;
    *)        serve_llama "$@" ;;
  esac
}

# Runs beside llama-server while it starts (the "&" above puts it in the background) and says
# what is going on: how the download is doing, then when the model is ready to use.
# It is a few lines of Python because that makes the Hugging Face size lookup easy. It ends by
# itself when the server is ready, or when llm.sh ends (Ctrl-C).
#   $1 = Hugging Face repo ("" for a local file)   $2 = that repo's blobs folder in the cache
#   $3 = the chat command to suggest once the model is ready
watch_startup() {
  # "exec" replaces this background copy of the shell with Python, so Python's parent is
  # llm.sh itself ($$) and it can notice when llm.sh ends.
  exec python3 - "$1" "$2" "http://$HOST:$PORT/health" "$$" "$3" <<'PY'
import glob, json, os, sys, time, urllib.request
repo, blobs, health, parent, chatcmd = sys.argv[1:6]

def expected_sizes():
    """Ask Hugging Face how big each file in the repo is. Files in the cache are named by
    their checksum ("oid"), so this maps checksum -> size in bytes. Empty if it can't tell."""
    try:
        req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true")
        if os.environ.get("HF_TOKEN"):
            req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
        with urllib.request.urlopen(req, timeout=10) as r:
            return {f["lfs"]["oid"]: f["size"] for f in json.load(r) if f.get("lfs")}
    except Exception:
        return {}

sizes = None; last = None; downloading = False
while True:
    time.sleep(10)
    if os.getppid() != int(parent):          # llm.sh is gone (Ctrl-C, or the server failed)
        break
    try:
        urllib.request.urlopen(health, timeout=2)     # answers "ok" once the model is loaded
        print(f"\n>> READY. The model is loaded. In another window:  {chatcmd}", flush=True)
        print(f">>        Or chat in a browser:  {health.rsplit('/', 1)[0]}\n", flush=True)
        break
    except Exception:
        pass
    # Files still on their way are called <checksum>.downloadInProgress
    parts = glob.glob(os.path.join(blobs, "*.downloadInProgress")) if repo else []
    if not parts:
        if downloading:
            print(">> Download finished. Now loading the model into GPU memory...", flush=True)
            downloading = False
        continue
    downloading = True
    if sizes is None:
        sizes = expected_sizes()
    done = sum(os.path.getsize(p) for p in parts)
    total = sum(sizes.get(os.path.basename(p).split(".")[0], 0) for p in parts)
    now = time.time()
    rate = (done - last[0]) / (now - last[1]) if last else None   # bytes per second; None = first look
    last = (done, now)
    msg = f">> downloading: {done / 1e9:.1f} GB"
    if total > done:
        msg += f" of {total / 1e9:.1f} GB ({100 * done // total}%)"
    if rate:
        msg += f", {rate / 1e6:.0f} MB/s"
        if total > done:
            msg += f", about {max(1, round((total - done) / rate / 60))} min left"
    elif rate is not None:
        msg += "  (no new data in the last 10 s: check the network if this repeats)"
    print(msg, flush=True)
PY
}

# --- llama.cpp: llama-server loads ONE model and stays in the foreground of this window.
serve_llama() {
  preset "${1:-$DEFAULT_PRESET}" "${2:-}" "${3:-}"
  common_server_opts
  local server; server=$(find_bin llama-server)
  if llama_up || llama_starting; then
    echo "A llama-server is already running (or still starting) on port $PORT."
    echo "See it with '$0 status'. Stop it first:  $0 stop llama"; exit 1
  fi
  warn_if_busy llama
  local log="$LOG_DIR/server-$(date +%Y%m%d-%H%M%S).log"
  echo ">> backend: llama.cpp (llama-server)   preset: ${1:-$DEFAULT_PRESET}"
  echo ">> model:   ${MODEL[*]}   context: $CTX tokens"
  echo ">> API + web UI: http://$HOST:$PORT     log: $log"
  local repo="" blobs=""
  if [[ ${MODEL[0]} == -hf ]]; then
    repo=${MODEL[1]%%:*}                                   # "user/Repo-GGUF:QUANT" without the quant
    blobs="$HF_HOME/hub/models--${repo//\//--}/blobs"      # where its files land in the cache
    if [[ ${MODEL[1]} != *:* ]]; then
      echo ">> No quant named: llama.cpp takes Q4_K_M if the repo has one, otherwise the first file."
      echo "   To choose one yourself, list them with their sizes:"
      echo "     $0 quants $repo"
      echo "   and then add the name after a colon:  $0 serve hf $repo:<QUANT>"
    fi
    if [[ -d "$blobs" ]]; then
      echo ">> Step 1 of 2, DOWNLOAD: this repo is in the cache ($HF_HOME)."
      echo "   A quant that is already there is not downloaded again; a new one is fetched first."
    else
      echo ">> Step 1 of 2, DOWNLOAD: not in the cache yet, so llama-server fetches it from huggingface.co"
      echo "   into $HF_HOME. That is tens of GB: expect several minutes."
    fi
    echo "   Public models need no account and no API key. (Gated ones need HF_TOKEN: see README.)"
    echo "   llama-server prints no progress itself, so llm.sh reports it every 10 seconds below."
  fi
  echo ">> Step 2 of 2, LOAD: the model is copied into GPU memory (up to a minute or two)."
  local chatcmd="$0 chat"
  if [[ -n "$SYSTEM_FILE" ]]; then
    chatcmd="$0 chat --system-file $SYSTEM_FILE"
    echo ">> This preset has a system prompt (its standing instructions or persona) in $SYSTEM_FILE."
    echo "   The server can't load it, so the chat sends it: use the chat command below."
    if [[ ! -f "$SCRIPT_DIR/$SYSTEM_FILE" && ! -f "$SYSTEM_FILE" ]]; then
      echo "   !! $SCRIPT_DIR/$SYSTEM_FILE doesn't exist yet. Create it first: plain text that"
      echo "      says who the model should be and how it should write."
    fi
  fi
  echo ">> When you see 'READY', run '$chatcmd' in another window. Ctrl-C here stops the server."
  echo ">> Prefer a browser to the terminal? llama-server has its own chat page at http://$HOST:$PORT"
  echo "   It uses this preset's settings by itself. From another computer, reach it through an"
  echo "   SSH tunnel (see the bottom of this file)."
  if [[ -n "$SYSTEM_FILE" ]]; then
    echo "   In the browser, paste the text of $SYSTEM_FILE into Settings > 'System message' (once:"
    echo "   the browser remembers it)."
  fi
  echo ">> The 'no API key is set' warning below is about llama-server's own address, not about"
  echo "   Hugging Face. It is fine here: only this machine can connect (127.0.0.1)."
  echo
  watch_startup "$repo" "$blobs" "$chatcmd" &
  # Foreground. Prefer the background? Run it inside tmux (see the bottom of this file), or
  # replace the last line with:
  #   nohup "$server" ... > "$log" 2>&1 &
  "$server" "${MODEL[@]}" "${OPTS[@]}" "${EXTRA[@]}" "${SAMPLE[@]}" 2>&1 | tee "$log"
}

# --- Ollama: a background service that is already running. "Serving" a model just means
#     asking the service to load it into memory, so this returns straight away.
serve_ollama() {
  local model="${1:-}"
  command -v ollama >/dev/null || { echo "Ollama isn't installed. See https://ollama.com/download"; exit 1; }
  if ! ollama_up; then
    echo "The Ollama service isn't answering at $OLLAMA_URL. Start it first:"
    if [[ $PLATFORM == mac ]]; then echo "  open the Ollama app  (or run 'ollama serve' in another window)"
    else echo "  sudo systemctl start ollama"; fi
    exit 1
  fi
  if [[ -z "$model" ]]; then
    echo "usage: $0 serve ollama <model>      Your Ollama models:"; echo
    ollama list | sed 's/^/  /'
    echo; echo "Get another one:  ollama pull <name>     (ollama.com/library, or hf.co/user/Repo-GGUF:QUANT)"
    exit 1
  fi
  if ! ollama show "$model" >/dev/null 2>&1; then
    echo "Ollama has no model called '$model'. See the names with 'ollama list', or download it:"
    echo "  ollama pull $model"
    exit 1
  fi
  warn_if_busy ollama
  echo ">> backend: Ollama   model: $model   address: $OLLAMA_URL"
  echo ">> Loading it into memory (a big model can take a minute or two)..."
  # A request with a model name and no prompt means "load this model". keep_alive is how long
  # it may sit idle before Ollama unloads it by itself (the UNTIL column below). Without it
  # Ollama's own default applies: 5 minutes. Change OLLAMA_KEEP_ALIVE in config.local.sh.
  curl -sf -m 900 "$OLLAMA_URL/api/generate" \
       -d "{\"model\":\"$model\",\"keep_alive\":\"$OLLAMA_KEEP_ALIVE\"}" >/dev/null \
    || { echo "Loading failed. Look at the service's log:  journalctl -u ollama -n 30"; exit 1; }
  echo
  ollama ps | sed 's/^/  /'
  echo
  # Things llm.sh can't set for Ollama (they are llama-server flags in the presets):
  #   context size: the CONTEXT column above. Change it for the whole service with the
  #                 OLLAMA_CONTEXT_LENGTH setting, or per model with a Modelfile ("PARAMETER num_ctx").
  #   GPU split:    Ollama decides by itself (the PROCESSOR column shows the result).
  echo ">> Loaded. Chat with it:  $0 chat        Unload it:  $0 stop ollama"
  echo "   (CONTEXT is how many tokens it can see at once; PROCESSOR should say 100% GPU.)"
}

# --- LM Studio: its command-line tool "lms" starts a local server and loads a model into it.
#     Both keep running in the background, so this returns straight away too.
serve_lmstudio() {
  local model="${1:-}" lms
  lms=$(lms_bin) || { echo "LM Studio's 'lms' tool wasn't found (expected at ~/.lmstudio/bin/lms)."; exit 1; }
  if [[ -z "$model" ]]; then
    echo "usage: $0 serve lmstudio <model>      Your LM Studio models:"
    "$lms" ls 2>/dev/null | sed 's/^/  /'
    echo "Get another one:  lms get <name>     (only the LLM entries can chat, not EMBEDDING ones)"
    exit 1
  fi
  warn_if_busy lmstudio
  echo ">> backend: LM Studio   model: $model   address: $LMS_URL"
  # --bind 127.0.0.1 = only this machine can connect (it is the default; stated to be safe).
  lms_up || "$lms" server start --port "$LMS_PORT" --bind 127.0.0.1
  local opts=(--gpu max -y)             # --gpu max: put the whole model on the GPU. -y: don't ask questions.
  [[ -n "$LMS_CTX" ]] && opts+=(-c "$LMS_CTX")     # context length; set LMS_CTX in config.local.sh
      # other load options (see: lms load --help)
      # --parallel 1                    # one chat at a time
      # --ttl 1800                      # unload after 30 idle minutes
      # --speculative-draft-mtp         # speculative decoding with the model's built-in MTP head
  "$lms" load "$model" "${opts[@]}"
  echo
  "$lms" ps | sed 's/^/  /'
  echo ">> Loaded. Chat with it:  $0 chat        Unload it:  $0 stop lmstudio"
}

# --- MLX: Apple's own model format, Mac only. mlx_lm.server stays in the foreground, like
#     llama-server. Models are Hugging Face repos with "MLX" in the name.
serve_mlx() {
  local model="${1:-}"
  if [[ $PLATFORM != mac ]]; then
    echo "MLX only runs on Apple Silicon Macs. On this machine use llama.cpp, Ollama or LM Studio."; exit 1
  fi
  command -v mlx_lm.server >/dev/null || {
    echo "mlx_lm.server wasn't found. Install it in a virtual environment and activate it:"
    echo "  python3 -m venv ~/mlx-venv && source ~/mlx-venv/bin/activate && pip install mlx-lm"; exit 1; }
  if [[ -z "$model" ]]; then
    echo "usage: $0 serve mlx <hf-repo>     e.g.  $0 serve mlx unsloth/Qwen4-35B-A3B-MLX-4bit"; exit 1
  fi
  if mlx_up; then echo "An MLX server is already running on port $MLX_PORT. Stop it first:  $0 stop mlx"; exit 1; fi
  warn_if_busy mlx
  echo ">> backend: MLX (mlx_lm.server)   model: $model   address: $MLX_URL"
  echo ">> First run downloads the model to $HF_HOME. Then run '$0 chat' in another window. Ctrl-C stops it."
  echo
  mlx_lm.server --model "$model" --host 127.0.0.1 --port "$MLX_PORT"
}

# Work out where "chat" and "ask" should connect. Sets TARGET_URL and TARGET_MODEL, and
# NSHIFT = how many leading words (backend, model) it used up.
#   $1 = "chat" or "ask"; the rest are the words the user typed after it.
pick_target() {
  local mode="$1"; shift
  local b=""
  TARGET_URL=""; TARGET_MODEL=""; NSHIFT=0
  if is_backend "${1:-}" && { [[ $mode == chat ]] || [[ $# -gt 1 ]]; }; then
    b="$1"; NSHIFT=1
    # "chat ollama qwen4:latest": the word after the backend is a model name (not an option).
    if [[ $mode == chat && -n "${2:-}" && "${2:0:1}" != "-" ]]; then TARGET_MODEL="$2"; NSHIFT=2; fi
  else
    b=$(detect_backend)
    if [[ -z "$b" ]] && llama_starting; then
      echo "llama-server is still starting: it is downloading or loading its model, so it can't chat yet."
      echo "Watch its window for 'READY' (or run '$0 status'), then try again."
      exit 1
    fi
    if [[ -z "$b" ]]; then
      echo "Nothing has a model loaded right now. Load one first, for example:"
      echo "  $0 serve                    llama.cpp, preset '$DEFAULT_PRESET' (then chat from a second window)"
      echo "  $0 serve ollama <model>     Ollama"
      echo "See '$0 status' for what is running, and '$0 help' for all the choices."
      exit 1
    fi
  fi
  case "$b" in
    llama) TARGET_URL="http://$HOST:$PORT" ;;      # one model per server: no name needed
    mlx)   TARGET_URL="$MLX_URL"; [[ -n "$TARGET_MODEL" ]] || TARGET_MODEL=$(mlx_model) ;;
    ollama)
      TARGET_URL="$OLLAMA_URL"
      [[ -n "$TARGET_MODEL" ]] || TARGET_MODEL=$(ollama_loaded | head -1)
      if [[ -z "$TARGET_MODEL" ]]; then
        echo "Ollama has no model in memory. Load one:  $0 serve ollama <model>   (names: ollama list)"; exit 1
      fi ;;
    lmstudio)
      TARGET_URL="$LMS_URL"
      [[ -n "$TARGET_MODEL" ]] || TARGET_MODEL=$(lms_loaded | head -1)
      if [[ -z "$TARGET_MODEL" ]] || ! lms_up; then
        echo "LM Studio has no chat model being served. Load one:  $0 serve lmstudio <model>   (names: lms ls)"; exit 1
      fi ;;
  esac
  echo ">> talking to: $b${TARGET_MODEL:+ ($TARGET_MODEL)} at $TARGET_URL" >&2
}

# True if the user gave chat.py its own --url (then we don't choose a backend for them).
has_url_opt() { local a; for a in "$@"; do [[ $a == --url || $a == --url=* ]] && return 0; done; return 1; }

cmd_chat() {
  # All chat.py options:  python3 ./chat.py --help
  # Examples:
  #   ./llm.sh chat --temp 0.3 --system "You are a terse expert."
  #   ./llm.sh chat --no-think --max-tokens 512
  #   ./llm.sh chat --system-file janey.txt    # system prompt from a text file (see "creative")
  #   ./llm.sh chat --resume janey             # continue chat-janey.json, saved after every reply
  #   ./llm.sh chat ollama phi4:14b            # Ollama loads the model itself if it has to
  #   ./llm.sh chat --url http://127.0.0.1:8000 --model NAME     # any other server (vLLM...)
  if has_url_opt "$@"; then
    python3 "$SCRIPT_DIR/chat.py" "$@"; return
  fi
  pick_target chat "$@"; shift "$NSHIFT"
  local m=(); [[ -n "$TARGET_MODEL" ]] && m=(--model "$TARGET_MODEL")
  python3 "$SCRIPT_DIR/chat.py" --url "$TARGET_URL" "${m[@]}" "$@"
}

cmd_ask() {
  #   ./llm.sh ask "What is NVLink?"           # whichever backend has a model loaded
  #   ./llm.sh ask ollama "What is NVLink?"    # a named backend (it must have a model loaded)
  [[ $# -gt 0 ]] || { echo "usage: $0 ask \"your question\""; exit 1; }
  pick_target ask "$@"; shift "$NSHIFT"
  local m=(); [[ -n "$TARGET_MODEL" ]] && m=(--model "$TARGET_MODEL")
  python3 "$SCRIPT_DIR/chat.py" --url "$TARGET_URL" "${m[@]}" --once "$*"
}

cmd_cli() {
  # llama-cli loads the model and chats directly, with no server and no client. The simplest way
  # to try a model, but you must restart it to change any setting.
  preset "${1:-small}" "${2:-}"
  local sys=()      # llama-cli (unlike llama-server) can read a system prompt file itself
  [[ -n "$SYSTEM_FILE" && -f "$SCRIPT_DIR/$SYSTEM_FILE" ]] && sys=(-sysf "$SCRIPT_DIR/$SYSTEM_FILE")
  "$(find_bin llama-cli)" "${MODEL[@]}" -ngl all -c "$CTX" "${EXTRA[@]}" "${SAMPLE[@]}" "${sys[@]}" \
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
    # "|| true": a repo folder with no snapshots yet (a download that never started) makes find
    # fail, and with "set -eo pipefail" that would end the whole listing right here.
    { find -L "$d/snapshots" -type f 2>/dev/null || true; } | sort |
    while read -r path; do
      # The size comes from the folder entry ("ls -l", 5th column; -L follows the cache's links).
      # "wc -c" would also give it, but some versions read the whole file to count: a minute
      # or more for a cache full of 50 GB models.
      size=$(ls -lnL "$path" | awk '{print $5}')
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
  # Several words go in quotes:  llm.sh find "gemma roleplay"   (every word must be in the name)
  #   --new     newest first (by the day the repo was made); the default is most downloaded first
  #   --liked   most liked first
  #   --tsv     for programs (the texting app's "Find a model"): one repo a line, with tabs
  #             between downloads, likes, the day it was made, and the name
  local sort=downloads tsv=0
  while [[ "${1:-}" == --* ]]; do
    case "$1" in
      --new)   sort=createdAt ;;
      --liked) sort=likes ;;
      --tsv)   tsv=1 ;;
      *) echo "usage: $0 find [--new|--liked] [--tsv] <words> [author]"; exit 1 ;;
    esac
    shift
  done
  local q="${1:-}" author="${2:-}"
  need_jq
  # @uri makes the words safe inside a web address (a space becomes %20, and so on).
  local url="https://huggingface.co/api/models?search=$(jq -rn --arg q "$q GGUF" '$q|@uri')&sort=${sort}&direction=-1&limit=25"
  [[ -n "$author" ]] && url+="&author=$(jq -rn --arg a "$author" '$a|@uri')"
  if (( tsv )); then
    curl -s "$url" | jq -r '.[] | select(.id|test("GGUF";"i")) | "\(.downloads)\t\(.likes)\t\((.createdAt // "")[0:10])\t\(.id)"'
    return
  fi
  curl -s "$url" | jq -r '.[] | select(.id|test("GGUF";"i")) | "\(.downloads)\t\(.likes)\t\((.createdAt // "")[0:10])\t\(.id)"' \
    | awk -F'\t' 'BEGIN{printf "%12s %7s  %-10s  %s\n","downloads","likes","made","repo"} {printf "%12s %7s  %-10s  %s\n",$1,$2,$3,$4}'
  echo "Next: llm.sh quants <repo>   to see which quants exist and how big they are"
}

cmd_quants() {
  # List the quant choices in a GGUF repo, with total size (adds up split files).
  local repo="${1:?usage: llm.sh quants user/Repo-GGUF}"
  local base; base=$(basename "$repo"); base=${base%-GGUF}; base=${base%-gguf}
  need_jq
  curl -s "https://huggingface.co/api/models/$repo/tree/main?recursive=true" | jq -r --arg base "$base" '
    [ .[] | select(.path|endswith(".gguf")) | select(.path|test("mmproj|mtp-|dflash|MTP/|patch|imatrix")|not)
      | (.path|split("/")) as $p                                    # folders, then the file name
      | ($p|last | sub("-0000[0-9]-of-.*";"") | sub("\\.gguf$";"")) as $stem   # name without "-00001-of-00002.gguf"
      | {q: (if ($p|length) > 1 and ($stem|ascii_downcase|endswith($p[-2]|ascii_downcase))
               then $p[-2]                                          # a folder named after the quant
             elif ($stem|startswith($base + "-")) then $stem[($base|length)+1:]
             else ($stem|split("-")|last) end),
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
  echo "Or only download it now (no server):  llm.sh download $repo:<QUANT>"
}

# Find a WORKING copy of Hugging Face's "hf" command-line tool. Several programs bring their own
# copy, and one can break after an update, so each candidate is tried with --help before use.
# "huggingface-cli" is the tool's old name: its "download" works the same way.
find_hf() {
  local c
  for c in "$HF_CLI" "$(command -v hf 2>/dev/null)" "$HOME/.local/bin/hf" \
           "$HOME/.unsloth/studio/unsloth_studio/bin/hf" "$(command -v huggingface-cli 2>/dev/null)"; do
    [[ -n "$c" && -x "$c" ]] && "$c" download --help >/dev/null 2>&1 && { echo "$c"; return; }
  done
  echo "Can't find a working 'hf' tool. Install it with:  pipx install \"huggingface_hub[cli]\"" >&2
  echo "(or set HF_CLI=/path/to/hf in config.local.sh)" >&2
  return 1
}

cmd_download() {
  # Download a model into the Hugging Face cache WITHOUT starting any backend: handy overnight,
  # or before going offline. Files land in $HF_HOME/hub, the same cache that "serve hf",
  # Unsloth and Python use, so they find the files there later and don't download them again.
  #   llm.sh download user/Repo-GGUF:QUANT   one quant of a GGUF repo (names: llm.sh quants <repo>)
  #   llm.sh download user/Repo              the whole repo (e.g. safetensors weights for fine-tuning)
  # Anything after the repo goes straight to "hf download", for example:
  #   --dry-run                  list what would be downloaded, and how big it is
  #   --include "*mmproj-F16*"   also get a file the quant pattern doesn't cover (add as many as you like)
  #   --local-dir ./somewhere    a plain folder copy instead of the cache
  local spec="${1:-}"
  if [[ -z "$spec" || "$spec" == -* ]]; then
    echo "usage: $0 download <user/Repo>[:QUANT] [hf download options]"
    echo "   e.g. $0 download unsloth/Qwen3-8B-GGUF:UD-Q4_K_XL --dry-run"
    exit 1
  fi
  shift
  # HF_HUB_OFFLINE=1 blocks ALL network access, downloads included. Don't switch it off behind
  # your back: it may be set on purpose (e.g. while working with confidential data).
  if [[ -n "${HF_HUB_OFFLINE:-}" && "${HF_HUB_OFFLINE}" != 0 ]]; then
    echo "HF_HUB_OFFLINE is set, which blocks downloads. If that's fine, run:"
    echo "  HF_HUB_OFFLINE=0 $0 download $spec $*"
    exit 1
  fi
  local hf; hf=$(find_hf) || exit 1
  local repo="${spec%%:*}" quant="" pat=()
  [[ "$spec" == *:* ]] && quant="${spec#*:}"
  local a dry=0
  for a in "$@"; do [[ "$a" == --dry-run ]] && dry=1; done
  if [[ -n "$quant" ]]; then
    # "*" also matches "/" here, so this one pattern catches both layouts Hugging Face repos use:
    #   Model-UD-Q4_K_XL.gguf  (one file)   and   UD-Q4_K_XL/Model-UD-Q4_K_XL-00001-of-00002.gguf
    # Glob patterns are case-sensitive, so each letter becomes [qQ]: then q4_k_m finds Q4_K_M,
    # the same way "serve hf" does. Vision add-ons (mmproj-*.gguf) are left out; "serve hf"
    # fetches the one it needs.
    local i ch lo up glob=""
    for (( i=0; i<${#quant}; i++ )); do
      ch=${quant:i:1}
      lo=$(printf '%s' "$ch" | tr '[:upper:]' '[:lower:]'); up=$(printf '%s' "$ch" | tr '[:lower:]' '[:upper:]')
      if [[ "$lo" != "$up" ]]; then glob+="[$lo$up]"; else glob+="$ch"; fi
    done
    pat=(--include "*$glob*")
    # Check the name first: a pattern that matches nothing "succeeds" with 0 files downloaded.
    # Hugging Face's own errors (e.g. "Access denied" for a gated model) start with "Error";
    # show those as they are, so they aren't mistaken for a wrong quant name.
    if (( ! dry )); then
      local check; check=$("$hf" download "$repo" "${pat[@]}" --dry-run 2>&1) || true
      if ! grep -qi '\.gguf' <<<"$check"; then
        if grep -q '^Error' <<<"$check"; then
          grep '^Error' <<<"$check"
          [[ "$check" == *[Aa]ccess* || "$check" == *401* || "$check" == *403* ]] &&
            echo "Gated model? Accept its terms on huggingface.co with your account, and set HF_TOKEN (see README)."
        else
          echo "No GGUF file in $repo matches '$quant'. The quants it has:  $0 quants $repo"
        fi
        exit 1
      fi
    fi
  fi
  (( dry )) && echo ">> what would be downloaded (nothing is, with --dry-run):" \
            || echo ">> downloading $repo${quant:+ (quant $quant)} into $HF_HOME/hub"
  "$hf" download "$repo" "${pat[@]}" "$@"
  (( dry )) && return
  echo
  if [[ -n "$quant" ]]; then
    echo "Done. Serve it with:  $0 serve hf $repo:$quant"
  else
    echo "Done. See it with:  $0 models"
  fi
}

cmd_status() {
  local m lms
  echo "BACKENDS (which tool has a model loaded)"
  # --- llama.cpp
  if llama_up; then
    echo "  llama.cpp   UP at http://$HOST:$PORT"
    curl -s -m 5 "http://$HOST:$PORT/v1/models" | python3 -c 'import sys,json; [print("                model:", m["id"]) for m in json.load(sys.stdin)["data"]]' 2>/dev/null || true
    curl -s -m 5 "http://$HOST:$PORT/props" | python3 -c 'import sys,json; p=json.load(sys.stdin); print("                context per slot:", p.get("default_generation_settings",{}).get("n_ctx"), "  slots:", p.get("total_slots"))' 2>/dev/null || true
  elif llama_starting; then
    echo "  llama.cpp   STARTING on port $PORT: still downloading or loading its model (not ready to chat)"
  else
    echo "  llama.cpp   not running                      start:  $0 serve [preset]"
  fi
  # --- Ollama
  if ! command -v ollama >/dev/null; then
    echo "  Ollama      not installed"
  elif ! ollama_up; then
    echo "  Ollama      service not answering on port $OLLAMA_PORT"
  elif [[ -z "$(ollama_loaded)" ]]; then
    echo "  Ollama      service is up, no model loaded   load:   $0 serve ollama <model>"
  else
    echo "  Ollama      service is up, with in memory:"
    ollama ps 2>/dev/null | sed 's/^/                /'
  fi
  # --- LM Studio
  if ! lms=$(lms_bin); then
    echo "  LM Studio   not installed"
  else
    m=$(lms_loaded | tr '\n' ' ')
    if lms_up; then echo "  LM Studio   server UP at $LMS_URL, loaded: ${m:-no chat model}"
    elif [[ -n "$m" ]]; then echo "  LM Studio   loaded: $m (its server is off: $0 serve lmstudio <model>)"
    else echo "  LM Studio   server off, no model loaded      load:   $0 serve lmstudio <model>"; fi
  fi
  # --- Unsloth Studio (it loads models with its own private llama-server)
  if studio_up; then
    echo "  Studio      UP: open http://127.0.0.1:$STUDIO_PORT in a browser (its model shows there)"
  else
    echo "  Studio      not running                      start:  $0 studio [preset]"
  fi
  # --- MLX (Mac only)
  if [[ $PLATFORM == mac ]]; then
    if mlx_up; then echo "  MLX         UP at $MLX_URL   model: $(mlx_model)"
    else echo "  MLX         not running                      start:  $0 serve mlx <hf-repo>"; fi
  fi
  # --- ComfyUI (pictures: listed only when it is installed)
  if [[ -f "$COMFY_DIR/main.py" ]] || comfy_up; then
    echo
    echo "PICTURES"
    if comfy_up; then echo "  ComfyUI     UP at http://127.0.0.1:$COMFY_PORT (graphics card $COMFY_GPU)"
    else echo "  ComfyUI     not running                      start:  $0 image"; fi
  fi
  # --- the two speech servers (listed only while they run)
  local part port
  for part in say hear breeze chatterbox; do
    port=$(voice_port "$part")
    curl -s -m 2 -o /dev/null "http://127.0.0.1:$port/health" && echo "  voice $part   UP at http://127.0.0.1:$port   (unloads its model when idle)"
  done
  # --- the face model (listed only while it runs)
  [[ $PLATFORM == linux ]] && face_up && echo "  face         UP, asked through $FACE_DIR/run/face.sock   (ends by itself when idle)"
  # --- SillyTavern (a front end: listed only when it is installed)
  if [[ -f "$TAVERN_DIR/server.js" ]] || tavern_up; then
    echo
    echo "FRONT END (a chat page that uses one of the backends above; it holds no model itself)"
    if tavern_up; then echo "  SillyTavern UP: open http://127.0.0.1:$TAVERN_PORT in a browser"
    else echo "  SillyTavern not running                      start:  $0 tavern"; fi
  fi
  m=$(detect_backend)
  echo
  if [[ -n "$m" ]]; then echo "'$0 chat' would talk to: $m"
  else echo "'$0 chat' has nothing to talk to yet: load a model with '$0 serve ...' first."; fi
  echo
  echo "MEMORY"
  if [[ $PLATFORM == mac ]]; then
    local total limit
    total=$(( $(sysctl -n hw.memsize) / 1073741824 ))
    limit=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)
    echo "  Mac: ${total} GB unified memory; GPU limit: $([[ $limit == 0 ]] && echo "macOS default (~75%)" || echo "$((limit/1024)) GB (raised)")"
    memory_pressure 2>/dev/null | tail -1 | sed 's/^/  /'
  else
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv | sed 's/^/  /'
  fi
  return 0
}

# "stop" unloads models so the GPU memory is free again. Each stop_* function returns
# success only if it actually stopped something.
stop_llama() {
  pkill -f "llama-server.*--port $PORT" 2>/dev/null || return 1
  echo "llama.cpp:  stopped llama-server on port $PORT"
}
stop_ollama() {      # unloads the models; the Ollama service itself keeps running (it is tiny)
  local m did=1
  for m in $(ollama_loaded); do
    ollama stop "$m" >/dev/null 2>&1 && { echo "Ollama:     unloaded $m"; did=0; }
  done
  return $did
}
stop_lmstudio() {
  local lms did=1
  lms=$(lms_bin) || return 1
  if [[ -n "$("$lms" ps --json 2>/dev/null | tr -d '[] \n')" ]]; then
    "$lms" unload --all >/dev/null 2>&1 && { echo "LM Studio:  unloaded all models"; did=0; }
  fi
  if lms_up; then
    "$lms" server stop >/dev/null 2>&1 && { echo "LM Studio:  stopped its server on port $LMS_PORT"; did=0; }
  fi
  return $did
}
stop_mlx() {
  pkill -f "mlx_lm.server.*--port $MLX_PORT" 2>/dev/null || return 1
  echo "MLX:        stopped mlx_lm.server on port $MLX_PORT"
}

stop_studio() {      # -INT is the same as pressing Ctrl-C in its window: Studio then also
  # shuts down the llama-server it started and frees the GPU memory.
  pkill -INT -f "unsloth studio.*-p $STUDIO_PORT" 2>/dev/null || return 1
  echo "Studio:     stopping Unsloth Studio on port $STUDIO_PORT (it takes about 10 seconds to free the GPUs)"
}

stop_image() {       # matches only a ComfyUI started by "llm.sh image" (it passes these words, in this order)
  # TERM, not INT (Ctrl-C): a program started in the background by another program ignores INT.
  if pkill -TERM -f "main.py --listen 127.0.0.1 --port $COMFY_PORT" 2>/dev/null; then
    comfy_clear
    echo "ComfyUI:    stopped (port $COMFY_PORT); its graphics-card memory is free again in a few seconds"
  elif comfy_up; then
    echo "ComfyUI is running, but it wasn't started by '$0 image': stop it where it was started."
  else
    return 1
  fi
}

voice_port() {       # the port of one of the speech servers
  case "$1" in
    say) echo "$VOICE_SAY_PORT" ;; hear) echo "$VOICE_HEAR_PORT" ;;
    breeze) echo "$VOICE_BREEZE_PORT" ;; chatterbox) echo "$VOICE_CHATTERBOX_PORT" ;;
  esac
}

voice_files() {      # the folder in the Hugging Face cache with a Python speech model's files, if it is all there
  local repo snap
  case "$1" in
    breeze)     repo=$VOICE_BREEZE_REPO ;;
    chatterbox) repo=$VOICE_CHATTERBOX_REPO ;;
    *) return 1 ;;
  esac
  snap=$(ls -d "$HF_HOME/hub/models--${repo//\//--}/snapshots"/*/ 2>/dev/null | tail -1)
  [[ -n "$snap" && -x "$VOICE_DIR/$1/.venv/bin/python" ]] || return 1
  [[ $1 != breeze || ( -f "$VOICE_DIR/breeze/code/infer.py" && -f "${snap}model.safetensors.index.json" ) ]] || return 1
  [[ $1 != chatterbox || -f "${snap}t3_turbo_v1.safetensors" ]] || return 1
  echo "$snap"
}

stop_voice() {       # matches only the servers started by "llm.sh voice"
  local any=1
  pkill -f "llama-server.*--port ($VOICE_SAY_PORT|$VOICE_HEAR_PORT) --alias voice-" 2>/dev/null && any=0
  # voice_server.py and the copy of itself that holds the model ("--worker")
  pkill -f "voice_server\.py (--worker )?(breeze|chatterbox) --model " 2>/dev/null && any=0
  [[ $any == 0 ]] || return 1
  echo "Voices:     stopped (ports $VOICE_SAY_PORT, $VOICE_HEAR_PORT, $VOICE_BREEZE_PORT and $VOICE_CHATTERBOX_PORT)"
}

face_ready() {       # is everything of the face model in its folder? (what "face install" puts there)
  [[ -f "$FACE_DIR/venv/pyvenv.cfg" && -d "$FACE_DIR/python" && -f "$FACE_DIR/code/flash_head/inference.py" \
     && -f "$FACE_DIR/models/SoulX-FlashHead-1_3B/Model_Lite/diffusion_pytorch_model.safetensors" \
     && -f "$FACE_DIR/models/SoulX-FlashHead-1_3B/VAE_LTX/diffusion_pytorch_model.safetensors" \
     && -f "$FACE_DIR/models/wav2vec2-base-960h/model.safetensors" ]]
}

face_up() {          # does the face program answer on its socket file?
  [[ -S "$FACE_DIR/run/face.sock" ]] && curl -s -m 2 -o /dev/null --unix-socket "$FACE_DIR/run/face.sock" http://face/health
}

face_box() {
  # face_box net|nonet <command...>: run a command SHUT IN. It sees the system's programs
  # (read-only), the graphics cards and $FACE_DIR, which is /trial inside. Nothing else of this
  # machine: no home folder, no chats, no keys, no other disk.
  #   net     it may fetch from the internet (installing and downloading only)
  #   nonet   it has no network at all, not even this machine's own addresses (running the model)
  # bubblewrap ("bwrap") does the shutting in; it is part of most Linux systems.
  local mode=$1 d; shift
  local net=(--unshare-net) cards=()
  if [[ $mode == net ]]; then
    net=(--share-net --ro-bind "$(command -v uv)" /opt/uv)
    [[ -d /run/systemd/resolve ]] && net+=(--ro-bind /run/systemd/resolve /run/systemd/resolve)     # where names are looked up
  fi
  for d in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia[0-9]*; do [[ -e $d ]] && cards+=(--dev-bind "$d" "$d"); done
  exec bwrap --unshare-all "${net[@]}" --die-with-parent --new-session \
    --ro-bind /usr /usr --ro-bind /etc /etc --symlink usr/bin /bin --symlink usr/sbin /sbin \
    --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --proc /proc --dev /dev "${cards[@]}" --ro-bind /sys /sys --tmpfs /tmp --tmpfs /run/user \
    --bind "$FACE_DIR" /trial --chdir /trial --ro-bind "$SCRIPT_DIR/face_server.py" /opt/face_server.py \
    --clearenv --setenv HOME /trial/home --setenv PATH /trial/venv/bin:/usr/bin:/bin --setenv LANG C.UTF-8 \
    --setenv UV_CACHE_DIR /trial/uvcache --setenv UV_PYTHON_INSTALL_DIR /trial/python --setenv HF_HOME /trial/home/hf \
    --setenv HF_HUB_DISABLE_TELEMETRY 1 --setenv DO_NOT_TRACK 1 --setenv TORCHINDUCTOR_CACHE_DIR /trial/home/inductor \
    --setenv CUDA_DEVICE_ORDER PCI_BUS_ID --setenv CUDA_VISIBLE_DEVICES "${FACE_CARD:-0}" \
    --setenv TRIAL_DTYPE "$FACE_NUMBERS" --setenv TRIAL_COMPILE 1 \
    "$@"
}

card_of() {
  # The graphics card (as nvidia-smi counts them) that a running program matching $1 was given.
  # Read from what the program was started with, so it is known also while its model is asleep.
  local pid card
  for pid in $(pgrep -f "$1" 2>/dev/null); do
    card=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -1)
    [[ -n "$card" ]] && { echo "$card"; return 0; }
  done
  return 1
}

freest_card() {
  # The card with the most free memory. "freest_card N M": rather not card N, as long as another
  # one has M MiB free (two models that must not slow each other down go on different cards).
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' -v not="${1:-}" -v needs="${2:-0}" '{ if ($2 + 0 > all) { all = $2 + 0; any = $1 }
                                                       if ($1 != not && $2 + 0 > best) { best = $2 + 0; card = $1 } }
                                                     END { if (card != "" && best >= needs) print card; else print any }'
}

fullest_card() {
  # The card with the LEAST free memory that still has M MiB free. "fullest_card N M": rather not
  # card N. For a small model that should leave the roomier card to a big one that comes later.
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' -v not="${1:-}" -v needs="${2:-0}" '{ if ($2 + 0 > all) { all = $2 + 0; any = $1 }
                                                       if ($2 + 0 >= needs && (fit == "" || $2 + 0 < least)) { least = $2 + 0; fit = $1 }
                                                       if ($1 != not && $2 + 0 >= needs && (card == "" || $2 + 0 < best)) { best = $2 + 0; card = $1 } }
                                                     END { if (card != "") print card; else if (fit != "") print fit; else print any }'
}

stop_face() {        # matches only the program started by "llm.sh face"
  pkill -f "face_server\.py --socket " 2>/dev/null || return 1
  rm -f "$FACE_DIR/run/face.sock"
  echo "Face:       stopped"
}

stop_tavern() {      # matches only a SillyTavern started by "llm.sh tavern" (it passes --port)
  if pkill -INT -f "server.js --port $TAVERN_PORT" 2>/dev/null; then
    echo "SillyTavern: stopped (port $TAVERN_PORT)"
  elif tavern_up; then
    echo "SillyTavern is running, but it wasn't started by '$0 tavern': press Ctrl-C in its own window."
  else
    return 1
  fi
}

cmd_stop() {
  #   ./llm.sh stop             everything that holds a model (the list below)
  #   ./llm.sh stop ollama      just one backend: llama, ollama, lmstudio, mlx, studio, image, voice or face
  #   ./llm.sh stop tavern      SillyTavern. Plain "stop" leaves it running: it uses no GPU
  #                             memory, and its page simply reconnects when a model is back.
  local any=1
  case "${1:-all}" in
    llama)    stop_llama    && any=0 ;;
    ollama)   stop_ollama   && any=0 ;;
    lmstudio) stop_lmstudio && any=0 ;;
    mlx)      stop_mlx      && any=0 ;;
    studio)   stop_studio   && any=0 ;;
    tavern)   stop_tavern   && any=0 ;;
    image)    stop_image    && any=0 ;;
    voice)    stop_voice    && any=0 ;;
    face)     stop_face     && any=0 ;;
    all)
      stop_llama    && any=0
      stop_ollama   && any=0
      stop_lmstudio && any=0
      stop_mlx      && any=0
      stop_studio   && any=0
      stop_image    && any=0
      stop_voice    && any=0
      stop_face     && any=0 ;;
    *) echo "usage: $0 stop [llama|ollama|lmstudio|mlx|studio|image|voice|face|tavern]     (no name = everything holding a model)"; exit 1 ;;
  esac
  [[ $any == 0 ]] || echo "Nothing to stop."
  return 0
}

# This machine's address on the local network (e.g. 192.168.1.100), for the --lan message.
lan_ip() {
  if [[ $PLATFORM == mac ]]; then ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true
  else hostname -I 2>/dev/null | awk '{print $1}'; fi
}

# Says who can open Studio's page, because the address Studio prints is not the whole story.
#   $1 = 1 when --lan was given   $2 = the address to open   $3 = " <preset>" or ""
studio_reach_note() {
  if [[ $1 == 1 ]]; then
    echo "!! --lan: EVERY device on your network can reach $2 (Studio asks for its password)."
    echo "   Studio's own messages below will say 0.0.0.0: use the address above instead."
    echo "   Not encrypted. Never use --lan while confidential data is in use."
  else
    echo ">> That address works only in a browser ON THIS MACHINE. From another computer, either:"
    echo "     a) tunnel:  ssh -L $STUDIO_PORT:localhost:$STUDIO_PORT you@this-machine    then open http://localhost:$STUDIO_PORT"
    echo "     b) open it to your home network instead:  $0 studio$3 --lan"
  fi
}

cmd_studio() {
  # Unsloth Studio: a web page to chat with, download and fine-tune models.
  #   ./llm.sh studio             Studio by itself: choose and load a model in the browser
  #   ./llm.sh studio <preset>    Studio with a preset's model and settings already loaded
  #   add --lan to either one     reachable from other devices on your network (see below)
  #
  # WHO CAN REACH IT. A server "listens" on an address, and that decides who can connect:
  #   127.0.0.1  (the default here) = only programs on this same machine. A browser on your
  #              laptop can NOT open it directly. It needs an SSH tunnel, which carries the
  #              page to the laptop through your encrypted SSH login:
  #                ssh -L 8888:localhost:8888 you@workstation    then open http://localhost:8888
  #   0.0.0.0    (--lan) = every device on your network can open http://<this machine>:8888.
  #              Convenient at home, and Studio still asks for its password. But the traffic
  #              is not encrypted and anyone on the network can try the login page, so:
  #              NEVER use --lan while confidential data (clinical notes) is in use.
  local lan=0 pos=() a
  for a in "$@"; do
    case "$a" in --lan) lan=1 ;; *) pos+=("$a") ;; esac
  done
  set -- "${pos[@]}"                    # the arguments again, without --lan
  local host=127.0.0.1 url="http://127.0.0.1:$STUDIO_PORT"
  if [[ $lan == 1 ]]; then
    host=0.0.0.0
    a=$(lan_ip); [[ -n "$a" ]] || a="THIS-MACHINES-ADDRESS"
    url="http://$a:$STUDIO_PORT"
  fi
  command -v unsloth >/dev/null || { echo "The 'unsloth' command wasn't found. See https://unsloth.ai for the installer."; exit 1; }
  if studio_up; then
    echo "Unsloth Studio is already running on port $STUDIO_PORT. Stop it first:  $0 stop studio"; exit 1
  fi
  warn_if_busy studio
  if [[ -z "${1:-}" ]]; then
    echo ">> Unsloth Studio, no model loaded yet: open $url and pick one there."
    echo ">> To start it with a preset's model and settings instead:  $0 studio <preset>"
    studio_reach_note "$lan" "$url" ""
    echo
    # --no-cloudflare: never open Studio's public internet link, even if its settings ask for one.
    unsloth studio -H "$host" -p "$STUDIO_PORT" --no-cloudflare
    # unsloth studio --parallel 1            # one chat slot = the full context for you
    return
  fi

  # With a preset: "unsloth studio run" loads a model straight away. Studio starts its own
  # llama-server underneath and hands it any option it doesn't know itself, so most of the
  # preset's flags can be passed as they are. A few have a different name in Studio:
  preset "$1" "${2:-}"
  local all=("${EXTRA[@]}" "${SAMPLE[@]}") args=() i=0 a
  while [[ $i -lt ${#all[@]} ]]; do
    a="${all[$i]}"
    case "$a" in
      --temp)           args+=(--temperature) ;;          # Studio's name for --temp
      --repeat-penalty) args+=(--repetition-penalty) ;;   # Studio's name for --repeat-penalty
      --spec-type)                                        # speculative decoding: Studio's own switch
        i=$((i+1))
        case "${all[$i]}" in
          draft-mtp) args+=(--speculative-type mtp) ;;
          *)         args+=(--speculative-type "${all[$i]}") ;;
        esac ;;
      *)                args+=("$a") ;;                   # everything else goes through unchanged
    esac
    i=$((i+1))
  done

  echo ">> backend: Unsloth Studio   preset: $1"
  echo ">> model:   ${MODEL[1]}   context: $CTX tokens"
  echo ">> settings passed on: ${args[*]}"
  echo ">> Studio adds speed-ups of its own (it switches on speculative decoding where the model"
  echo "   supports it) and prints an API key for other programs; you don't need the key to chat."
  if [[ -n "$SYSTEM_FILE" ]]; then
    echo ">> This preset has a system prompt (its persona or standing instructions) in $SYSTEM_FILE."
    echo "   Studio can't be handed that file: paste its text into the system prompt box of Studio's chat."
  fi
  echo ">> When it says 'Model loaded', open $url in a browser. Ctrl-C here stops it."
  studio_reach_note "$lan" "$url" " $1"
  echo ">> Studio's chat page has its own sampling controls (temperature and so on). If they show"
  echo "   other values than the 'settings passed on' line above, set them to match."
  echo
  # "${MODEL[1]}" is "user/Repo-GGUF:QUANT" (or a file path), which Studio accepts as it is.
  unsloth studio run --model "${MODEL[1]}" --context-length "$CTX" \
      -H "$host" -p "$STUDIO_PORT" --no-cloudflare \
      --disable-tools \
      "${args[@]}"
      # --no-cloudflare: never open Studio's public internet link, even if its settings ask for one.
      # --disable-tools: Studio otherwise gives the model tools (such as web search), which adds
      #   over a thousand tokens of instructions to every chat and could send text off this machine.
      #   Remove the flag if you want them.
}

# What to type into SillyTavern so that it talks to the backend that has a model loaded.
tavern_connect_note() {
  local b url ctx=""
  b=$(detect_backend)
  case "$b" in
    ollama)   url="$OLLAMA_URL/v1" ;;
    lmstudio) url="$LMS_URL/v1" ;;
    mlx)      url="$MLX_URL/v1" ;;
    *)        url="http://$HOST:$PORT/v1" ;;     # llama.cpp, also the one to expect when nothing is up
  esac
  if [[ -n "$b" ]]; then
    echo ">> A model is loaded in: $b"
  else
    echo ">> No model is loaded yet. Load one in another window ($0 serve); llama.cpp will then be at the address below."
  fi
  echo ">> CONNECT IT (only once: SillyTavern remembers). On its page, click the plug icon at the top, then:"
  echo "     API:                         Chat Completion"
  echo "     Chat Completion Source:      Custom (OpenAI-compatible)"
  echo "     Custom Endpoint (Base URL):  $url"
  echo "     API key: leave it empty. Click Connect; the model's name then appears under 'Available Models'."
  echo "   That address is used by SillyTavern's own program on THIS machine, not by your browser, so it"
  echo "   stays the same when you open the page from a laptop through a tunnel."
  echo ">> SillyTavern replaces three things that llm.sh and chat.py otherwise handle:"
  echo "     * Sampling (temperature, top-p...): it sends its own values with every message, so the"
  echo "       preset's values no longer apply. Set them in its left panel (the sliders icon)."
  if [[ $b == llama ]]; then
    ctx=$(curl -s -m 5 "http://$HOST:$PORT/props" | python3 -c 'import sys,json; print(json.load(sys.stdin)["default_generation_settings"]["n_ctx"])' 2>/dev/null || true)
  fi
  echo "     * Context size: same panel. Tick 'Unlocked' and set it no higher than the server's context${ctx:+ ($ctx tokens right now)}."
  echo "     * System prompt: a preset's SYSTEM_FILE is not sent. Paste that text into the character's"
  echo "       Description instead (the card icon at the top right)."
}

comfy_link_models() {   # make each downloaded file visible in ComfyUI's models folder (a link, not a copy)
  local repo file src dir
  echo "$COMFY_FILES" | while read -r repo file; do
    [[ -n "$repo" ]] || continue
    src=$(ls -d "$HF_HOME/hub/models--${repo//\//--}/snapshots"/*/"$file" 2>/dev/null | tail -1)
    [[ -n "$src" ]] || continue
    dir="$COMFY_DIR/models/$(dirname "$file")"
    mkdir -p "$dir" && ln -sfn "$src" "$dir/$(basename "$file")"
  done
}

comfy_folder() {    # "image get"'s word for a kind of file -> the folder ComfyUI looks for it in
  case "$1" in
    lora)       echo loras ;;              # an add-on that sits on top of an image model (a "LoRA")
    model)      echo diffusion_models ;;   # the big file of a model that comes in three parts
    checkpoint) echo checkpoints ;;        # a model in ONE file: picture model, text reader and decoder together
    encoder)    echo text_encoders ;;      # the part that reads the words (a "text encoder" or "CLIP")
    vae)        echo vae ;;                # the part that turns the model's result into a picture
    sound)      echo audio_encoders ;;     # the part that listens to a sound file, for a video model that moves a mouth to it
    *)          return 1 ;;
  esac
}

civitai_get() {     # civitai_get <path under /api/v1/>: print what the site answers (JSON)
  if [[ -n "$CIVITAI_TOKEN" ]]; then
    curl -s -m 30 -H "Authorization: Bearer $CIVITAI_TOKEN" "$CIVITAI_SITE/api/v1/$1"
  else
    curl -s -m 30 "$CIVITAI_SITE/api/v1/$1"
  fi
}

# From a model version's description (JSON on stdin), the one file "image get" would fetch: the
# one the site marks as the main one, if it is a .safetensors file. Prints nothing if there is none.
civitai_file() {
  jq -c '[.files[]? | select((.metadata.format // "") == "SafeTensor") | select(.name | endswith(".safetensors"))]
         | (map(select(.primary == true)) + .) | .[0] // empty' 2>/dev/null
}

# The name a file from Civitai gets in ComfyUI's folder: civitai--<number>--<its own name>, with
# anything but letters, digits, dot, dash and underscore replaced. (The file's JSON on stdin.)
civitai_name() { echo "civitai--$1--$(jq -r '.name' | LC_ALL=C tr -c 'A-Za-z0-9._\n-' '_')"; }

cmd_image() {
  # ComfyUI (https://github.com/Comfy-Org/ComfyUI): a server that makes pictures with image
  # models, the way llama-server makes text. Nobody types into it here: a program (the texting
  # app) sends it a job, a recipe of steps called a "workflow", and fetches the finished picture.
  #   ./llm.sh image             start it and leave it running in this window (Ctrl-C stops it)
  #   ./llm.sh image install     one time: fetch ComfyUI $COMFY_TAG and what it needs, into $COMFY_DIR
  #   ./llm.sh image download    one time: fetch the model files (about 36 GB) and link them in
  #   ./llm.sh image models      the model files ComfyUI can see, with sizes
  #   ./llm.sh image files <owner/Repo>                the .safetensors files in a Hugging Face repository
  #   ./llm.sh image get <kind> <owner/Repo> <file>    fetch one more file from Hugging Face
  #   ./llm.sh image info civitai <number>             what a model version on Civitai is (name, kind,
  #                              which family of models it belongs to, its file, the words that trigger it)
  #   ./llm.sh image get <kind> civitai <number>       fetch that file from Civitai
  #                              <kind> is lora, model, checkpoint, encoder or vae: see comfy_folder().
  #   ./llm.sh image card <owner/Repo>                 what the maker wrote about a repository (its page)
  #   ./llm.sh image card civitai <number>             the same for a model version on Civitai
  #                              The texting app's Settings screen runs these six.
  #   ./llm.sh stop image        stop it and give its graphics-card memory back
  # It shares the graphics cards with the chat model: about 18 GB on card $COMFY_GPU while it works.
  # How it is locked down here (each is a flag below):
  #   * it answers on 127.0.0.1 only;
  #   * --offline: its browser page may not contact the internet, and the nodes that call paid
  #     cloud services are off;
  #   * --disable-all-custom-nodes: no third-party add-ons are loaded, even if some are installed.
  #     Add-ons run as programs with your account's rights, and malicious ones have been published;
  #   * --disable-metadata: the words of a request are not written into the picture file;
  #   * uploads, results and its own database live in memory ($(comfy_work)), not on disk, and
  #     the uploads and results are thrown away each time it starts or is stopped.
  # It has no password: any program on this machine can send it a job. That is the same
  # position llama-server is in.
  local py="$COMFY_DIR/.venv/bin/python" work repo file last="" log part
  case "${1:-}" in
    install)
      [[ $PLATFORM == linux ]] || { echo "'image install' is written for the Linux machine (NVIDIA cards)."; exit 1; }
      command -v uv >/dev/null || { echo "This needs 'uv' (https://docs.astral.sh/uv) to make ComfyUI's own Python folder."; exit 1; }
      if [[ -f "$COMFY_DIR/main.py" ]]; then
        echo ">> ComfyUI is already in $COMFY_DIR ($(git -C "$COMFY_DIR" describe --tags 2>/dev/null))."
        echo "   To move to another release: set COMFY_TAG, then  git -C $COMFY_DIR fetch --depth 1 origin tag <tag> && git -C $COMFY_DIR checkout <tag>  and run this again."
      else
        git clone --branch "$COMFY_TAG" --depth 1 https://github.com/Comfy-Org/ComfyUI.git "$COMFY_DIR" || exit 1
      fi
      # Its own Python 3.13 folder (.venv), so nothing it installs touches the system's Python.
      [[ -x "$py" ]] || uv venv --python 3.13 "$COMFY_DIR/.venv" || exit 1
      uv pip install --python "$py" "$COMFY_TORCH" torchvision torchaudio --index-url "$COMFY_TORCH_INDEX" || exit 1
      # requirements.txt only. manager_requirements.txt (the add-on manager) is left out on purpose.
      uv pip install --python "$py" -r "$COMFY_DIR/requirements.txt" || exit 1
      "$py" -c 'import torch; print("PyTorch", torch.__version__, "| graphics cards usable:", torch.cuda.is_available(), "| built for:", " ".join(torch.cuda.get_arch_list()))'
      echo ">> Installed. Next:  $0 image download"
      return ;;
    download)
      local hf; hf=$(find_hf) || exit 1
      echo "$COMFY_FILES" | while read -r repo file; do
        [[ -n "$repo" ]] || continue
        echo ">> $repo  $file"
        HF_HUB_DISABLE_TELEMETRY=1 "$hf" download "$repo" "$file" >/dev/null 2>&1 || echo "   !! that download failed; run this again to continue it"
      done
      comfy_link_models
      echo ">> Done. '$0 image models' lists what ComfyUI can see."
      return ;;
    models)
      [[ -d "$COMFY_DIR/models" ]] || { echo "ComfyUI isn't installed in $COMFY_DIR:  $0 image install"; exit 1; }
      comfy_link_models
      echo "== ComfyUI model files ($COMFY_DIR/models; links into the Hugging Face cache)"
      for file in "$COMFY_DIR"/models/checkpoints/* "$COMFY_DIR"/models/diffusion_models/* "$COMFY_DIR"/models/text_encoders/* "$COMFY_DIR"/models/vae/* "$COMFY_DIR"/models/loras/*; do
        case "$file" in *.safetensors|*.gguf) ;; *) continue ;; esac
        [[ -e "$file" ]] || { echo "  (broken link) ${file#$COMFY_DIR/models/}"; continue; }
        echo "  $(ls -lnL "$file" | awk '{printf "%6.2f GB", $5/1e9}')  ${file#$COMFY_DIR/models/}"
      done
      # Files on their way from Civitai: how much of each has arrived (the texting app shows this).
      for part in "$CIVITAI_DIR"/*/*.part; do
        [[ -f "$part" ]] || continue
        echo "  $(ls -ln "$part" | awk '{printf "%d", $5}') bytes  civitai/$(basename "$(dirname "$part")") (arriving)"
      done
      return ;;
    info)
      # What a model version on Civitai is, one "name<TAB>value" line each. Only the number is sent.
      [[ "${2:-}" == civitai && "${3:-}" =~ $CIVITAI_ID_OK ]] || { echo "usage: $0 image info civitai <model version number>"; exit 1; }
      need_jq
      local meta picked
      meta=$(civitai_get "model-versions/$3")
      [[ -n "$(echo "$meta" | jq -r '.id // empty' 2>/dev/null)" ]] || { echo "error	Civitai has no model version $3, or could not be reached"; exit 1; }
      echo "$meta" | jq -r '
        def flat: tostring | gsub("[\\t\\n\\r]"; " ");
        "name\t\((.model.name // "") | flat)",
        "version\t\((.name // "") | flat)",
        "type\t\((.model.type // "") | flat)",
        "base\t\((.baseModel // "") | flat)",
        "words\t\(((.trainedWords // []) | join(", ")) | flat)",
        "adult\t\(.model.nsfw // false)"'
      picked=$(echo "$meta" | civitai_file)
      if [[ -n "$picked" ]]; then
        echo "$picked" | jq -r '
          def flat: tostring | gsub("[\\t\\n\\r]"; " ");
          "file\t\(.name | flat)",
          "bytes\t\(((.sizeKB // 0) * 1024) | floor)",
          "precision\t\((.metadata.fp // "") | flat)",
          "scan\t\((.pickleScanResult // "") | flat) \((.virusScanResult // "") | flat)"'
        echo "link	$(echo "$picked" | civitai_name "$3")"      # what the file will be called in ComfyUI's folder
      else
        echo "file	"      # no .safetensors file in this version: nothing here can be fetched
      fi
      return ;;
    card)
      # What the maker wrote about a file, as plain text: where add-ons say which strength,
      # guidance and steps they want, and which words switch them on. From Hugging Face it is
      # the repository's README.md (its "model card"); from Civitai the version's notes and
      # the model's description, with the HTML marks taken out. At most 20,000 characters.
      # Only the repository's name, or the number, is sent. Prints nothing if there is none.
      if [[ "${2:-}" == civitai && "${3:-}" =~ $CIVITAI_ID_OK ]]; then
        need_jq
        local meta id
        meta=$(civitai_get "model-versions/$3")
        id=$(echo "$meta" | jq -r '.modelId // empty' 2>/dev/null)
        [[ "$id" =~ $CIVITAI_ID_OK ]] || exit 1
        { echo "$meta" | jq -r '
            "\(.model.name // "") (\(.name // ""))",
            "Base model: \(.baseModel // "")",
            "Trigger words: \((.trainedWords // []) | join(", "))",
            (if (.description // "") != "" then "About this version:", .description else empty end)'
          civitai_get "models/$id" | jq -r '(.description // "")'
        } 2>/dev/null | jq -R -r '
            gsub("<(br|/p|/li|/h[1-6]|/div|/tr)[^>]*>"; "\n") | gsub("<li[^>]*>"; "- ") | gsub("<[^>]*>"; "")
            | gsub("&nbsp;"; " ") | gsub("&lt;"; "<") | gsub("&gt;"; ">") | gsub("&quot;"; "\"") | gsub("&#39;"; "\u0027") | gsub("&amp;"; "&")' \
          | head -c 20000
        return
      fi
      repo="${2:-}"
      [[ "$repo" =~ $COMFY_REPO_OK ]] || { echo "usage: $0 image card <owner/Repo>   or   $0 image card civitai <model version number>"; exit 1; }
      # -f: a repository without a page (or one that is private) prints nothing, not an error page.
      curl -s -f -L -m 30 "https://huggingface.co/$repo/raw/main/README.md" | head -c 20000
      return ;;
    files)
      # The files in a Hugging Face repository that "image get" could fetch, with sizes.
      repo="${2:-}"
      [[ "$repo" =~ $COMFY_REPO_OK ]] || { echo "usage: $0 image files <owner/Repo>"; exit 1; }
      need_jq
      curl -s -m 30 "https://huggingface.co/api/models/$repo/tree/main?recursive=true" \
        | jq -r '.[]? | select(.type=="file") | select(.path|endswith(".safetensors")) | "\(.size)\t\(.path)"' 2>/dev/null \
        | awk -F'\t' '{printf "%9.2f GB  %s\n", $1/1e9, $2}'
      return ;;
    get)
      # Fetch ONE extra file for ComfyUI and link it in. The kinds are listed in comfy_folder().
      # Only .safetensors files are taken. That format holds numbers and nothing else; the older
      # .ckpt/.pt formats can carry a program that runs when the file is opened.
      # The link is named <owner>--<Repo>--<file> (or civitai--<number>--<file>), so two sources
      # cannot collide.
      local kind="${2:-}" folder src name hf
      repo="${3:-}"; file="${4:-}"
      folder=$(comfy_folder "$kind") || folder=""
      if [[ -n "$folder" && "$repo" == civitai && "$file" =~ $CIVITAI_ID_OK ]]; then
        # ---- from Civitai, by model version number ----
        [[ -d "$COMFY_DIR/models" ]] || { echo "ComfyUI isn't installed in $COMFY_DIR:  $0 image install"; exit 1; }
        need_jq
        local id="$file" meta picked url want have code sum
        meta=$(civitai_get "model-versions/$id")
        picked=$(echo "$meta" | civitai_file)
        [[ -n "$picked" ]] || { echo "   !! model version $id has no .safetensors file (or Civitai could not be reached)"; exit 1; }
        # The site scans each file. One it has not passed is not fetched.
        if echo "$picked" | jq -e '((.pickleScanResult // "Success") != "Success") or ((.virusScanResult // "Success") != "Success")' >/dev/null; then
          echo "   !! Civitai's own scan has not passed this file, so it is not fetched"; exit 1
        fi
        url=$(echo "$picked" | jq -r '.downloadUrl // empty')
        case "$url" in "$CIVITAI_SITE"/api/download/*) ;; *) echo "   !! unexpected download address"; exit 1 ;; esac
        want=$(echo "$picked" | jq -r '.hashes.SHA256 // empty' | tr 'A-F' 'a-f')
        # The file's own name, with anything but letters, digits, dot, dash and underscore replaced.
        name=$(echo "$picked" | civitai_name "$id")
        [[ "$name" =~ ^[A-Za-z0-9._-]+[.]safetensors$ ]] || { echo "   !! the file's name cannot be used"; exit 1; }
        mkdir -p "$CIVITAI_DIR/$id" || exit 1
        src="$CIVITAI_DIR/$id/$name"
        if [[ ! -f "$src" ]]; then
          echo ">> civitai  $id  $name"
          # -L: the site answers with a link to where the file really is. curl does not pass the
          # token on to that other address. -C -: go on where an earlier try stopped.
          if [[ -n "$CIVITAI_TOKEN" ]]; then
            code=$(curl -sS -L -C - -o "$src.part" -w '%{http_code}' -H "Authorization: Bearer $CIVITAI_TOKEN" "$url" 2>/dev/null)
          else
            code=$(curl -sS -L -C - -o "$src.part" -w '%{http_code}' "$url" 2>/dev/null)
          fi
          case "$code" in
            200|206) ;;
            416) ;;     # "nothing left to fetch": the earlier try had the whole file
            401|403) rm -f "$src.part"
                 echo "   !! Civitai wants to know who asks for this file. Make a token on your account page there"
                 echo "      and put  CIVITAI_TOKEN=\"...\"  in config.local.sh (see the top of llm.sh)."; exit 3 ;;
            *)   echo "   !! that download failed (answer $code); run this again to continue it"; exit 1 ;;
          esac
          # The site publishes a fingerprint (SHA-256) of each file: what arrived must match it.
          if [[ -n "$want" ]]; then
            if command -v sha256sum >/dev/null; then sum=$(sha256sum "$src.part" | cut -d' ' -f1); else sum=$(shasum -a 256 "$src.part" | cut -d' ' -f1); fi
            [[ "$sum" == "$want" ]] || { rm -f "$src.part"; echo "   !! what arrived is not the file Civitai describes (fingerprint differs); it was thrown away"; exit 1; }
          fi
          mv "$src.part" "$src" || exit 1
        fi
        mkdir -p "$COMFY_DIR/models/$folder" && ln -sfn "$src" "$COMFY_DIR/models/$folder/$name" || exit 1
        echo ">> Linked as $folder/$name"
        return
      fi
      if [[ -z "$folder" || ! "$repo" =~ $COMFY_REPO_OK || ! "$file" =~ $COMFY_FILE_OK || "$file" == *..* ]]; then
        echo "usage: $0 image get lora|model|checkpoint|encoder|vae|sound <owner/Repo> <path/in/the/repo.safetensors>"
        echo "       $0 image get lora|model|checkpoint|encoder|vae|sound civitai <model version number>"; exit 1
      fi
      [[ -d "$COMFY_DIR/models" ]] || { echo "ComfyUI isn't installed in $COMFY_DIR:  $0 image install"; exit 1; }
      hf=$(find_hf) || exit 1
      echo ">> $repo  $file"
      HF_HUB_DISABLE_TELEMETRY=1 "$hf" download "$repo" "$file" >/dev/null 2>&1 || { echo "   !! that download failed; run this again to continue it"; exit 1; }
      src=$(ls -d "$HF_HOME/hub/models--${repo//\//--}/snapshots"/*/"$file" 2>/dev/null | tail -1)
      [[ -n "$src" ]] || { echo "   !! downloaded, but the file is not where it was expected"; exit 1; }
      name="${repo//\//--}--$(basename "$file")"
      mkdir -p "$COMFY_DIR/models/$folder" && ln -sfn "$src" "$COMFY_DIR/models/$folder/$name" || exit 1
      echo ">> Linked as $folder/$name"
      return ;;
    "") ;;
    *) echo "usage: $0 image [install|download|models|files <repo>|card <repo>|card civitai <number>|info civitai <number>|get <kind> <repo> <file>|get <kind> civitai <number>]     (no word = start it)"; exit 1 ;;
  esac

  if comfy_up; then echo ">> ComfyUI is already running at http://127.0.0.1:$COMFY_PORT."; return; fi
  [[ -x "$py" && -f "$COMFY_DIR/main.py" ]] || { echo "ComfyUI isn't installed in $COMFY_DIR. Run:  $0 image install   then:  $0 image download"; exit 1; }
  if curl -s -m 2 -o /dev/null "http://127.0.0.1:$COMFY_PORT"; then
    echo "Port $COMFY_PORT is already used by another program. Stop it, or set another COMFY_PORT in config.local.sh."; exit 1
  fi
  comfy_link_models
  work=$(comfy_work)
  comfy_clear     # nothing is carried over from the last run
  mkdir -p "$work/input" "$work/output" "$work/temp" "$work/user" && chmod 700 "$work" || { echo "Could not make the working folder $work"; exit 1; }
  mkdir -p "$LOG_DIR"; log="$LOG_DIR/comfy-$(date +%Y%m%d-%H%M%S).log"
  echo ">> ComfyUI $(git -C "$COMFY_DIR" describe --tags 2>/dev/null) at http://127.0.0.1:$COMFY_PORT, graphics card $COMFY_GPU. Ctrl-C here stops it."
  echo ">> Working files in $work (memory only). Log: $log"
  cd "$COMFY_DIR"
  # "main.py --listen 127.0.0.1 --port N" come first and in this order: "stop image" looks for them.
  exec "$py" main.py --listen 127.0.0.1 --port "$COMFY_PORT" \
    --cuda-device "$COMFY_GPU" \
    --offline --disable-all-custom-nodes --disable-metadata --disable-product-tips \
    --vram-headroom 1 `# keep 1 GB of the card free, counting what other programs hold` \
    --use-ck-attention `# the attention code that is both correct and fastest on these cards` \
    --input-directory "$work/input" --output-directory "$work/output" --temp-directory "$work/temp" \
    --user-directory "$work/user" --database-url "sqlite:///$work/user/comfy.db" \
    >"$log" 2>&1
}

cmd_voice() {
  # Speech, both ways, with llama-server and two small models. A program (the texting app) asks
  # them; nobody types into them here.
  #   ./llm.sh voice download    one time: fetch the model files (about 6 GB)
  #   ./llm.sh voice say         start the one that speaks (VoxCPM2). It invents a voice from a
  #                              description in brackets, "(a low, warm voice)Hello", or goes on in the
  #                              voice of a sound clip it is given. It runs on the graphics card with
  #                              the most free memory and takes about 8 GB of it.
  #   ./llm.sh voice hear        start the one that listens (Qwen3-ASR 0.6B). It runs on the processor.
  #   ./llm.sh stop voice        stop both
  # Each stays in this window until Ctrl-C. After $VOICE_IDLE seconds without work it unloads its
  # model by itself and loads it again when it is asked for something.
  # Both answer on 127.0.0.1 only and never go online (--offline). llama-server does not write what
  # is said into its log, at the level of detail used here.
  #
  # Two more models that speak, to compare with VoxCPM2 (the texting app has a screen for that):
  #   ./llm.sh voice install breeze       one time: Breeze TTS 2, about 13 GB in all. Its weights are
  #                                       for research and non-commercial use only.
  #   ./llm.sh voice install chatterbox   one time: Chatterbox Turbo (MIT), about 10 GB in all
  #   ./llm.sh voice breeze               start one (ports $VOICE_BREEZE_PORT and $VOICE_CHATTERBOX_PORT). The model
  #   ./llm.sh voice chatterbox           is loaded with the first request, on the freest card.
  #   ./llm.sh voice engines              which of the three are ready here, one name a line
  # They are Python programs, each with its own folder under $VOICE_DIR, run by voice_server.py
  # (read its first lines). Same rules: 127.0.0.1 only, never online once installed, no words kept.
  local part="${1:-}" repo model extra port server snap card=() where hf name py
  case "$part" in
    install)
      name="${2:-}"; py="$VOICE_DIR/$name/.venv/bin/python"
      [[ $name == breeze || $name == chatterbox ]] || { echo "usage: $0 voice install breeze|chatterbox"; exit 1; }
      [[ $PLATFORM == linux ]] || { echo "These two need an NVIDIA graphics card, so Linux: voice_server.py loads them with CUDA."; exit 1; }
      command -v uv >/dev/null || { echo "This needs uv (https://docs.astral.sh/uv/), which installs Python programs."; exit 1; }
      hf=$(find_hf) || exit 1
      mkdir -p "$VOICE_DIR/$name"
      if [[ $name == breeze ]]; then
        echo ">> The maker's code, into $VOICE_DIR/breeze/code"
        [[ -d "$VOICE_DIR/breeze/code/.git" ]] || git clone -q "$VOICE_BREEZE_CODE" "$VOICE_DIR/breeze/code" || exit 1
        git -C "$VOICE_DIR/breeze/code" checkout -q "$VOICE_BREEZE_COMMIT" || { echo "   that commit is not there: git -C $VOICE_DIR/breeze/code fetch"; exit 1; }
        echo ">> What it needs (PyTorch among it: several GB), into $VOICE_DIR/breeze/.venv"
        [[ -x "$py" ]] || uv venv -q --python 3.12 "$VOICE_DIR/breeze/.venv" || exit 1
        # shellcheck disable=SC2086   # a list of packages, split on purpose
        uv pip install -q --python "$py" $VOICE_BREEZE_NEEDS || exit 1
        repo=$VOICE_BREEZE_REPO; set -- --exclude "assets/*"
      else
        echo ">> Chatterbox and what it needs (PyTorch among it: several GB), into $VOICE_DIR/chatterbox/.venv"
        [[ -x "$py" ]] || uv venv -q --python 3.11 "$VOICE_DIR/chatterbox/.venv" || exit 1
        # shellcheck disable=SC2086
        uv pip install -q --python "$py" $VOICE_CHATTERBOX_NEEDS || exit 1
        repo=$VOICE_CHATTERBOX_REPO; set --
      fi
      echo ">> The model's files: $repo"
      HF_HUB_DISABLE_TELEMETRY=1 "$hf" download "$repo" "$@" >/dev/null 2>&1 || { echo "   !! that download failed; run this again to continue it"; exit 1; }
      voice_files "$name" >/dev/null && echo ">> Ready:  $0 voice $name" || { echo "   !! something is still missing"; exit 1; }
      return ;;
    engines)
      read -r repo model extra <<<"$VOICE_SAY"
      ls "$HF_HOME/hub/models--${repo//\//--}/snapshots"/*/"$model" >/dev/null 2>&1 && echo voxcpm2
      for name in breeze chatterbox; do voice_files "$name" >/dev/null && echo "$name"; done
      return 0 ;;
    breeze|chatterbox)
      port=$(voice_port "$part")
      if curl -s -m 2 -o /dev/null "http://127.0.0.1:$port/health"; then echo ">> Port $port already answers: 'voice $part' is running."; return; fi
      snap=$(voice_files "$part") || { echo "It is not installed yet:  $0 voice install $part"; exit 1; }
      mkdir -p "$LOG_DIR"
      echo ">> voice $part at http://127.0.0.1:$port. Ctrl-C here stops it."
      # "voice_server.py <name> --model" in this order: "stop voice" looks for it.
      exec "$VOICE_DIR/$part/.venv/bin/python" "$SCRIPT_DIR/voice_server.py" "$part" --model "$snap" \
        --code "$VOICE_DIR/$part/code" --numbers "$VOICE_BREEZE_NUMBERS" --fast "$VOICE_BREEZE_FAST" --port "$port" --idle "$VOICE_IDLE" \
        >"$LOG_DIR/voice-$part.log" 2>&1 ;;
    download)
      hf=$(find_hf) || exit 1
      for part in "$VOICE_SAY" "$VOICE_HEAR"; do
        read -r repo model extra <<<"$part"
        echo ">> $repo"
        HF_HUB_DISABLE_TELEMETRY=1 "$hf" download "$repo" "$model" "$extra" >/dev/null 2>&1 || echo "   !! that download failed; run this again to continue it"
      done
      return ;;
    say)  read -r repo model extra <<<"$VOICE_SAY";  port=$VOICE_SAY_PORT ;;
    hear) read -r repo model extra <<<"$VOICE_HEAR"; port=$VOICE_HEAR_PORT ;;
    *) echo "usage: $0 voice say|hear|download     (the others: voice install breeze|chatterbox, voice breeze|chatterbox, voice engines)"; exit 1 ;;
  esac
  if curl -s -m 2 -o /dev/null "http://127.0.0.1:$port/health"; then echo ">> Port $port already answers: 'voice $part' is running."; return; fi
  server=$(find_bin llama-server) || { echo "llama-server wasn't found."; exit 1; }
  snap=$(ls -d "$HF_HOME/hub/models--${repo//\//--}/snapshots"/*/ 2>/dev/null | while read -r d; do [[ -e "$d$model" && -e "$d$extra" ]] && echo "$d"; done | tail -1)
  [[ -n "$snap" ]] || { echo "Its model files are not here yet:  $0 voice download"; exit 1; }
  if [[ $part == say && $PLATFORM == linux ]]; then
    # Cards counted as nvidia-smi counts them, so that the freest one is the one it names.
    # ... and rather not the card the face model draws on, if another has room (see cmd_face).
    where=$(freest_card "$(card_of 'face_server\.py --socket ')" 9000)
    card=(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${where:-0}")
    set -- -ngl all -c 2048
  elif [[ $part == say ]]; then set -- -ngl all -c 2048
  else card=(CUDA_VISIBLE_DEVICES=""); set -- -ngl 0 -c 4096; fi
  mkdir -p "$LOG_DIR"
  echo ">> voice $part: $model at http://127.0.0.1:$port. Ctrl-C here stops it."
  # "--host 127.0.0.1 --port N --alias voice-..." in this order: "stop voice" looks for them.
  exec env "${card[@]}" "$server" -m "$snap$model" -mm "$snap$extra" \
    --host 127.0.0.1 --port "$port" --alias "voice-$part" "$@" -np 1 \
    --offline --no-webui --sleep-idle-seconds "$VOICE_IDLE" >"$LOG_DIR/voice-$part.log" 2>&1
}

cmd_face() {
  # The model that draws a talking face, for the texting app's calls: one picture of a face and
  # the sound of speech in, the face speaking out, drawn faster than it is watched. A program
  # (the texting app) asks it; nobody types into it here. See the first lines of face_server.py.
  #   ./llm.sh face install     one time: its maker's code, a Python of its own and the model's
  #                             files, all into $FACE_DIR (16 GB)
  #   ./llm.sh face             start it. It stays in this window until Ctrl-C, and ends by
  #                             itself after $FACE_IDLE seconds without work.
  #   ./llm.sh face where       the socket file a program asks it through (nothing if it is not installed)
  #   ./llm.sh stop face        stop it
  # It runs its maker's code SHUT IN (face_box above): that code sees its own folder and the
  # graphics cards, and has no network at all. So there is no port: it is asked through a socket
  # file in its folder, which only you can open. Nothing it is given or makes is written down.
  # It takes the card that the speech model is NOT on (both on one card: too slow to watch).
  local sock="$FACE_DIR/run/face.sock" voice
  [[ $PLATFORM == linux ]] || { echo "The face model needs an NVIDIA graphics card and bubblewrap, so Linux."; exit 1; }
  case "${1:-}" in
    where) face_ready && echo "$sock"; return 0 ;;
    install)
      command -v bwrap >/dev/null || { echo "This needs bubblewrap (the 'bwrap' command), which shuts the maker's code in:  sudo apt install bubblewrap"; exit 1; }
      command -v uv >/dev/null || { echo "This needs uv (https://docs.astral.sh/uv/), which installs Python programs."; exit 1; }
      mkdir -p "$FACE_DIR"/{home,models,run,uvcache}
      echo ">> The maker's code, into $FACE_DIR/code"
      [[ -d "$FACE_DIR/code/.git" ]] || git clone -q "$FACE_CODE" "$FACE_DIR/code" || exit 1
      git -C "$FACE_DIR/code" checkout -q "$FACE_COMMIT" 2>/dev/null || { echo "   that commit is not there: git -C $FACE_DIR/code fetch"; exit 1; }
      # Two lines of it are changed, so that the kind of numbers can be chosen (face_flashhead.patch).
      if git -C "$FACE_DIR/code" apply --check "$SCRIPT_DIR/face_flashhead.patch" 2>/dev/null; then
        git -C "$FACE_DIR/code" apply "$SCRIPT_DIR/face_flashhead.patch" || exit 1
      elif ! git -C "$FACE_DIR/code" apply -R --check "$SCRIPT_DIR/face_flashhead.patch" 2>/dev/null; then
        echo "   !! face_flashhead.patch does not fit this code"; exit 1
      fi
      cp "$SCRIPT_DIR/face_needs.txt" "$FACE_DIR/needs.txt"
      echo ">> A Python of its own and what it needs (PyTorch among it: several GB), into $FACE_DIR/venv"
      ( face_box net bash -c "set -e
          [ -f /trial/venv/pyvenv.cfg ] || /opt/uv venv -q --python 3.10 /trial/venv
          /opt/uv pip install -q --python /trial/venv/bin/python $FACE_TORCH --index-url $FACE_TORCH_INDEX
          /opt/uv pip install -q --python /trial/venv/bin/python -r /trial/needs.txt" ) || { echo "   !! that did not install; run this again"; exit 1; }
      echo ">> The model's files: $FACE_REPO and $FACE_LISTENER_REPO (no account is used: nothing of yours is inside the box)"
      ( face_box net bash -c "set -e
          hf download $FACE_REPO --include 'Model_Lite/*' 'VAE_LTX/*' config.json model_index.json --local-dir /trial/models/SoulX-FlashHead-1_3B >/dev/null 2>&1
          hf download $FACE_LISTENER_REPO --include '*.json' model.safetensors vocab.json --local-dir /trial/models/wav2vec2-base-960h >/dev/null 2>&1" ) \
        || { echo "   !! that download failed; run this again to continue it"; exit 1; }
      face_ready && echo ">> Ready:  $0 face" || { echo "   !! something is still missing"; exit 1; }
      return ;;
    "") ;;
    *) echo "usage: $0 face     (also: face install, face where; to stop it: $0 stop face)"; exit 1 ;;
  esac
  face_ready || { echo "It is not installed yet:  $0 face install"; exit 1; }
  command -v bwrap >/dev/null || { echo "This needs bubblewrap (the 'bwrap' command):  sudo apt install bubblewrap"; exit 1; }
  if face_up; then echo ">> The face program is already running."; return; fi
  mkdir -p "$LOG_DIR" "$FACE_DIR/run" "$FACE_DIR/home"
  # Not the card the speech model works on. Counted (28 Dec 2026): 50 pictures a second with the
  # speech model on the other card, 24 to 27 when both share one, and 25 are needed.
  # And of the cards that are left, the FULLER one that still has the room: the face is small
  # (6 GB), and Breeze on its fast paths needs 24 GB of one card, so the roomier card is left
  # for it. (A call starts both at the same moment, and the face is the quicker to choose.)
  voice=$(card_of "llama-server.*--port $VOICE_SAY_PORT --alias voice-" || card_of "voice_server\.py --worker ")
  FACE_CARD=$(fullest_card "$voice" 7000)
  echo ">> face: SoulX-FlashHead Lite on card ${FACE_CARD:-0}, asked through $sock. Ctrl-C here stops it."
  # "face_server.py --socket" in this order: "stop face" looks for it.
  ( face_box nonet python /opt/face_server.py --socket /trial/run/face.sock --code /trial/code \
      --model /trial/models/SoulX-FlashHead-1_3B --listener /trial/models/wav2vec2-base-960h --idle "$FACE_IDLE" ) >"$LOG_DIR/face.log" 2>&1
}

cmd_tavern() {
  # SillyTavern (https://docs.sillytavern.app): a chat page in the browser, built for long
  # conversations with a character. It does not load a model. Like chat.py, it sends your
  # messages to a backend's OpenAI-compatible address; what it adds is on its own side:
  # characters, saved chats, summaries, a searchable memory, and image generation.
  #   ./llm.sh serve            window 1: load a model, as always
  #   ./llm.sh tavern           window 2: start SillyTavern, then open its page in a browser
  # Its chats and settings live in $TAVERN_DIR/data, outside this repo.
  local url="http://127.0.0.1:$TAVERN_PORT" args=()
  if tavern_up; then
    echo ">> SillyTavern is already running: open $url in a browser."
    tavern_connect_note
    return
  fi
  [[ -f "$TAVERN_DIR/server.js" ]] || {
    echo "SillyTavern wasn't found in $TAVERN_DIR. Install it (it needs Node.js) with:"
    echo "  git clone https://github.com/SillyTavern/SillyTavern -b release \"$TAVERN_DIR\""
    echo "If it is somewhere else, set TAVERN_DIR in config.local.sh."
    exit 1
  }
  command -v node >/dev/null || { echo "SillyTavern needs Node.js, and the 'node' command wasn't found: https://nodejs.org"; exit 1; }
  if curl -s -m 2 -o /dev/null "$url"; then
    echo "Port $TAVERN_PORT is already used by another program (vLLM's default is 8000 too)."
    echo "Stop that program, or set another TAVERN_PORT in config.local.sh."
    exit 1
  fi
  echo ">> SillyTavern: open $url in a browser. Ctrl-C here stops it."
  echo ">> That address works only in a browser ON THIS MACHINE. From another computer, tunnel first:"
  echo "     ssh -L $TAVERN_PORT:localhost:$TAVERN_PORT you@this-machine    then open http://localhost:$TAVERN_PORT"
  echo "   (That command logs you in as usual and shows a prompt: that is the tunnel working. It lasts"
  echo "    for as long as that login stays open, and the browser to use is the one on the other computer.)"
  tavern_connect_note
  echo
  # --port: given even when it is the default, so that "llm.sh stop tavern" can find this process.
  # --listen=false: answer on 127.0.0.1 only, whatever SillyTavern's own config.yaml says.
  args=(--port "$TAVERN_PORT" --listen=false)
  # Over SSH there is no browser for it to open, so tell it not to try.
  [[ -n "${SSH_CONNECTION:-}" ]] && args+=(--browserLaunchEnabled=false)
  cd "$TAVERN_DIR"
  if [[ -d node_modules ]]; then
    NODE_ENV=production node server.js "${args[@]}"
  else
    # First run: SillyTavern's own start script downloads the packages it needs, then starts it.
    # (After updating SillyTavern with "git pull", run its ./start.sh once for the same reason.)
    ./start.sh "${args[@]}"
  fi
}

cmd_uchat() {
  # Unsloth's built-in terminal chat. Omit the model to pick from the ones you've downloaded.
  unsloth chat "$@"
  # Examples:
  #   unsloth chat unsloth/Qwen4-35B-A3B-GGUF --temperature 0.7 --max-seq-length 32768
  #   unsloth chat --system-prompt "Answer briefly." --max-new-tokens 512
  #   unsloth chat --help
}

# --- Update llama.cpp (the copy built from source), without breaking what works -----------
# llama.cpp changes every day, and a model that came out this week usually needs a version
# from this week. But the newest version does not always build or run on this machine. So:
#   1. the programs in use now are copied aside (build/bin-previous);
#   2. the newest source is fetched and built;
#   3. the new llama-server must start, and, if a small model is on disk, load it (on the
#      CPU, so a model that is in GPU memory is not disturbed) and answer one request;
#   4. if anything fails, the source and the programs are put back as they were.
# A model that is loaded keeps running on the version it was started with; the new version is
# used from the next "serve" on.
#   llm.sh update-llama            update, if there is anything new
#   llm.sh update-llama --check    only say whether there is anything new
#   llm.sh update-llama --back     go back to the programs from before the last update
llama_put_back() {      # $1 = the folder with the kept programs, $2 = where they belong
  local f
  for f in "$1"/*; do
    [[ -f "$f" ]] || continue
    rm -f "$2/$(basename "$f")"       # remove first: a program that is running can't be overwritten
    cp -p "$f" "$2/"
  done
}

llama_build_works() {   # $1 = the folder with the new programs. Says why if it doesn't.
  local bin="$1" gguf="$LLAMA_TEST_GGUF" port=8097 pid i ok=1
  "$bin/llama-server" --version >/dev/null 2>&1 || { echo "   the new llama-server does not start"; return 1; }
  if [[ -z "$gguf" ]]; then           # no test model named: take a small one from the cache, if any
    gguf=$(ls "$HF_HOME"/hub/models--unsloth--Qwen3-0.6B-GGUF/snapshots/*/*.gguf 2>/dev/null | head -1 || true)
  fi
  if [[ -z "$gguf" || ! -f "$gguf" ]]; then
    echo "   (no small test model on disk, so only 'does it start' was checked. For a fuller test:"
    echo "    $0 download unsloth/Qwen3-0.6B-GGUF:Q8_0   or set LLAMA_TEST_GGUF in config.local.sh)"
    return 0
  fi
  "$bin/llama-server" -m "$gguf" --host 127.0.0.1 --port "$port" -ngl 0 -c 2048 --no-webui >/dev/null 2>&1 &
  pid=$!
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
    sleep 2
    kill -0 "$pid" 2>/dev/null || break                       # it ended by itself: a failure
    if curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      curl -sf -m 60 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Say hi."}],"max_tokens":8}' 2>/dev/null | grep -q '"choices"' && ok=0
      break
    fi
  done
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  (( ok == 0 )) || echo "   the new llama-server could not load a small model and answer"
  return $ok
}

cmd_update_llama() {
  local mode="${1:-}" src="$LLAMA_SRC" bin keep old new count log jobs targets f
  bin="$src/build/bin"; keep="$src/build/bin-previous"
  if [[ ! -d "$src/.git" || ! -f "$src/build/CMakeCache.txt" ]]; then
    echo "There is no llama.cpp built from source in $src, so there is nothing to update here."
    echo "(A copy from Homebrew is updated with 'brew upgrade llama.cpp'; Unsloth updates its own.)"
    exit 1
  fi
  if [[ $mode == --back ]]; then
    [[ -d "$keep" ]] || { echo "No previous programs are kept in $keep."; exit 1; }
    old=$(cat "$keep.commit" 2>/dev/null || true)
    llama_put_back "$keep" "$bin"
    [[ -n "$old" ]] && git -C "$src" reset -q --hard "$old"
    echo "llama.cpp is back at the previous version: $("$bin/llama-server" --version 2>&1 | head -1)"
    echo "(The next update-llama fetches the newest version again.)"
    return 0
  fi
  if [[ -n "$(git -C "$src" status --porcelain --untracked-files=no)" ]]; then
    echo "The source in $src has changes of your own, so it is left alone. See them with:"
    echo "  git -C $src status"
    exit 1
  fi
  old=$(git -C "$src" rev-parse HEAD)
  git -C "$src" fetch -q origin || { echo "Could not reach the llama.cpp repository. Nothing was changed."; exit 1; }
  new=$(git -C "$src" rev-parse '@{upstream}')
  if [[ "$old" == "$new" ]]; then
    echo "llama.cpp is up to date: $(git -C "$src" log -1 --format='%h, %ad' --date=short)"
    return 0
  fi
  count=$(git -C "$src" rev-list --count "$old..$new")
  echo "llama.cpp: $count new changes since $(git -C "$src" log -1 --format='%h (%ad)' --date=short "$old")."
  [[ $mode == --check ]] && { echo "Install them with:  $0 update-llama"; return 0; }

  # 1. keep the programs that work now
  rm -rf "$keep"; cp -pR "$bin" "$keep"; echo "$old" > "$keep.commit"
  # Build the same programs as are there now (llama-server, llama-cli, ...).
  targets=""
  for f in "$bin"/llama-*; do [[ -x "$f" ]] && targets="$targets $(basename "$f")"; done
  jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
  log="$LOG_DIR/update-llama-$(date +%Y%m%d-%H%M%S).log"
  echo ">> building$targets with $jobs jobs (10 to 30 minutes). Details: $log"
  # 2. fetch and build   3. test
  if git -C "$src" merge -q --ff-only "$new" >"$log" 2>&1 &&
     cmake -S "$src" -B "$src/build" >>"$log" 2>&1 &&
     cmake --build "$src/build" --config Release -j "$jobs" --target $targets >>"$log" 2>&1 &&
     llama_build_works "$bin"; then
    echo "llama.cpp updated: $("$bin/llama-server" --version 2>&1 | head -1)"
    echo "The previous programs are kept in $keep (go back with: $0 update-llama --back)."
    if llama_up || llama_starting; then
      echo "The model that is loaded now keeps running on the previous version until it is next loaded."
    fi
  else
    # 4. put everything back
    echo "!! The new version did not build or did not pass the test. Putting the previous one back."
    grep -m 3 -i 'error' "$log" | sed 's/^/   /' || true
    git -C "$src" reset -q --hard "$old"
    llama_put_back "$keep" "$bin"
    echo "   llama.cpp is unchanged: $("$bin/llama-server" --version 2>&1 | head -1)"
    echo "   Often the cause is fixed upstream within days: the next update-llama tries again. Log: $log"
    exit 1
  fi
}

cmd_presets() {
  # Reads the names and notes straight out of preset() above, then runs each preset to see
  # which model and context size it sets. So a preset you add shows up here by itself.
  local line name note
  echo "PRESETS: a saved model + settings for llama.cpp (the llama-server backend)."
  echo "  Start one:  $0 serve <name>        Quick chat with no server:  $0 cli <name>"
  echo
  printf '  %-13s %-54s %s\n' "NAME" "MODEL (Hugging Face repo:quant, or a file)" "CONTEXT"
  sed -n '/^preset() {/,/^}/p' "$0" | grep -E '^  [a-z0-9-]+\)' | while IFS= read -r line; do
    name=${line%%\)*}; name=${name// /}
    note=""; case "$line" in *"#"*) note=${line#*# } ;; esac
    (   # in a subshell, so one preset's settings can't leak into the next
      preset "$name" "user/Repo-GGUF:QUANT" >/dev/null 2>&1 || true
      mark=" "; [[ $name == "$DEFAULT_PRESET" ]] && mark="*"
      printf '%s %-13s %-54s %s\n' "$mark" "$name" "${MODEL[1]}" "$CTX"
      [[ -n "$note" ]] && printf '  %-13s %s\n' "" "$note"
    )
  done
  echo
  echo "  * = this machine's default (what a plain '$0 serve' loads)."
  echo "  CONTEXT = how many tokens the model can see at once. [Linux] = too big for the Mac as written."
  echo "  Add your own: copy a block in preset() inside llm.sh (README.md, section 1, step 5)."
  echo
  echo "OTHER BACKENDS keep their own model lists, so they take a model name, not a preset:"
  echo "  $0 serve ollama <model>      Ollama              names:  ollama list"
  echo "  $0 serve lmstudio <model>    LM Studio           names:  lms ls"
  echo "  $0 serve mlx <hf-repo>       MLX (Mac only)      e.g. unsloth/Qwen4-35B-A3B-MLX-4bit"
  echo "  $0 studio                    Unsloth Studio      web UI; pick the model in the browser"
  echo "  $0 studio <preset>           Unsloth Studio      web UI with one of the presets above loaded"
  echo "                                      (add --lan to open it from other devices on your network)"
  echo "  $0 uchat [hf-model]          Unsloth chat        terminal chat, no server"
  echo "  ('$0 models' lists what is downloaded in every store.)"
  echo
  echo "Whichever one you load, talk to it with:  $0 chat"
}

cmd_help() {
  # Prints the comment block at the top of this file, without the leading "#".
  sed -n '2,/^# ====/p' "$0" | sed 's/^# \{0,1\}//'
}

# The braces make bash read this whole block before running any of it, and the "exit" at the
# end stops it reading further. Without that, saving a change to this file while a server is
# running could make the running copy misbehave when the server stops.
{
case "${1:-help}" in
  serve)   shift; cmd_serve "$@" ;;
  chat)    shift; cmd_chat "$@" ;;
  ask)     shift; cmd_ask "$@" ;;
  cli)     shift; cmd_cli "$@" ;;
  bench)   shift; cmd_bench "$@" ;;
  models)  cmd_models ;;
  find)    shift; cmd_find "$@" ;;
  quants)  shift; cmd_quants "$@" ;;
  download) shift; cmd_download "$@" ;;
  status)  cmd_status ;;
  stop)    shift; cmd_stop "$@" ;;
  studio)  shift; cmd_studio "$@" ;;
  tavern)  cmd_tavern ;;
  image)   shift; cmd_image "$@" ;;
  voice)   shift; cmd_voice "$@" ;;
  face)    shift; cmd_face "$@" ;;
  uchat)   shift; cmd_uchat "$@" ;;
  presets) cmd_presets ;;
  update-llama) shift; cmd_update_llama "$@" ;;
  help|-h|--help) cmd_help ;;
  *)       echo "Unknown command '$1'. The commands are:"; echo; cmd_help; exit 1 ;;
esac
exit 0
}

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
#        ssh -L 8080:localhost:8080 -L 8888:localhost:8888 -L 8000:localhost:8000 you@workstation
#     then browse to http://localhost:8080 (llama-server), http://localhost:8888 (Studio) or
#     http://localhost:8000 (SillyTavern).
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
