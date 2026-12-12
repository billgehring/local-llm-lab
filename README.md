# llm: running local models on the Linux workstation and the Mac

| File | What it is |
|---|---|
| `llm.sh` | Starts servers, chats, benchmarks, lists and finds models. Run `./llm.sh` with no arguments for the command list. Commented-out options are inside it. |
| `chat.py` | Terminal chat client. Works with **any** OpenAI-compatible server (llama-server, Ollama, LM Studio, vLLM...). |
| `config.local.sh` | This machine's settings (model cache folder, default preset...). Copy it from `config.local.sh.example`. Not committed to git. |
| `CLAUDE.md` | Notes for Claude Code (and humans) about the project's rules, including the privacy rules. |
| `logs/` | One log per `llm.sh serve` run. Not committed. |

| Machine | Memory for models | Notes |
|---|---|---|
| Linux workstation | 2× Quadro RTX 8000 (Turing) → **~94 GB** VRAM, plus 128 GB RAM for spill-over | NVIDIA CUDA, NVLink. Reached over SSH. |
| MacBook Pro M2 Max | **96 GB unified** memory; the GPU may use ~72 GB by default (can be raised) | Apple Metal. See section 5. |

The same scripts run on both machines: `llm.sh` detects which one it's on.

---

## 1. Trying another Hugging Face model (step by step)

### Step 1: Find a GGUF version of the model
llama.cpp (and therefore `llm.sh serve`) runs **GGUF** files only. Most popular models
have GGUF conversions uploaded by someone. Search:

```bash
./llm.sh find gemma-4            # any uploader
./llm.sh find qwen unsloth       # only uploads by "unsloth"
```
Or browse https://huggingface.co/models?library=gguf&sort=trending

Reliable GGUF uploaders: **unsloth** (Dynamic "UD-" quants, chat-template fixes),
**bartowski**, **ggml-org** (the llama.cpp team), and often the model's original
creator (e.g. `Qwen/...-GGUF`, `google/...-gguf`).

A repo **without** "GGUF" in the name (e.g. `Qwen/Qwen4-35B-A3B`) holds the original
`.safetensors` weights. Those are for Python/vLLM/training, not llama.cpp. See section 3.

### Step 2: Choose a quant (size against quality)
```bash
./llm.sh quants unsloth/gemma-4-26B-A4B-it-GGUF
```
shows every quant with its **total** size (split files added up). How to choose:

| Quant | Quality | Use when |
|---|---|---|
| `BF16` / `F16` | original | Rarely worth it. Q8 is practically identical at half the size. |
| `Q8_0`, `UD-Q8_K_XL` | ≈ lossless | The model fits easily (your Qwen4 setup). |
| `UD-Q6_K_XL`, `UD-Q5_K_XL` | excellent | A good default for medium models. |
| `UD-Q4_K_XL`, `Q4_K_M` | very good | **The usual sweet spot.** Use it for big models. |
| `UD-Q3_K_XL`, `IQ3_*` | noticeable loss | Only to squeeze in a much bigger model. |
| `Q2`, `IQ1`, `IQ2` | large loss | Experiments with huge models. |
| `MXFP4_MOE` | ≈ Q4 | A 4-bit format for MoE models (gpt-oss, Gemma MoE). |

**Will it fit?** Quant size + KV cache (context memory) + ~2 GB should be under ~94 GB.
The KV cache depends on the model and context length: from ~2 GB to 20+ GB at 128K tokens.
`-ctk q8_0 -ctv q8_0` halves it. If it's too big, the server's `--fit` (on by default)
moves part of the model into system RAM automatically. That works, but it is much slower,
except for MoE models with `--n-cpu-moe` (see the `ornith-122b` preset).

A bigger model at Q4 usually beats a smaller model at Q8.

**MoE against dense:** names like `35B-A3B` mean 35B total parameters with only 3B
**A**ctive per token. They are fast (your 70-80 tok/s), and you're limited mainly by
memory. Dense models (`27B`, `31B`) use every weight for every token: slower, often
smarter per GB.

### Step 3: Try it
```bash
./llm.sh serve hf unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL
./llm.sh chat                    # in a second pane
```
The text after `:` is matched against the file names, so use the quant name exactly as
`llm.sh quants` prints it. The first run downloads the files (shown in the server
window), and later runs load them from the cache.

### Step 4: Set the recommended sampling settings
Every model card (the repo's front page on Hugging Face) lists recommended settings,
typically "temperature=0.7, top_p=0.8, top_k=20". Unsloth repos have them near the top.
Try them live in the chat with `/temp 0.7`, `/top_p 0.8`, `/top_k 20`.

### Step 5: Save it as a preset when you like it
Copy a block in `preset()` in `llm.sh` and edit it:
```bash
  mymodel)          # note to self: size, what it's good at
    MODEL=(-hf unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL)
    CTX=65536
    EXTRA=(-ctk q8_0 -ctv q8_0)
    SAMPLE=(--temp 1.0 --top-p 0.95 --top-k 64)
    ;;
```
Then run `./llm.sh serve mymodel`.

### Special cases
- **Gated models** (you must click "agree" on the website first: some Llama, Gemma and
  Mistral repos). Create a token at https://huggingface.co/settings/tokens and put
  `export HF_TOKEN=hf_...` in `~/.bashrc`.
- **A GGUF file you downloaded yourself:** use the `local` preset (`-m /path/file.gguf`).
  For split files, point at `...-00001-of-0000N.gguf`. The other parts load automatically.
- **Images (vision):** if a repo has an `mmproj-*.gguf`, `-hf` downloads it and the model
  can read images (through the web UI at :8080). Add `--no-mmproj` to save ~1 GB of VRAM.
- **Thinking models** (Qwen, gpt-oss, DeepSeek-R1...): in the chat, `/think off` for fast
  answers. On the server, `--reasoning off` or `--reasoning-budget N`.
- **Downloading without serving** (e.g. overnight):
  `~/.unsloth/studio/unsloth_studio/bin/hf download unsloth/REPO-GGUF --include "*UD-Q4_K_XL*"`
  (that `hf` tool came with Unsloth. Add `alias hf=~/.unsloth/studio/unsloth_studio/bin/hf` to `~/.bashrc`.)

---

## 2. Reading the output of `llm.sh models`

There are **three separate model stores** on this machine. They don't share files, so the
same model downloaded by two programs takes up space twice.

### a) The Hugging Face cache (workstation: `/mnt/1tb_nvme_data/huggingface_cache/hub`)
Used by `llama-server -hf`, Unsloth Studio and any Python code. Its layout:
```
hub/models--unsloth--Qwen4-35B-A3B-GGUF/      ← one folder per repo ("--" replaces "/")
    blobs/          the actual data, named by checksum
    snapshots/3260a77d.../                    ← the repo's version (a git commit id)
        UD-Q8_K_XL/...-00001-of-00002.gguf    ← links into blobs/
```
That's why the old listing showed those long `snapshots/<hash>/` paths. The new
`llm.sh models` hides the hash and labels each file.

What you had, file by file:

| Item | What it is |
|---|---|
| `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` (40.5 GB) + `-00002-of-00002` (21.8 GB) | **The model itself**: one 62 GB model, split in two because Hugging Face limits file size. Both parts are needed. llama.cpp is given part 1 and finds part 2. |
| `mmproj-BF16.gguf`, `mmproj-F16.gguf` (0.9 GB each) | The **vision add-on** (multimodal projector) that lets Qwen4 read images. Two precisions of the same thing; the server loaded the BF16 one (it's in the log). Not a model by itself. |
| `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` (0.4 GB) | A small **speculative-decoding helper** (it only changes speed, never the answers). It appears to belong to the `draft-dflash` method. Your `--spec-type draft-mtp` setting uses the MTP layers built into the main file instead (the server log says "creating MTP draft context against the target model"), so this file is not used. |
| `unslothai/Qwen3-ASR-0.6B-GGUF` (1 GB) | A **speech-to-text** model (ASR = automatic speech recognition), almost certainly downloaded by Unsloth Studio for its audio features. Its `mmproj` is the *audio* encoder. Not a chat model. |
| `unsloth/bge-small-en-v1.5` (32 KB) | An **embedding** model (turns text into vectors for document search/RAG) used by Unsloth Studio. Only its config files are here, and the weights were never downloaded, so it's harmless. |

**Why the top line says `Q8_K_XL` but the files say `UD-Q8_K_XL`:** that first line comes
from `llama-cli --cache-list`, which prints the cache under its own short label. It's the
same download as the files listed underneath. When you *request* a model, use the name
as `llm.sh quants` prints it (`UD-Q8_K_XL`).

### b) Ollama (workstation: `/mnt/8tb_storage/models/ollama`; Mac: `~/.ollama/models`)
Ollama keeps its own copies in its own format (you have ~25 models there, several of them
large). Commands: `ollama list`, `ollama rm <name>`.
Note: Ollama's `qwen4:latest` (36 GB) is a separate copy and a different quant from your HF
Qwen4 (62 GB).

### c) LM Studio: `~/.lmstudio/models`
Only a small embedding model so far. List with `lms ls`; delete by removing the model's folder under `~/.lmstudio/models`.

### Freeing disk space
```bash
rm -rf /mnt/1tb_nvme_data/huggingface_cache/hub/models--ORG--REPO    # whole HF repo
hf cache rm model/ORG/REPO                                           # same, with the hf tool
ollama rm NAME
```

---

## 3. Other model servers (the general pattern)

Almost every local LLM server works the same way:
1. It **loads a model** onto the GPUs.
2. It **serves an OpenAI-compatible API** at `http://127.0.0.1:<port>/v1`.

So `chat.py` (and any OpenAI-compatible app on your laptop) works with all of them. Only the URL changes:

```bash
python3 ./chat.py --url http://127.0.0.1:PORT [--model NAME]
# or through llm.sh:
./llm.sh chat --url http://127.0.0.1:PORT --model NAME
```
Inside the chat, `/model` lists what the server offers and `/model NAME` switches.

| Server | Port | Model format | Start / get models | Notes |
|---|---|---|---|---|
| **llama-server** (llama.cpp) | 8080 (set in `llm.sh`) | GGUF | `./llm.sh serve ...` | Most control; full speed stats in `chat.py`. |
| **Ollama** | 11434 | Ollama library, or any HF GGUF | already running as a system service. `ollama pull qwen3.8`, `ollama run hf.co/unsloth/REPO-GGUF:UD-Q4_K_XL` | Easiest; loads models on demand. `chat.py` tested with it. |
| **LM Studio** (`lms`) | 1234 | GGUF (+ MLX on Macs) | `lms get <name>`, `lms load <name> -c 32768 --gpu max`, `lms server start` | `lms` is at `~/.lmstudio/bin/lms`. |
| **Unsloth Studio** | 8888 | GGUF + HF | `./llm.sh studio`, then use the browser through an SSH tunnel | Runs llama-server underneath. Also does fine-tuning. Terminal chat: `./llm.sh uchat`. |
| **vLLM** / **SGLang** | 8000 / 30000 | safetensors (original HF repos), AWQ, GPTQ | `pip install vllm` (in a venv), `vllm serve Qwen/REPO --tensor-parallel-size 2` | For many simultaneous users and high throughput. Not installed. **Turing caveats:** no BF16/FP8 in hardware, so use `--dtype half`, and check that the current release still supports compute capability 7.5 before installing. |

**Try the same model in Ollama** (handy for comparisons):
```bash
ollama run hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL     # downloads into Ollama's store
./llm.sh chat --url http://127.0.0.1:11434 --model hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL
```

### ⚠️ Only one server should hold a big model at a time
Every server reserves GPU memory for its model. With llama-server holding 60+ GB, an
Ollama model that loads will be squeezed or fall back to the CPU (or the reverse).
- See who is using the GPUs: `nvidia-smi` (or `./llm.sh status`)
- Ollama: `ollama ps` lists loaded models; `ollama stop NAME` unloads one. It unloads
  idle models after 5 minutes by itself.
- LM Studio: `lms ps`, `lms unload --all`
- llama-server: `./llm.sh stop`
- To run two models side by side, give each its own GPU:
  `CUDA_VISIBLE_DEVICES=1 ./llm.sh serve small` (change `PORT` too).

### Comparing servers fairly
- Use the **same model file and quant**. Ollama's `qwen4:latest` is not the same as
  `UD-Q8_K_XL`.
- Use the same prompts, settings (`/temp`, `/think`) and context size.
- Ignore the first reply: it includes loading time (Ollama's first reply in my test took
  126 s to start, and the next 0.3 s).
- Speed stats: llama-server (and recent Ollama) report exact numbers. For other servers,
  `chat.py` estimates the speed from token counts and marks it `(est.)`.
- "Thinking off": `chat.py` sends the llama.cpp switch, plus `reasoning_effort: "none"`
  for non-llama.cpp servers, which is what Ollama needs.

---

## 5. On the Mac (MacBook Pro M2 Max, 96 GB)

Everything above works on the Mac too, with these differences.

### One-time setup
```bash
# 1. Copy this folder to the Mac (or clone it from GitHub once it's there), then:
cd ~/llm && cp config.local.sh.example config.local.sh     # edit if needed
# 2. llama.cpp programs: llm.sh finds Unsloth's copy (~/.unsloth/llama.cpp/build/bin)
#    or Homebrew's automatically. If neither exists:
brew install llama.cpp
# 3. jq, for "llm.sh find" and "llm.sh quants" (newer macOS versions may already include it):
brew install jq
# 4. Model cache location: run  echo $HF_HOME
#    Empty means the default, ~/.cache/huggingface, which is fine on the internal SSD.
#    To use another disk, add  export HF_HOME=/Volumes/...  to ~/.zshrc (the Mac uses zsh,
#    so ~/.bashrc isn't read).
```
`chat.py` uses only Python's standard library, so the Mac's built-in `python3` works.

### Memory: what fits
The GPU and CPU share the 96 GB. By default macOS lets the GPU use roughly **72 GB**.
You can raise that until the next reboot:
```bash
sudo sysctl iogpu.wired_limit_mb=86016     # 84 GB for the GPU, ~12 GB left for macOS
sudo sysctl iogpu.wired_limit_mb=0         # back to the default
```
Quit big apps (browsers, Docker) before loading a large model. `./llm.sh status` shows the
current limit and memory pressure.

| Preset | Size | On the Mac |
|---|---|---|
| `small`, `gptoss20` | 5-13 GB | Easy |
| `gemma4-moe`, `coder`, `qwen38-27b`, `gemma4-31b` | 23-31 GB | Fine |
| `qwen4-q4` (the Mac's default) | 36 GB | Fine, with a long context |
| `qwen4` (UD-Q8_K_XL) | 62 GB | Only with the raised limit, and `-c 32768` |
| `ornith-122b` | 79 GB | No. Try `UD-IQ2_XXS` (~41 GB) or `UD-Q3_K_XL` (59 GB, raised limit) with `serve hf` |

The `-sm`, `-ts`, `--n-cpu-moe` and `CUDA_VISIBLE_DEVICES` options are for the workstation's
NVIDIA GPUs and don't apply on the Mac.

### Speed: what to expect
- The M2 Max reads memory at ~400 GB/s, against ~670 GB/s for *each* RTX 8000. Expect
  generation to be noticeably slower than on the workstation, and still comfortable with MoE
  models (`A3B`, `A4B`), which read only a few GB per token.
- **Prompt processing (reading long input) is much slower on the Mac.** This matters for
  pasting long transcripts: watch "prompt tok/s" in `chat.py`.
- Run the same prompts on both machines and compare the stats lines.

### MLX: Apple's own format (often faster on the Mac)
Besides GGUF, many models come in **MLX** format (repos named `...-MLX-4bit`, e.g.
`unsloth/Qwen4-35B-A3B-MLX-4bit`). Ways to run them, all OpenAI-compatible, so `chat.py` works:
- **LM Studio**: choose an MLX version when downloading. Server on port 1234.
- **Unsloth**: `unsloth chat unsloth/Qwen4-35B-A3B-MLX-4bit`, or Unsloth Studio.
- **mlx-lm** (Apple's tool): `pip install mlx-lm` in a virtual environment, then
  `mlx_lm.server --model unsloth/Qwen4-35B-A3B-MLX-4bit --port 8081`, then
  `./llm.sh chat --url http://127.0.0.1:8081`.
  Use port 8081 because its default (8080) clashes with llama-server.
Compare the same model as GGUF (llama.cpp) and MLX on the Mac; the faster one varies by model.

### Using the workstation's models from the Mac
With an SSH tunnel, `chat.py` on the Mac can talk to the workstation's server:
```bash
ssh -L 8080:localhost:8080 you@workstation   # keep this open (on the Mac)
./llm.sh chat                                # on the Mac: chats with the workstation's model
```
Don't run a local llama-server on 8080 at the same time. To use both, pick another
local port (e.g. `-L 9080:localhost:8080`, then `./llm.sh chat --url http://127.0.0.1:9080`).

---

## 6. Confidential data (planned: therapy notes and transcripts)

Running models locally is the right foundation, because nothing has to leave the machine. But
**local doesn't by itself mean HIPAA-compliant.** Compliance also covers device security,
access control, retention, audit and your organization's policies. Check with your
institution's privacy/compliance office before using any real patient data. Technical basics
for this project:

- **Full-disk encryption** on both machines: FileVault on the Mac (System Settings → Privacy &
  Security). On Linux, check with `lsblk -f` (look for `crypto_LUKS`); the model drives don't
  need it, but any drive holding transcripts does.
- **Servers listen only on 127.0.0.1** (the default here). Never `--host 0.0.0.0`,
  `unsloth studio -H 0.0.0.0` or Studio's `--cloudflare` public link while real data is in use.
- **No cloud services** in the data path. Set `HF_HUB_OFFLINE=1` while processing so nothing
  even checks for updates.
- **Treat outputs as PHI**: `logs/`, saved chats (`chat-*.json`), Ollama/LM Studio histories.
  The `.gitignore` keeps these, plus `data/` and audio files, out of git. Keep real data
  outside this folder entirely.
- **AI coding assistants (including Claude Code) send what they read to their cloud service.**
  Develop and test with *synthetic* (made-up) transcripts only. Never open real notes or
  transcripts in a Claude Code session, and never paste them into one.

---

## 7. Small glossary
- **GGUF**: a single-file model format for llama.cpp, Ollama and LM Studio.
- **Quant (quantization)**: storing weights with fewer bits (Q4 = ~4 bits) for a smaller, faster model at a small quality cost.
- **Context (`-c`)**: how many tokens the model can see at once (your conversation + its answer).
- **KV cache**: GPU memory holding the context. It grows with `-c`.
- **MoE (`A3B`)**: Mixture of Experts. Only some of the weights are used per token.
- **Speculative decoding (MTP, draft)**: a fast guesser proposes tokens and the big model checks them. Same output, faster.
- **mmproj**: an image or audio encoder attached to a language model.
- **MLX**: Apple's machine-learning framework and model format for Apple Silicon Macs.
- **PHI**: Protected Health Information, which HIPAA covers.
- **tok/s**: prompt tok/s = reading speed; gen tok/s = writing speed (the one you feel).
