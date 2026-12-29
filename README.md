# llm: running local models on the Linux workstation and the Mac

| File | What it is |
|---|---|
| `llm.sh` | The one script for everything: loads a model with llama.cpp, Ollama, LM Studio, MLX or Unsloth, chats with it, benchmarks, lists and finds models. Run `./llm.sh` with no arguments for the command list. Commented-out options are inside it. |
| `chat.py` | Terminal chat client. Works with **any** OpenAI-compatible server (llama-server, Ollama, LM Studio, vLLM...). |
| `voice_server.py` | Runs the speech models that are Python programs (Breeze TTS 2, Chatterbox Turbo) for the texting app. Started by `llm.sh voice breeze` and `llm.sh voice chatterbox`. |
| `face_server.py` | Runs the model that draws a talking face (SoulX-FlashHead Lite) for the texting app's calls. Started by `llm.sh face`, shut in a box with no network. `face_flashhead.patch` and `face_needs.txt` belong to it. |
| `config.local.sh` | This machine's settings (model cache folder, default preset...). Copy it from `config.local.sh.example`. Not committed to git. |
| `CLAUDE.md` | Notes for Claude Code (and humans) about the project's rules, including the privacy rules. |
| `logs/` | One log per `llm.sh serve` run. Not committed. |

| Machine | Memory for models | Notes |
|---|---|---|
| Linux workstation | 2× Quadro RTX 8000 (Turing) → **~94 GB** VRAM, plus 128 GB RAM for spill-over | NVIDIA CUDA, NVLink. Reached over SSH. |
| MacBook Pro M2 Max | **96 GB unified** memory; the GPU may use ~72 GB by default (can be raised) | Apple Metal. See section 5. |

The same scripts run on both machines: `llm.sh` detects which one it's on.

---

## 0. Quick start: the same three steps for every tool

llama.cpp, Ollama, LM Studio and MLX all do the same job: they load a model into GPU memory
and offer it at a local web address. `llm.sh` calls each of them a **backend**. You pick one
when you load a model, and everything after that is the same:

```bash
./llm.sh serve ...     # 1. load a model with ONE backend (table below)
./llm.sh chat          # 2. talk to it: it finds whichever backend has a model loaded
./llm.sh stop          # 3. unload everything and free the GPU memory
```

| To load a model with... | Run | What you name | Returns to the prompt? |
|---|---|---|---|
| **llama.cpp** (most control, best speed stats) | `./llm.sh serve [preset]` | a preset from `./llm.sh presets`; none = this machine's default | No. It stays in the foreground, so chat from a second window. Ctrl-C stops it. |
| **llama.cpp**, any Hugging Face GGUF | `./llm.sh serve hf user/Repo-GGUF:QUANT` | a repo and quant (section 1) | No, as above |
| **Ollama** (easiest) | `./llm.sh serve ollama <model>` | a name from `ollama list` | Yes. Ollama runs as a background service. |
| **LM Studio** | `./llm.sh serve lmstudio <model>` | a name from `lms ls` | Yes |
| **MLX** (Mac only) | `./llm.sh serve mlx <hf-repo>` | an MLX repo on Hugging Face | No, like llama.cpp |
| **Unsloth Studio** (web UI, fine-tuning) | `./llm.sh studio` | you pick the model in the browser | No. It has its own chat, so `./llm.sh chat` doesn't apply. |
| **Unsloth Studio** with a preset | `./llm.sh studio <preset>` | a preset from `./llm.sh presets` | No, as above. The preset's model and settings are loaded for you. |

**Presets belong to llama.cpp only.** A preset is a saved model plus its llama-server settings
(context size, GPU options, sampling). Ollama and LM Studio keep their own model lists and
settings, so they take a model name instead. `./llm.sh presets` shows each preset's model
and context size, and repeats the table above in short form.

Useful at any time:

```bash
./llm.sh status          # what each backend has loaded, and GPU memory
./llm.sh chat ollama     # name the backend yourself (llama, ollama, lmstudio, mlx)
./llm.sh ask "question"  # one question, one answer
./llm.sh stop ollama     # unload just one backend
./llm.sh models          # every model on disk, in all three stores
```

Load one big model at a time. `serve` warns you when another backend already holds one.

**Prefer a browser to the terminal?** Three choices, all reached at `127.0.0.1` (from another
computer: through an SSH tunnel, see the bottom of `llm.sh`):

- `./llm.sh serve <preset>`, then open `http://127.0.0.1:8080`. This is llama-server's own
  chat page. It uses the preset's settings by itself.
- `./llm.sh studio <preset>`, then open `http://127.0.0.1:8888`. Unsloth Studio loads the
  preset's model and is given its settings. Studio's tools (such as web search) are switched
  off in this mode, so nothing typed into the chat is sent off the machine by a tool.
- `./llm.sh serve <preset>` in one window and `./llm.sh tavern` in another, then open
  `http://127.0.0.1:8000`. This is SillyTavern (below).

**SillyTavern: characters, saved chats and memory.** [SillyTavern](https://docs.sillytavern.app)
is a *front end*: a chat page that loads no model itself. Like `chat.py`, it sends your
messages to whichever backend has a model loaded. What it adds is on its own side:
characters, chats that are kept, summaries of old turns, a searchable memory and image
generation. `./llm.sh tavern` starts it on `127.0.0.1` only and prints what to enter on its
page to connect it. You do that once:

| On SillyTavern's page (plug icon) | Value |
|---|---|
| API | Chat Completion |
| Chat Completion Source | Custom (OpenAI-compatible) |
| Custom Endpoint (Base URL) | `http://127.0.0.1:8080/v1` for llama.cpp (`tavern` prints the right one) |
| API key | leave empty |

That address is used by SillyTavern's program on the workstation, not by your browser. So
from a laptop you tunnel only SillyTavern's own port (`ssh -L 8000:localhost:8000 you@workstation`)
and the address above stays as it is. That `ssh` command logs you in and shows the
workstation's prompt as usual: that is the tunnel working, and it lasts for as long as the
login stays open. Then open `http://localhost:8000` in the laptop's browser. Three things move from `llm.sh` into SillyTavern:
- **Sampling.** It sends its own temperature, top-p and so on with every message, so the
  preset's values no longer apply. Set them in its left panel.
- **Context size.** Same panel: tick "Unlocked" and set it no higher than the preset's `CTX`.
  SillyTavern uses the number to decide how much history to send.
- **System prompt.** A preset's `SYSTEM_FILE` is not sent. Paste the text into the
  character's Description.

`./llm.sh status` shows whether it is up, and `./llm.sh stop tavern` stops it. Plain `stop`
leaves it running, because it holds no GPU memory. Its chats and settings are kept in
`~/SillyTavern/data`, outside this repo (`TAVERN_DIR` in `config.local.sh` if yours is
elsewhere). Treat that folder like saved chats: it holds everything typed into it.

**Why `http://192.168.1.100:8888` doesn't open by default.** `llm.sh` starts every server on
`127.0.0.1`, an address that only programs on the same machine can reach. From another
computer you have two choices:

- An SSH tunnel (works for any of the pages, and is encrypted):
  `ssh -L 8888:localhost:8888 you@workstation`, then open `http://localhost:8888` on the laptop.
- For Unsloth Studio only, `./llm.sh studio <preset> --lan` listens on the whole local network
  (the same as `unsloth studio -H 0.0.0.0`), so `http://<workstation address>:8888` opens from
  any device. Studio still asks for its password, but the traffic is not encrypted. Fine for
  experiments at home; never use it while confidential data is in use (section 6).

A preset's system prompt file (`SYSTEM_FILE`) is not loaded by either page: paste its text into
the page's system prompt box.

---

## 1. Trying another Hugging Face model (step by step)

### Step 1: Find a GGUF version of the model
llama.cpp (and therefore `llm.sh serve`) runs **GGUF** files only. Most popular models
have GGUF conversions uploaded by someone. Search:

```bash
./llm.sh find gemma-4            # any uploader
./llm.sh find qwen unsloth       # only uploads by "unsloth"
./llm.sh find --new "gemma roleplay"   # several words in quotes; --new: newest first, --liked: most liked first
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
`llm.sh quants` prints it. Without `:QUANT`, llama.cpp takes `Q4_K_M` if the repo has one.
A number after the model sets the context size in tokens (the default is 32768):
`./llm.sh serve hf unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL 65536`. This is also the command
the texting app runs for a model added on its Settings screen.

**If a new model will not load** ("unknown model architecture" in the server's output), the
llama.cpp on this machine is older than the model. Update it:
```bash
./llm.sh update-llama --check    # is there a newer llama.cpp?
./llm.sh update-llama            # build it, test it, switch to it (10 to 30 minutes)
./llm.sh update-llama --back     # go back to the version from before the last update
```
This is for a llama.cpp built from source in `~/llama.cpp` (the workstation). The new version
replaces the old one only if it builds and passes a quick test: `llama-server` must start,
load a small model on the CPU and answer one request. Otherwise the source and the programs
are put back as they were, and the command says so. A model that is loaded keeps running on
the version it was started with. The nightly `~/bin/update-all` runs this too. The test model
is `unsloth/Qwen3-0.6B-GGUF` if it is in the cache, or the file named by `LLAMA_TEST_GGUF` in
`config.local.sh`; with neither, only "does it start" is checked.

What you will see in the server window:
1. **Download** (first run only). llama-server prints nothing while it downloads, so `llm.sh`
   reports it every 10 seconds: `>> downloading: 16.1 GB of 23.7 GB (68%), 89 MB/s, about 1 min left`.
   Public models need no account and no API key. Later runs load from the cache.
2. **Load** into GPU memory, up to a minute or two for a big model.
3. `>> READY`. Now run `./llm.sh chat` in the second pane.

Until then `./llm.sh status` says `STARTING`, and `./llm.sh chat` tells you to wait.
The line `security: no API key is set` in the server's output is about llama-server's own
address, not Hugging Face. It is fine here because only this machine can connect.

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

**A preset with a persona or standing instructions (a "system prompt").** Put the text in a
plain file next to `llm.sh` and add `SYSTEM_FILE=myprompt.txt` to the preset (see the
`creative` preset). llama-server has no option to load such a file, so the chat sends it:
`./llm.sh chat --system-file myprompt.txt`. `serve` prints that exact command when the model
is ready. `./llm.sh cli mymodel` loads the file by itself.

**Picking a chat up again later.** The model remembers nothing between turns: a "chat" is the
list of messages, which the client sends again in full every time. Keeping a chat therefore
means writing that list to a file, and `chat.py` does it for you once the chat has a name:
```bash
./llm.sh chat --resume janey     # continue chat-janey.json; the first time, this starts it
./llm.sh chat --resume           # continue whichever saved chat you used last
./llm.sh chat --resume janey --system-file janey.txt   # same history, edited system prompt
```
The file is written again after every reply, so closing the window loses nothing. When you
come back it shows the last exchange, then carries on. Inside the chat: `/save NAME` gives the
current chat a name (and saves it from then on), `/load NAME` switches to another one,
`/chats` lists them, and `/reset` starts an unsaved new conversation without touching the file.
- **Names.** `janey` means `chat-janey.json`. `/save` with no name uses
  `chat-<date>-<time>.json`. A name ending in `.json` or containing a folder is used as typed.
- **Where.** In the folder you run the command from, so run it from the same place each time.
  The files are readable only by you and are git-ignored (`chat-*.json`).
- **What is kept.** The system prompt, every turn, and the sampling settings you changed.
- **The limit.** A resumed chat keeps growing, and the whole of it must fit in the model's
  context (`CTX` in the preset). When it no longer fits, the server reports an error; a long
  chat then needs older turns summarized or dropped, which `chat.py` does not do yet.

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
  Some models have levels of thinking instead of an off switch. Mistral 5 Nano (the
  `mistral5` presets) always thinks, at `low`, `high` or `max`: `--reasoning-effort low` on
  the server gives the shortest. `/think off` does not change it.
  Both `mistral5` presets load the model's picture-reading file (3.4 GB) with it, so the texting
  app can show the model photos; add `--no-mmproj` to a preset's `EXTRA` to leave it out.
  The `mistral5` preset uses a copy of Unsloth's chat template with one line added
  (`templates/mistral5-unsloth.jinja`). The original made a long conversation wait before
  every reply (about 55 seconds at 3,000 turns); the text sent to the model is the same.
- **Downloading without serving** (e.g. overnight, or before going offline):
  ```bash
  ./llm.sh download unsloth/REPO-GGUF:UD-Q4_K_XL --dry-run   # which files, how big; downloads nothing
  ./llm.sh download unsloth/REPO-GGUF:UD-Q4_K_XL             # into the cache; then serve hf ... as usual
  ./llm.sh download unsloth/REPO                             # a whole repo (e.g. weights for fine-tuning)
  ```
  The quant name works as with `serve hf` (upper/lower case doesn't matter). A download that
  stops partway resumes when you run the command again, and files you already have are
  skipped. Options after the repo go to Hugging Face's `hf download` tool (e.g. `--local-dir`).
  `llm.sh` finds a working `hf` (yours, or the copy that came with Unsloth Studio); to install
  your own: `pipx install "huggingface_hub[cli]"`. If `HF_HUB_OFFLINE=1` is set, it refuses to
  download and tells you how to override it for that one command.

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

So `chat.py` (and any OpenAI-compatible app on your laptop) works with all of them. Only the
URL and the model name change, and `./llm.sh chat` fills those in for the backends it knows
(section 0). For any other server, give them yourself:

```bash
./llm.sh chat --url http://127.0.0.1:PORT --model NAME
# which is the same as:
python3 ./chat.py --url http://127.0.0.1:PORT --model NAME
```
Inside the chat, `/model` lists what the server offers and `/model NAME` switches.

When several backends have a model loaded, `./llm.sh chat` picks the first of llama.cpp,
MLX, Ollama, LM Studio, and prints which one it chose. Name one to override:
`./llm.sh chat ollama`.

| Server | Port | Model format | Start / get models | Notes |
|---|---|---|---|---|
| **llama-server** (llama.cpp) | 8080 (set in `llm.sh`) | GGUF | `./llm.sh serve ...` | Most control; full speed stats in `chat.py`. |
| **Ollama** | 11434 | Ollama library, or any HF GGUF | `./llm.sh serve ollama <model>`. Get models with `ollama pull qwen3.8` or `ollama pull hf.co/unsloth/REPO-GGUF:UD-Q4_K_XL` | Easiest. Already running as a system service, and it chooses the context size and GPU split itself (`./llm.sh status` shows them). |
| **LM Studio** (`lms`) | 1234 | GGUF (+ MLX on Macs) | `./llm.sh serve lmstudio <model>`. Get models with `lms get <name>` | `lms` is at `~/.lmstudio/bin/lms`. Set the context length with `LMS_CTX` in `config.local.sh`. |
| **mlx-lm** (Mac only) | 8081 (set in `llm.sh`) | MLX | `./llm.sh serve mlx <hf-repo>` | See section 5. |
| **Unsloth Studio** | 8888 | GGUF + HF | `./llm.sh studio [preset]`, then use the browser through an SSH tunnel | Runs its own llama-server underneath. Also does fine-tuning. Terminal chat: `./llm.sh uchat`. |
| **vLLM** / **SGLang** | 8000 / 30000 | safetensors (original HF repos), AWQ, GPTQ | `pip install vllm` (in a venv), `vllm serve Qwen/REPO --tensor-parallel-size 2` | For many simultaneous users and high throughput. Not installed. **Turing caveats:** no BF16/FP8 in hardware, so use `--dtype half`, and check that the current release still supports compute capability 7.5 before installing. |

**Try the same model in Ollama** (handy for comparisons):
```bash
ollama pull hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL    # downloads into Ollama's store
./llm.sh serve ollama hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL
./llm.sh chat
```

### ⚠️ Only one server should hold a big model at a time
Every server reserves GPU memory for its model. With llama-server holding 60+ GB, an
Ollama model that loads will be squeezed or fall back to the CPU (or the reverse).
- See who is using the GPUs: `./llm.sh status` (every backend, plus `nvidia-smi`'s numbers)
- Free everything: `./llm.sh stop`. One backend only: `./llm.sh stop llama`, `stop ollama`,
  `stop lmstudio`, `stop mlx` or `stop studio`.
- What `stop` does underneath: it ends the llama-server (or mlx_lm.server) process; for
  Ollama it runs `ollama stop NAME` for each loaded model and leaves the service running;
  for LM Studio it runs `lms unload --all` and `lms server stop`.
- Ollama also unloads an idle model by itself: after 30 minutes when loaded with
  `./llm.sh serve ollama` (`OLLAMA_KEEP_ALIVE` in `config.local.sh`), otherwise after 5.
- Unsloth Studio: `./llm.sh stop studio` (or plain `stop`) does the same as Ctrl-C in its
  window. It needs about 10 seconds to unload its model.
- To run two models side by side, give each its own GPU:
  `CUDA_VISIBLE_DEVICES=1 ./llm.sh serve small` (change `PORT` too).

### Voices: speech beside the chat model
Two small models, each in a llama-server of its own. The texting app starts them and uses them
for voice notes; nobody types into them here.

```bash
./llm.sh voice download    # one time: the model files, about 6 GB, into the Hugging Face cache
./llm.sh voice say         # VoxCPM2: words in, sound out (port 8181), on the card with the most free memory
./llm.sh voice hear        # Qwen3-ASR 0.6B: sound in, words out (port 8182), on the processor
./llm.sh stop voice        # stop both
```

`voice say` takes about 8 GB while it works. Each server unloads its model after ten idle
minutes (`VOICE_IDLE`) and loads it again when asked for something. Both answer on this
machine only and are started with `--offline`.

**Two more models that speak**, so that the texting app can compare them with VoxCPM2 (its
Settings screen, "Voice notes"). They are Python programs and cannot run in llama-server, so
each gets a folder of its own under `~/voice-engines` (`VOICE_DIR`) and runs behind
`voice_server.py`, which answers at the same kind of address:

```bash
./llm.sh voice install breeze       # one time: Breeze TTS 2, about 13 GB in all
./llm.sh voice install chatterbox   # one time: Chatterbox Turbo, about 10 GB in all
./llm.sh voice breeze               # port 8183; the model loads with the first request
./llm.sh voice chatterbox           # port 8184
./llm.sh voice engines              # which of the three are set up, one name a line
./llm.sh stop voice                 # stops these too
```

| | licence | card memory | work for a second of sound | can it invent a voice? |
|---|---|---|---|---|
| VoxCPM2 | Apache 2.0 | 8 GB | 0.6 to 0.7 s | yes, from a description |
| Breeze TTS 2 | weights: research and **non-commercial** use only | 16 GB | about 2 s | yes, from a description |
| Breeze TTS 2 on its fast paths | the same | 24 GB | 0.9 s | yes |
| Chatterbox Turbo | MIT | 3 GB | 0.4 s | no: it goes on from a clip |

Measured on the two RTX 8000 cards on 24 Dec 2026. Breeze is made for newer cards: its maker
loads it with "bfloat16" numbers, which these cards do not have. `VOICE_BREEZE_NUMBERS` in
`llm.sh` says what was tried (`float32` is the setting; `float16` does not work at all). Every
clip Chatterbox makes carries its maker's watermark, which cannot be heard.

**Breeze's fast paths** (29 Dec 2026). Breeze's maker ships a faster way to run it ("fast-all":
the steps of the model are recorded once and replayed). Counted here on eight sentences of a
call in an invented voice: 0.91 s of work for a second of sound against 1.86 s, the first sound
after 0.19 s against 0.39 s, the same words (16 clips of 16). Only that way is sound made
faster than it is played, so only that way can a sentence of a call be heard while it is being
made. The price is 24 GB of one card against 15, and about a minute for every load (55 to 98 s
in six loads; the first one ever compiles, and what it compiled is kept in
`~/voice-engines/breeze/compiled`). So `VOICE_BREEZE_FAST=auto` loads the model that way only
when a request asks for it (`"fast": true`: the texting app's calls do, its voice notes do not)
and a card has 24.6 GB to spare; the model that was loaded the usual way is stopped first. Of
two cards that have the room it takes the fuller one, so that the other is left to ComfyUI and
the face. A voice note that comes while the model is loaded this way is made by it as well
(tried with a manner, an invented voice and a note of 23 seconds: the right words in 8 clips
of 8). `/health` says `loading` while a model loads, and `fast` only once it is ready. A
request can also ask for the clip while it is made (`"stream": true`): a WAV heading without a
length, then the sound as it comes, as llama-server does it for VoxCPM2; whoever stops reading
stops the model too. `on` loads it that way always, `off` never.

The model is held by a second copy of `voice_server.py` (the "worker"), started on the card
with the most free memory and stopped after `VOICE_IDLE` quiet seconds, which gives back all
of its memory. Like the others: this machine only, never online once installed, and no words
in any log.

### A face: a portrait that speaks, for the texting app's calls
One small model (SoulX-FlashHead Lite, Apache 2.0) is given one picture of a face and the
sound of speech, and draws that face speaking: 24 pictures for every 0.96 seconds of sound,
512 by 512. The texting app starts it when a call asks for "Video"; nobody types into it here.

```bash
./llm.sh face install      # one time: its maker's code, a Python of its own, the model (16 GB, two minutes)
./llm.sh face              # start it; it ends by itself after ten quiet minutes (FACE_IDLE)
./llm.sh face where        # the socket file a program asks it through (nothing if it is not installed)
./llm.sh stop face
```

Everything is in one folder, `~/face-trial/flashhead` (`FACE_DIR`): the maker's code at one
fixed commit, a Python environment with pinned versions (`face_needs.txt`), the model's files.

**It runs shut in.** The code that draws is its maker's, so `llm.sh` starts it inside
bubblewrap (`bwrap`): it sees its own folder, the system's programs read-only and the
graphics cards, and it has **no network at all**. That is also why it has no port. A program
asks it through a socket file, `~/face-trial/flashhead/run/face.sock`, which only your user
can open. Only `face install` is let onto the network, to fetch the code and the files, and
it is given no account and no key. `face_server.py`, which is ours, stands between the
socket and the model: it takes a picture and sound, hands back pictures, and writes nothing
of either anywhere, not to a file and not to its log (the log says "ready" and the kind of
an error).

| | measured on one RTX 8000, 28 and 29 Dec 2026 |
|---|---|
| card memory | about 6 GB |
| start | 30 to 37 s (the first start ever: two and a half minutes, while it compiles) |
| one piece (0.96 s of picture) | 0.54 to 0.57 s when nothing else works on that card (235 pieces) |
| the same, while the chat model writes (it lies across both cards) | 0.64 to 0.76 s (241 pieces): still ahead |
| the same, while ComfyUI makes a picture on that card | 1.19 s: slower than it is watched |
| the same, with the speech model working on that card | 0.9 to 1.0 s (24 to 27 pictures a second, and 25 are needed) |

So it has to have a card to itself while it draws. `llm.sh face` takes a card that no speech
model is on (`voice say`, or the worker of `voice breeze` or `voice chatterbox`), and of the
cards that have the room the FULLER one: the face is small, and Breeze on its fast paths needs
24 GB of one card, so the roomier card is left for it. The speech models in turn avoid the
face's card where another has the room. The model's maker ships it in "bfloat16" numbers, which these cards
do slowly (6 pictures a second); `FACE_NUMBERS=float16` and the two changed lines in
`face_flashhead.patch` are what make it fast here. On a newer card neither should be needed.

### Pictures: ComfyUI beside the chat model
`./llm.sh image` starts [ComfyUI](https://github.com/Comfy-Org/ComfyUI), a server that makes
pictures with image models the way llama-server makes text. Nobody types into it here: the
texting app sends it a job and fetches the finished picture.

```bash
./llm.sh image install     # one time: ComfyUI at a fixed release, in ~/ComfyUI, with its own Python
./llm.sh image download    # one time: the model files, about 36 GB, into the Hugging Face cache
./llm.sh image             # start it (port 8188, this machine only); Ctrl-C or "stop image" ends it
./llm.sh image models      # the model files it can see
./llm.sh image files <owner/Repo>                  # the .safetensors files in a Hugging Face repository
./llm.sh image get <kind> <owner/Repo> <file>      # fetch one more file from Hugging Face and link it in
./llm.sh image info civitai <number>               # what Civitai says about a model version
./llm.sh image get <kind> civitai <number>         # fetch that version's file from Civitai
./llm.sh image card <owner/Repo>                   # what the maker wrote about a repository (its page), as text
./llm.sh image card civitai <number>               # the same for a model version on Civitai
```

`image get` fetches one more file for the picture server. `<kind>` says which of ComfyUI's
folders it belongs in:

| Kind | Folder under `~/ComfyUI/models/` | What it is |
|---|---|---|
| `lora` | `loras` | An add-on: a small file that shifts how a model's pictures look. |
| `model` | `diffusion_models` | The picture model of a family that comes in three parts (Qwen-Image, Krea). |
| `checkpoint` | `checkpoints` | A model in one file (Stable Diffusion XL and the models built on it). |
| `encoder` | `text_encoders` | The part that reads the words, for a three-part model. |
| `vae` | `vae` | The part that turns the result into a picture, for a three-part model. |
| `sound` | `audio_encoders` | The part that listens to a sound file, for a video model that moves a mouth to a voice. |

`image card` prints what a file's maker wrote about it: the page ("model card") of a
Hugging Face repository, or the description of a model version on Civitai with the HTML
marks taken out, cut at 20,000 characters. That is where an add-on says which strength,
guidance and steps it wants and which words switch it on. The texting app keeps it with
the file.

Only `.safetensors` files are taken: that format holds numbers and nothing else, where
`.ckpt` and `.pt` can carry a program that runs when the file is opened. The texting app's
Settings screen runs these commands for you.

**Civitai.** A file there is named by its *model version* number: on the model's page pick
a version, and the page's address ends in `modelVersionId=<number>`. `image info` prints what
the site says (name, type, base model, trigger words, file, size); `image get` downloads the
file into `CIVITAI_DIR` (`~/.cache/civitai` unless you set it), checks it against the
SHA-256 fingerprint the site publishes, and links it into the folder as
`civitai--<number>--<file name>`. A file is refused if it is not `.safetensors` or if
Civitai's own scan did not pass it. Most downloads need an account: make an API key on your
Civitai account page and put it in `config.local.sh`, which is never committed:

```bash
CIVITAI_TOKEN="..."
```

Without a key, `image get` stops with exit code 3 and says so. The key is sent to
civitai.com only, never to the storage address the download is redirected to.

- **It is the exception to "one server at a time".** It takes about 18 GB on one card
  (`COMFY_GPU`, the second card by default) while it works, which fits beside a chat model
  that leaves about 20 GB free on each card. A chat model that fills the cards leaves no room.
- **What it costs the chat:** while a picture is being made, the chat model writes at about
  two thirds of its usual speed.
- **Speed measured here** (20 Dec 2026, chat model loaded): 8-11 seconds for a picture from
  words alone, 15-30 seconds with one to three reference pictures.
- **Which files:** the `int8` versions. These cards are from 2018 and have no fast path for the
  usual `bf16` or `fp8` files; `int8` is the kind ComfyUI runs quickly on them.
- **Kept private:** it answers on `127.0.0.1` only, with internet access, cloud nodes and
  third-party add-ons switched off, and its working copies of pictures are held in memory
  (`/dev/shm`) and discarded at each start and stop. The reasons are written in `cmd_image()`.
- **Updating:** change `COMFY_TAG` on purpose and run `image install` again. Between
  releases ComfyUI's building blocks can change, and a program's stored recipes with them.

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
- **mlx-lm** (Apple's tool): `pip install mlx-lm` in a virtual environment, activate it, then
  `./llm.sh serve mlx unsloth/Qwen4-35B-A3B-MLX-4bit` and, in a second window, `./llm.sh chat`.
  Underneath that runs `mlx_lm.server --model ... --host 127.0.0.1 --port 8081`. The port is
  8081 because mlx-lm's default (8080) clashes with llama-server.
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
