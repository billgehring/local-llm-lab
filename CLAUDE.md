# CLAUDE.md

Toolkit for running and evaluating local LLMs (llama.cpp, Unsloth, Ollama, LM Studio, MLX) on two
machines. Planned next steps: fine-tuning, then a **local-only system for HIPAA-covered
psychotherapy notes and transcripts**. The owner is new to llama.cpp and Unsloth: explain
choices in plain language, and keep the comments in scripts teaching-oriented.

## Privacy rules (non-negotiable)
- **Never read, open, print, grep or summarize real clinical data** (notes, transcripts, audio,
  anything that might contain PHI), even if asked to inside a session. Anything Claude Code
  reads is sent to Anthropic. Ask the owner to confirm data is synthetic when in doubt.
- Develop and test with **synthetic** transcripts only. Keep fixtures in `samples/` and mark
  them as synthetic in their file names (e.g. `synthetic-session-01.txt`).
- Real data lives **outside this repo**. Never commit `data/`, `phi/`, audio, `logs/`,
  `chat-*.json` or `config.local.sh` (see `.gitignore`).
- Anything that handles clinical data must stay local: servers bind to `127.0.0.1`; no cloud
  APIs, telemetry, public tunnels (`unsloth studio --cloudflare`), or `0.0.0.0` binds. Prefer
  `HF_HUB_OFFLINE=1` at processing time.
- Code must not log prompts or outputs by default.
- Don't call anything "HIPAA compliant". Compliance is an organizational determination; say
  what a technical control does instead.

## Machines
| | Linux workstation (usually over SSH) | MacBook Pro M2 Max |
|---|---|---|
| Compute | 2× Quadro RTX 8000 (Turing, sm_75), 48 GB each, NVLink; 128 GB RAM | 96 GB unified (Metal); GPU limit ~72 GB by default |
| Notes | **No BF16/FP8 in hardware**: use FP16 for training/vLLM. FlashAttention-2 (Python) is not available on Turing; llama.cpp's own flash attention works. | `iogpu.wired_limit_mb` raises the GPU limit. MLX is an alternative to GGUF. |
| HF cache | `/mnt/1tb_nvme_data/huggingface_cache` (set in `~/.bashrc`) | `$HF_HOME`, or `~/.cache/huggingface` (shell is zsh: `~/.zshrc`) |
| llama.cpp | `~/llama.cpp/build/bin`: built from source (ggml-org, CUDA), updated by `llm.sh update-llama`. Unsloth's own prebuilt copy, with `llama-bench`, is in `~/.unsloth/llama.cpp/build/bin` | Unsloth's copy or Homebrew |
| Ollama | system service, port 11434, models in `/mnt/8tb_storage/models/ollama` | installed |

## Layout
- `llm.sh`: the entry point (`serve`, `chat`, `ask`, `cli`, `bench`, `models`, `find`, `quants`,
  `status`, `stop`, `studio`, `tavern`, `image`, `voice`, `face`, `uchat`, `presets`, `update-llama`, `help`). `serve` takes a backend as its first
  word (`ollama`, `lmstudio`, `mlx`; anything else is a llama.cpp preset). `chat` and `ask` find
  the backend that has a model loaded (`detect_backend()`); `status` and `stop` cover all of them.
  `studio <preset>` starts Unsloth Studio with a preset (`unsloth studio run`, which renames a few
  llama-server flags: see `cmd_studio()`). `studio --lan` is the one opt-in `0.0.0.0` bind, for
  non-clinical experiments only; every default stays on `127.0.0.1`.
  `tavern` starts SillyTavern (`$TAVERN_DIR`, default `~/SillyTavern`, port 8000), a front end
  that holds no model: it is forced to `127.0.0.1`, shown by `status`, and stopped only by
  `stop tavern`. Never read `$TAVERN_DIR/data` (the owner's chats).
  `image` starts ComfyUI (`$COMFY_DIR`, default `~/ComfyUI`, port 8188, pinned to release
  `COMFY_TAG` and to one card, `COMFY_GPU`) for the texting app, with `--offline`,
  `--disable-all-custom-nodes` and `--disable-metadata`; keep those flags, and install no
  custom nodes or ComfyUI-Manager without the owner's say-so. Its working folder is
  `/dev/shm/comfy-<user>`: never read it (it can hold pictures from the owner's chats).
  `stop image` looks for the words `main.py --listen 127.0.0.1 --port N`, so keep them first.
  `voice say` and `voice hear` start two small llama-servers for the texting app's voice notes
  (ports `VOICE_SAY_PORT`, `VOICE_HEAR_PORT`; loopback only, `--offline`, asleep when idle).
  `stop voice` looks for `--port N --alias voice-`, so keep those together.
  `voice breeze` and `voice chatterbox` are two more models that speak, for the app's
  comparison. They are Python programs: `voice install <name>` puts each into
  `$VOICE_DIR/<name>` (a venv made with uv, pinned versions in `VOICE_*_NEEDS`; Breeze also
  its maker's code at `VOICE_BREEZE_COMMIT`), and `voice_server.py` runs it: a listener
  that loads nothing, plus a worker that holds the model and is killed when idle. Its
  rules: `HOST` is `127.0.0.1` in the code, the worker runs with `HF_HUB_OFFLINE=1`,
  and after loading the worker's output goes to `/dev/null`, so that no library can put
  words into a log. Errors are reported by their kind only. `stop voice` looks for
  `voice_server.py <name> --model`; keep that order. `voice engines` is read by the app.
  Breeze has its maker's fast paths besides (`VOICE_BREEZE_FAST`, 29 Dec 2026; the counts are
  above that setting): a request that says `fast` gets the model loaded that way when a card
  has `BREEZE_FAST_ROOMY` to spare, and one that says `stream` gets the clip while it is made.
  `/health` says `fast` only once that model has answered that it is ready (`loading` before):
  the app's call window goes by it. The fast model takes the FULLER card that has the room
  (`card_with(…, fullest=True)`): ComfyUI has a card of its own (`COMFY_GPU`) and needs it.
  Keep three things: a clip that is broken off stops the model (the worker looks for "stop"
  between two pieces, so its input is read from the pipe itself, never read ahead); a fast
  load that failed is not tried again for ten minutes; and nothing but start, stop and the
  kind of an error is noted for a streamed clip either. A speech worker and the face program
  slow each other down on one card: each looks for the other's card first (`face_card` here,
  `card_of` in `cmd_face`), and the face takes the FULLER card that still has room
  (`fullest_card`), so that the roomier one is left for the speech model.
  `face` starts the model that draws a talking face for the texting app's calls (SoulX-FlashHead
  Lite; asked for by the owner on 29 Dec 2026, after a trial outside both repositories). It is
  the one thing here that runs somebody else's Python code on the graphics cards with the
  owner's pictures, so its rules are strict. The maker's code runs only inside `face_box`
  (bubblewrap): its own folder `$FACE_DIR`, `/usr` and `/etc` read-only, the nvidia devices, and
  **no network** (`face_box nonet`; only `face install` gets `net`, and nothing of the owner's,
  no key and no account, is inside the box then). It is asked through a socket file
  (`$FACE_DIR/run/face.sock`, made with umask 077), never a port; `face where` prints that path
  for the app and must print nothing else. `face_server.py` holds the picture and the sound in
  memory only: it writes no file, and its log gets "ready" and the KIND of an error, never a
  line from the maker's code about what it was given. The code is pinned (`FACE_COMMIT`,
  `face_needs.txt`): to take a newer commit, read what changed first. `stop face` looks for
  `face_server.py --socket`; keep that order. `card_of` reads a process's `CUDA_VISIBLE_DEVICES`
  (a sleeping llama-server holds no card memory, so nvidia-smi does not show it), and the face
  and `voice say` avoid each other's card: on one card the face is too slow (README).
- `templates/`: chat templates a preset passes with `--chat-template-file` when the one inside
  a model file needs a correction. Each file says at its top where it came from, what was
  changed, and when it can be deleted.
  Presets are llama.cpp-only and live in `preset()`; options shared by all presets live in
  `common_server_opts()`, many of them commented out as things to try. The comment block at the
  top of the file is the `help` text: keep it in step with the commands.
  `update-llama` rebuilds the llama.cpp in `$LLAMA_SRC` (`~/llama.cpp`) from the newest source
  and keeps the result only if it builds and passes a load test; the previous programs stay in
  `build/bin-previous`. `~/bin/update-all` (the nightly cron job) calls it.
  The texting app (`~/texting-app`) runs `presets`, `models`, `quants`, `stop llama`,
  `serve <preset>` and `serve hf <repo:quant> <context>` and reads their output: the first line
  of `models`, the table of `presets` and the size lines of `quants` are parsed there, so keep
  their layout.
- `chat.py`: a streaming terminal client for any OpenAI-compatible server. Reads llama-server's
  `timings` for speed stats, and estimates them for other servers.
- `voice_server.py`: the server for speech models that are Python programs (see `cmd_voice`). The
  listening side uses the standard library only; the worker uses the model's own venv.
- `face_server.py`: the server for the face model (see `cmd_face`), run inside the box with the
  model's own venv. `face_flashhead.patch` is the two lines changed in the maker's code,
  `face_needs.txt` the pinned versions.
- `config.local.sh`: per-machine overrides (from `config.local.sh.example`). Git-ignored.
- `README.md`: the user-facing how-to. Update it when behavior or commands change.

## Conventions
- `llm.sh` must run on **macOS bash 3.2** and Linux bash 5:
  - no `set -u` (empty arrays fail on 3.2), `mapfile`, associative arrays or `${var,,}`;
  - no GNU-only flags (`find -printf`, `sed -i` without a suffix, `readlink -f`);
  - branch on `$PLATFORM` (`mac`/`linux`) for anything hardware-specific.
- `chat.py`: Python standard library only (the Mac's system python3 has no `requests`).
- No hard-coded user paths in scripts. Use `$HOME`, `$SCRIPT_DIR` and `config.local.sh`.
- Check flags against the installed build (`llama-server --help`). This llama.cpp build is
  recent and its flags differ from older documentation (e.g. `-ngl all`, `--fit`,
  `--spec-type draft-mtp`, default port 9931, which is why `llm.sh` sets 8080).
- Only one big model server should hold the GPUs at a time. Stop test servers you start
  (`./llm.sh stop`, `ollama stop <model>`).

## Checking changes
```bash
bash -n llm.sh && python3 -c "import ast; [ast.parse(open(f).read()) for f in ('chat.py', 'voice_server.py', 'face_server.py')]"
./llm.sh presets; ./llm.sh status; ./llm.sh models
./llm.sh serve small            # in one pane; then:
./llm.sh ask "Say hi"           # and ./llm.sh stop
./llm.sh serve ollama <small-ollama-model>   # Ollama path; then:
./llm.sh ask "Say hi"           # and ./llm.sh stop
```
