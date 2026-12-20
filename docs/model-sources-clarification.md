
❯ do unsloth and ollama have access to the same downloaded models?

Ran 1 shell command

No. On this machine they keep two separate stores, and neither looks in the other's.

┌──────────┬───────────────────────────────────────────────────────────────────┬────────────────────────────────────────────────────────────────┐
│          │             Unsloth Studio, llama-server -hf, Python              │                             Ollama                             │
├──────────┼───────────────────────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────┤
│ Location │ /mnt/1tb_nvme_data/huggingface_cache/hub ($HF_HOME)               │ /mnt/8tb_storage/models/ollama                                 │
├──────────┼───────────────────────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────┤
│ Size now │ 95 GB                                                             │ 534 GB                                                         │
├──────────┼───────────────────────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────┤
│ Layout   │ one models--org--repo folder per Hugging Face repo, with real     │ blobs/sha256-… files plus manifests that map a name like       │
│          │ .gguf file names                                                  │ qwen4:latest to them                                           │
└──────────┴───────────────────────────────────────────────────────────────────┴────────────────────────────────────────────────────────────────┘

Everything that uses the Hugging Face cache shares one copy: Unsloth Studio, the llama.cpp presets in llm.sh, and Python. Ollama is the odd one out, and ollama pull hf.co/... downloads a fresh copy into its own store even if the same file is already in the Hugging Face cache.

You probably have one duplicate already: qwen4:latest in Ollama (36 GB) and unsloth/Qwen4-35B-A3B-GGUF in the Hugging Face cache look like the same model, though I didn't check whether they are the same quant.

You can cross over by hand in either direction:

- Ollama model in llama.cpp: Ollama's big blob is usually a plain GGUF file. ollama show <model> --modelfile prints its path on the FROM line, and you can pass that to llama-server -m. This doesn't work for every model, since some newer ones are packaged in a way only Ollama's own engine reads.
- Hugging Face GGUF in Ollama: write a Modelfile with FROM /path/to/file.gguf and run ollama create <name> -f Modelfile. Ollama copies the file into its store, so this costs the disk space again.

./llm.sh models lists what is in the Hugging Face cache, and ollama list shows Ollama's side.

Crunched for 15s · done 8:15 PM

❯ so the most flexible way to start with a new model would be to use unsloth to pull it, and that would be available to other backends that can use the huggingface cache?

Yes, with one correction to the picture: what makes a download shareable is the Hugging Face cache and the file format, not which tool pulled it. Unsloth Studio, ./llm.sh serve <preset> (which runs llama-server -hf), and hf download all land in the same $HF_HOME/hub folder, so any of them is an equally good way to fetch.

What a GGUF repo in that cache gets you:

- llama.cpp and Unsloth Studio: both use it directly, one copy.
- Ollama: no; it needs its own copy (ollama create from the file, or ollama pull).
- LM Studio: no; it keeps its own models folder. It can be pointed at an existing GGUF by importing or symlinking, but it won't find the cache by itself.
- MLX (Mac): it uses the Hugging Face cache, but needs an MLX-format repo, not a GGUF, so that is a separate download.
- Fine-tuning with Unsloth/Python: it also uses the cache, but needs the original safetensors repo (for example unsloth/Qwen4-35B-A3B rather than …-GGUF), again a separate download.

So for trying a new model, pulling the GGUF into the Hugging Face cache is the most flexible start: it covers llama.cpp and Unsloth Studio, and it gives you a plain file with a readable name that you can hand to Ollama or LM Studio later if you want. Starting in Ollama is the least flexible, since its blobs are hash-named and not always loadable elsewhere.

Cooked for 11s · done 8:16 PM

❯ is there an advantage to either way of doing things?  should I focus my efforts on unsloth?  which would mesh best with later use of sillyTavern?

Searched for 1 pattern

Yes, I'd put your effort into the llama.cpp/Unsloth side and keep Ollama as the convenience tool. It is also the better fit for SillyTavern.

One clarification first: "Unsloth" for running models is llama.cpp underneath. Unsloth Studio and your llm.sh presets both start llama-server, so anything you learn about one applies to the other, and the real choice is llama.cpp versus Ollama.

What each is good at

┌────────────────┬────────────────────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┐
│                │                    llama.cpp / Unsloth                     │                             Ollama                              │
├────────────────┼────────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────┤
│ Control        │ You set context size, the split across the two GPUs, quant │ It decides most of this; the default context is often far       │
│                │  and sampling yourself                                     │ smaller than the model supports                                 │
├────────────────┼────────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────┤
│ New models     │ Usually runnable first, in any quant on Hugging Face       │ Waits for its library, or pulls a second copy from Hugging Face │
├────────────────┼────────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────┤
│ Switching      │ Stop one server, start another                             │ Just name another model; it loads and unloads by itself         │
│ models         │                                                            │                                                                 │
├────────────────┼────────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────┤
│ Fine-tuning    │ Unsloth exports a GGUF that llama-server runs directly     │ Needs an extra import step                                      │
├────────────────┼────────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────┤
│ Effort         │ More flags to learn                                        │ Almost none                                                     │
└────────────────┴────────────────────────────────────────────────────────────┴─────────────────────────────────────────────────────────────────┘

Why llama.cpp for you

- Fine-tuning is your next step. Unsloth is the training tool, and its output drops straight into the same cache and server you would already be using.
- The clinical system needs known settings. With a preset you can see exactly what context, binding and logging are in effect. Ollama hides more of that.
- Your dual-GPU machine benefits from manual control. The presets let you decide how a model is spread over the two cards.

SillyTavern

SillyTavern works with both, but llama.cpp meshes better:

- Context size is the main reason. SillyTavern decides how much chat history to send based on a number you give it. With a preset that number is the preset's CTX; with Ollama a mismatch means early history or the character card is silently cut off.
- It is already wired up. ./llm.sh serve <preset> plus ./llm.sh tavern prints the connection settings for you.
- Ollama's one advantage is model switching. You can pick a different Ollama model from a dropdown inside SillyTavern without restarting anything.

Use plain serve <preset> behind SillyTavern rather than Unsloth Studio, since Studio is itself a chat front end; I haven't checked whether Studio exposes an address SillyTavern could connect to.

Crunched for 25s · done 8:18 PM

❯ if I specify a huggingface model that is not yet stored locally, does this script download it?

Ran 1 shell command

Yes. Any time llm.sh is given a Hugging Face model that isn't in the cache, llama-server downloads it first and then loads it.

- Any GGUF repo: ./llm.sh serve hf user/Repo-GGUF:QUANT fetches that quant into $HF_HOME (/mnt/1tb_nvme_data/huggingface_cache here), with no preset needed.
- Presets: a preset whose model line is -hf repo:QUANT does the same on first use, so ./llm.sh serve ornith-122b would start with a download of about 79 GB.
- Progress: llama-server prints none itself, so the script reports the download every 10 seconds and then prints READY once the model is loaded.
- Later runs: a quant already in the cache is not downloaded again. A different quant of the same repo is a new download.
- No quant named: llama.cpp takes Q4_K_M if the repo has one, otherwise the first file. ./llm.sh quants <repo> lists the choices and their sizes before you commit to one.
- Gated models: public models need no account, but gated ones need HF_TOKEN set.

The other commands that take a Hugging Face name (studio <preset>, cli, uchat, serve mlx) also download on first use, though I only read the serve path closely.

The download happens without a confirmation prompt, so check the size with quants first: the cache drive already holds 95 GB.