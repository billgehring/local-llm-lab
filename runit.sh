#!/usr/bin/env bash
# in one window:
./llm.sh serve creative

# other window:
./llm.sh chat --system-file ~/rp.txt --hide-think

# Names can be either default or your own:

# - Your own: ./llm.sh chat --resume janey continues chat-janey.json, or starts it the first time.
# - Default: ./llm.sh chat --resume with no name continues whichever chat you used last. /save with no name uses chat-<date>-<time>.json.
# - Inside the chat: /save NAME, /load NAME and /chats (list them). /reset starts a new unsaved conversation and leaves the file alone.
# - Editing the persona: add --system-file janey.txt to a resume to keep the history but swap the system prompt.

# Files go in the folder you run the command from, are readable only by you, and are git-ignored. On return it prints the last exchange so you can see where you were. A resumed chat must still fit in the model's context (32,768 tokens on the model you have loaded); nothing trims or summarizes it yet. The README has a new section on all this.

# Getting going with SillyTavern

# These steps are from memory, so check them against docs.sillytavern.app:

# 1. Install Node.js (current LTS) and git on the workstation.
# 2. Run git clone https://github.com/SillyTavern/SillyTavern -b release, then cd SillyTavern && ./start.sh.
# 3. It serves on http://127.0.0.1:8000, localhost only by default. From the Mac, tunnel with ssh -L 8000:localhost:8000 <workstation>.
# 4. In API Connections, choose Chat Completion, then Custom (OpenAI-compatible), with URL http://127.0.0.1:8080/v1. This lets llama-server apply the model's own chat template.
# 5. Create a character and paste your persona text into its description.
# 6. In Extensions, turn on Summarize and Vector Storage.