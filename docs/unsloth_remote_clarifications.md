
The Studio on exxact is up, listening on port 8888, and reports that its password is already set (the account dates from Dec 10). A browser that reaches it gets a sign-in screen. The change-password screen is what a brand-new Studio shows on its first run.

The likely cause is a Studio running on the Mac itself, also on port 8888. In that case ssh -L 8888:... can't take the port: it prints a "cannot listen to port: 8888" or "Address already in use" line that is easy to miss, then logs you in as normal. I can't see the Mac, so this is an inference.

Check on the Mac

lsof -nP -iTCP:8888 -sTCP:LISTEN
curl -s localhost:8888/api/health

- The first command should show ssh as the owner of the port. If it shows unsloth or python, that is a local Studio.
- In the second, studio_root_id should start with 85fe519e if you are reaching exxact.

Fix

Either stop the Mac's Studio (unsloth studio stop on the Mac), or give the tunnel a different port on the Mac's side:

ssh -L 8889:localhost:8888 wgehring@exxact

and open http://localhost:8889. Then sign in with the password you set on exxact; if you've forgotten it, run unsloth studio reset-password there.

You don't need both --lan and the tunnel

They are alternatives:

- Tunnel only (what I'd use): run ./llm.sh studio qwen4 without --lan. Studio stays on 127.0.0.1 and only the SSH tunnel reaches it.
- --lan only: skip the tunnel and open http://exxact:8888 over Tailscale. That traffic is encrypted by Tailscale, but --lan also opens Studio to every device on the workstation's local network, unencrypted.

c
The Studio on exxact is up, listening on port 8888, and reports that its password is already set (the account dates from Dec 10). A browser that reaches it gets a sign-in screen. The change-password screen is what a brand-new Studio shows on its first run.

The likely cause is a Studio running on the Mac itself, also on port 8888. In that case ssh -L 8888:... can't take the port: it prints a "cannot listen to port: 8888" or "Address already in use" line that is easy to miss, then logs you in as normal. I can't see the Mac, so this is an inference.

Check on the Mac

lsof -nP -iTCP:8888 -sTCP:LISTEN
curl -s localhost:8888/api/health

- The first command should show ssh as the owner of the port. If it shows unsloth or python, that is a local Studio.
- In the second, studio_root_id should start with 85fe519e if you are reaching exxact.

Fix

Either stop the Mac's Studio (unsloth studio stop on the Mac), or give the tunnel a different port on the Mac's side:

ssh -L 8889:localhost:8888 wgehring@exxact

and open http://localhost:8889. Then sign in with the password you set on exxact; if you've forgotten it, run unsloth studio reset-password there.

You don't need both --lan and the tunnel

They are alternatives:

- Tunnel only (what I'd use): run ./llm.sh studio qwen4 without --lan. Studio stays on 127.0.0.1 and only the SSH tunnel reaches it.
- --lan only: skip the tunnel and open http://exxact:8888 over Tailscale. That traffic is encrypted by Tailscale, but --lan also opens Studio to every device on the workstation's local network, unencrypted.

Baked for 1m 13s · done 8:37 PM

recap: You're trying to open Unsloth Studio on exxact from your Mac, but the Mac's browser seems to be reaching a different Studio. Next, run `lsof -nP -iTCP:8888 -sTCP:LISTEN` on the Mac to see what owns port 8888. (turn off recaps in /config)

❯ when you refer to the "ssh tunnel" that is still happening over tailscale, right?

  Ran 1 shell command

Yes. Your SSH logins on exxact right now all come from 100.107.240.105, which is the MacBook's Tailscale address, and arrive at 100.108.3.55, which is exxact's. So the name exxact resolves to the Tailscale address on your Mac, and the tunnel travels inside Tailscale.

That makes two layers:

- Tailscale is the network path between the two machines, and it encrypts everything on it.
- The SSH tunnel rides on that path and carries one port (8888) from the Mac to exxact's 127.0.0.1.

The tunnel still earns its place even though Tailscale already encrypts: it lets Studio stay bound to 127.0.0.1, so nothing else on the workstation's local network or your tailnet can reach it.

Tailscale currently shows the connection as relayed through its Los Angeles server rather than direct between the machines. It works and stays encrypted end to end, but it is slower than a direct link, which you may notice as lag in the Studio page.
