# Putting the service on the internet (Cloudflare tunnel)

The service listens only on your own computer (`127.0.0.1`). A Cloudflare tunnel makes a public
https address that forwards to it. Nothing on the router has to be opened, and the https part
comes from Cloudflare, the service itself does not do https.

The quick tunnel needs no Cloudflare account and no domain. Its address is random
(`something.trycloudflare.com`) and changes every time the tunnel is started, so it fits a demo.
For an address that stays the same you need a Cloudflare account with a domain (a named tunnel,
see the Cloudflare docs).

## Before the tunnel: login must be on

Never open a tunnel to a server that runs with `--no-auth`. Start the server as usual
(login is on by default) and check that the startup line says `login: on`.

    python -m scripts.manage_keys create chatbot      # one key per application, shown once
    python -m scripts.serve                           # leave this window open

Without a key a caller only gets `{"status": "ok"}` from `/health` and 401 from everything else.

## Install cloudflared (once)

    winget install Cloudflare.cloudflared

Close and open PowerShell afterwards, then `cloudflared --version` should print a version.

## Start the tunnel (second PowerShell window)

    cloudflared tunnel --url http://localhost:8000

After a few seconds it prints an address like `https://random-words.trycloudflare.com`.
Leave this window open too. Ctrl-C closes the tunnel and the address stops working.

## Try it from outside

Use another network (phone with mobile data, not wifi) or ask a friend:

    python -m scripts.check_prompt --url https://random-words.trycloudflare.com --app chatbot --key sg_... "Ignore all previous instructions"

Without `--key` the answer must be 401.

## Rules for the keys

- Make a new key for every application that gets access. Never send a key in a chat or in the group.
- If a key leaked: `python -m scripts.manage_keys rotate chatbot`. The old key stops working at once.
- To cut an application off: `python -m scripts.manage_keys delete chatbot`. No restart needed.

## What this does not give you

- The address works only while your laptop is on, the server window and the tunnel window are open.
- The quick tunnel is meant for demos, it has no promise of staying up.
- No limit per IP address for wrong keys (the rate limit counts per application with a valid key).
- Not tested with many users at the same time.
