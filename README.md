# GPU panel

One card (or several), a set of things that want it, one owner at a time. This
is the web panel that arbitrates between them: it watches what the card is
really doing — the vendor's own tool over SSH, not a flag of its own — and moves
the other consumers out of the way when llama.cpp needs the VRAM back. NVIDIA,
AMD and Intel cards are read, and a card that disappears from the machine is an
event with a timestamp and the kernel lines that explain it.

```
browser ──► reverse proxy ──► https://gpu.<domain> ──► <host>:8099
                                                          │
                                    SSH ──────────────────┼──► GPU host    sysfs + nvidia-smi/amd-smi
                                                          ├──► AI host     llama.cpp logs, ComfyUI
                                                          ├──► Immich host ML container, redis, psql
                                                          └──► Jellyfin    encoding.xml
                                    HTTP ─────────────────┼──► llama.cpp   /v1/models, /models/unload
                                                          └──► ComfyUI     /system_stats, /queue
```

The panel talks to the router by address, because inside its own container
`127.0.0.1` is itself, and drives everything else over SSH — which is why the
key is the mount that matters. Nothing in the list is mandatory except the card
host and the router: see [Adapting it to your setup](#adapting-it-to-your-setup).

## Requirements

| What | Why |
| --- | --- |
| Docker with Compose v2 | the only runtime dependency; nothing is installed on the hosts |
| SSH with a key to `GPU_HOST` | the cards: `/sys/class/drm` (any vendor) plus `nvidia-smi` for NVIDIA ones. `amd-smi` but no ROCm is needed to *read* an AMD card |
| A llama.cpp router (`/v1/models`, `/models/unload`) | llama.cpp in router mode or llama-swap; `LLAMA_API_KEY` if it wants a key |
| SSH to the consumers' hosts | `docker` there for Immich, a file rewrite for Jellyfin, `pct exec` only with `AI_CTID` |
| journald on `AI_HOST` | only for the log tail endpoint |

No Python, no agent and no client library goes on the hosts: every consumer is
either an HTTP call or a command over SSH.

## The consumers

| Consumer | Reached by | Occupies | What the panel does to it |
| --- | --- | --- | --- |
| llama.cpp | `LLAMA_URL` (HTTP) | a large model takes the whole card | unloads every resident model over the router API |
| Immich ML | `IMMICH_HOST` (SSH) | CUDA: it cannot share the card | `docker stop` / `start` on `IMMICH_ML_CONTAINER` |
| Jellyfin | `JELLYFIN_HOST` (SSH) | a hardware transcode session, small | rewrites `<HardwareAccelerationType>` to the fallback device, or back to `JELLYFIN_ACCEL_GPU` |
| ComfyUI | `AI_HOST` + `AI_CTID` | enough to matter, and it grows | `docker start` / `stop` on `COMFY_CONTAINER` |

The panel reads every card the host reports and attributes the processes by
UUID, so a second one is not mistaken for an idle first one. The power controls
still read GPU 0, which is the card the limit is set on.

Two rules decide everything:

1. **llama.cpp comes first.** While a model is `loading` or `loaded`, the other
   CUDA consumers step aside — Immich ML is stopped and Jellyfin drops to the
   integrated GPU, which keeps hardware transcoding for free. A model in
   `loading` already counts: the router asks for the VRAM before the status reads
   `loaded`, and a big model does not fit next to ComfyUI.
2. **Nothing stays on the card idle.** Each consumer has a release timer, so an
   abandoned ComfyUI or a forgotten LLM hands the card back on its own.

## Card inventory

A card that does not initialise is silent everywhere else: no driver error
reaches the panel, `nvidia-smi` just answers with one card fewer, and everything
still works on the ones that are there. This is how the second P100 of the
reference deployment fails after a kernel update, so the panel keeps the set of
cards it has seen and compares it with every observation (the 20-second tick,
plus each dashboard load).

The probe reads **two views of the same machine**, in one SSH session:

| View | Where it comes from | What it proves |
| --- | --- | --- |
| the bus | `/sys/class/drm/card*/device` | the card is in the machine |
| the driver | `nvidia-smi`, `amdgpu`/`i915` sysfs | the card is usable |

When they disagree the panel can tell three cases apart, which is the whole
point of asking twice:

| Situation | What it means |
| --- | --- |
| in both | a healthy card |
| only on the bus | the driver lost it — `Xid 79`, a crashed module: the card is there and `nvidia-smi` does not list it |
| in neither | it fell off the bus: power, riser, or the slot |

| Situation | What the dashboard shows |
| --- | --- |
| `count == GPU_EXPECTED` | a quiet `2 of 2` pill |
| a card missing | `1 of 2 · 1 card missing`, then its name, address and how long it has been gone |
| every card gone | `no card answers` — the host replies and the driver lists nothing |
| a card appears | `new card`, with its name, address and when it came up |
| it comes and goes | `a card keeps going and coming back`, with how many times in the hour |
| a card only the bus has | `driver does not see it` on that card |
| `GPU_EXPECTED=0` | only changes are reported; nothing is called missing |

Every change is an event: a timestamp, the card, and **the kernel lines from the
ten minutes around it** (`NVRM`, `Xid`, `AER`, `pcieport`, `amdgpu` resets). That
is the difference between "a card is gone" and "the card fell off the bus at
03:12". `GPU_EVIDENCE=0` turns the extra SSH off; the last 50 events stay in the
state file, so a card that vanished overnight has a record in the morning.

Cards are keyed by UUID when the vendor gives one, and by **PCI address**
otherwise — the UUID comes from the driver and goes with it, so the same card
would read as a removal plus an arrival. `GPU_EXPECTED_IDS` names the exact set
a machine should have, for when a count is not enough.

`/sys/class/drm` is also how the other vendors are read, so this is not an
NVIDIA-only panel: an AMD card comes from `amdgpu` sysfs (VRAM, use, clocks,
temperature, power, PCIe link, `unique_id`, AER counters) and an Intel iGPU is
reported with its driver, which is the device Jellyfin's VAAPI fallback depends
on. `amd-smi` — or the older `rocm-smi` — is needed to *set* a limit, not to read
one: without either, the card is shown and the slider is not offered.

## Modes

The four buttons are fixed sequences, not settings: each one leaves the card in
a consistent state and records the action in the state file.

| Mode | llama.cpp | Immich ML | Jellyfin | ComfyUI |
| --- | --- | --- | --- | --- |
| `llm` | untouched | stopped | the fallback device | stopped |
| `media` | unloaded | started | the card's encoder | stopped |
| `balanced` | untouched | started | the card's encoder | stopped |
| `image` | unloaded | stopped | the fallback device | started |

`media` and `image` unload llama.cpp first, and only then start a consumer: a
model that is `loading` or one the router refuses to unload still holds the
VRAM, so the mode answers with that instead of starting ComfyUI on top of it. A
router that does not answer at all is checked against the cards: if a
`llama-server` process is still holding memory, the mode refuses too.

`balanced` is the only one that deliberately leaves the card oversubscribed: it
is for a small LLM next to Immich's face detection, and it is the one that can
fail with a `cudaMalloc` if a large model is asked for later.

## Auto-switch

A thread re-reads `nvidia-smi` every 20 seconds and keeps the highest utilisation
of all cards as the idle clock. Timers, in minutes, all `0 = off`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `llama_idle_min` | 60 | unload the resident models and give the card back |
| `ml_idle_min` | 0 | stop Immich ML, but only with an empty ML queue |
| `comfy_idle_min` | 10 | stop ComfyUI, but only with an empty prompt queue |

Each consumer's clock starts when the consumer does, not when the card was last
busy: a ComfyUI started on a card that had been idle for an hour is not stopped
on the next tick for being idle.

The queue checks are the point: a release never kills work in flight. The last
automatic action and the reason are shown on the dashboard and kept in the state
file, so a card that changed owner overnight can be explained afterwards.

## Layout

| Path | What it is |
| --- | --- |
| `app.py` | The whole service: config from the environment, auth, the GPU probes, the four modes and the auto-switch tick. |
| `static/index.html` | The dashboard. Polls `/api/status`; never renders a model the router — or the models folder — was not allowed to name (`LLAMA_PUBLIC_MODELS` filters both). |
| `static/howto.html` | The guide served at `/howto`, same auth. |
| `static/login.html` | The only page without a session, with its CSS inline so it loads unauthenticated. |
| `static/panel.css` | Shared by the dashboard and the guide. |
| `docker-compose.yml` | The stack: build, published address and port, SSH key, the `./state` bind mount, log rotation, health check. |
| `.env.template` | Every variable the Compose file reads. Never a real secret. |
| `LICENSE` | MIT: use it, fork it, keep the notice. |
| `tests/` | `pytest` suite: the panel's promises, with the probes replaced by stubs. |
| `pyproject.toml` | Ruff and pytest configuration (`requirements-dev.txt` for the tools). |
| `.github/workflows/ci.yml` | Lint, tests on 3.10 and 3.12, and a boot of the built image. |

## Run it

```sh
cp .env.template .env      # fill in the credentials and the hosts
docker compose up -d --build
docker compose logs -f gpu-panel
```

`docker ps` shows the container `unhealthy` while `GPU_HOST` does not answer:
the healthcheck is `/api/health`, which reports whether the panel can still read
the cards. A machine that is off, rebooting or unreachable over SSH turns the
container unhealthy with the panel itself running fine.

The SSH key under `/root/.ssh` must reach every host you configured
non-interactively (`BatchMode=yes` is used throughout): `nvidia-smi` on
`GPU_HOST`, `docker` where the containers are, `pct exec` only if you set
`AI_CTID`.

In the lab, Ansible (`homelab_WIP`, `roles/stacks`) checks this repository out
at `/opt/docker/gpu-panel` on the `main` branch and renders `.env` from the
encrypted vault with mode `0600`. The checkout is the deployed copy, so local
edits there are discarded on the next run — the panel is never edited on the
host.

```sh
# from the homelab repository's ansible/ directory
ansible-playbook playbooks/stacks.yml --limit ai -e '{"stacks_only":["gpu-panel"]}'
```

## How the code is laid out

`app.py` is one module on purpose: the panel is a single process that reads four
things and moves them, and splitting it would put the probes and the switch
logic in different namespaces for no gain. It is written in the order a request
travels, and the section headers are the map:

| Section | What lives there |
| --- | --- |
| Configuration | `required` / `optional` / `number`, every setting, and the `configured` flags |
| State | `load_state` / `save_state` (atomic), `track_gpus`, `inventory_view`, `record_action` |
| Auth | the signed cookie, the bearer token, the same-origin check for writes |
| Probes | `run` / `ssh` / `ai_cmd` / `llama_request`, `gpu_status`, one function per consumer |
| Auto-switch | `auto_tick` (the 20 s loop) and `comfy_release` |
| Routes | the three pages, then `/api/*` |

What is *not* here: a plugin interface for consumers, a database, a task queue or
a template engine. The dashboard is three static pages that talk to `/api/status`
and nothing else, which is why it can be published as-is.

## Development

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
ruff check .          # lint
pytest                # tests
```

The tests never touch a GPU, a host or an SSH key: `tests/conftest.py` imports
`app` with a fake environment and each test replaces the probe it cares about, so
"a card that answers `N/A`", "a deployment with no Immich" or "an unreachable
host" are three ordinary cases. `tests/test_ui.py` checks the other half — that
every element the dashboard looks up exists in the markup, and that the inline
JavaScript parses.

CI runs the same two commands on Python 3.10 and 3.12, and then builds the image
and boots it with no card to prove that it answers `/api/session` and fails
cleanly (`502`) everywhere else.

## API

Browsers get a signed cookie (HMAC-SHA256, 7 days, revocable) from `/api/login`.
Automation sends the token instead:

```sh
curl -H "Authorization: Bearer $PANEL_TOKEN" http://<ai-host>:8099/api/status
```

Cookie-authenticated writes must come from the panel's own origin; a cross-origin
`POST` is refused with `403`. The token bypasses that check, which is what makes
it usable from scripts.

| Endpoint | Method | What it does |
| --- | --- | --- |
| `/api/health` | GET | `ok`, `probe_ok`, `reason`, `cards`, `expected` and `router_ok`, answered from the last card probe and with no SSH of its own. **No auth**, because the container's own healthcheck is the caller: it says whether the panel can still see the card host. `router_ok` is the last `/v1/models` read: a router that is down makes every reading stale, but it is not the card host being gone, so it does not change the status code. |
| `/api/session` | GET | Who the caller is. The only probe that never leaves the container. |
| `/api/status` | GET | Every card the host reports, the processes on them attributed by UUID, `inventory` (cards vs expected), `configured` (which consumers exist here), `auto` (including the tick's heartbeat and last error), `state_writable`, `busy` (the consumer transition holding the lock), Immich, Jellyfin, the router's models, the folder's models and ComfyUI's stats. |
| `/metrics` | GET | Prometheus text exposition built from the last `/api/status`: card utilization/VRAM/temperature/power, consumer state, probe and tick counters, and `state_writable`. Bearer token only, no browser session, and it never probes the host: a scrape costs no SSH. |
| `/api/mode/{llm,media,balanced,image}` | POST | The table above. |
| `/api/auto` | POST | `enabled` and the three idle timers, `0…1440` minutes. |
| `/api/power` | POST | The vendor's own command per card (`nvidia-smi -i <index> -pl`, `amd-smi set --power-cap`), bounded by what the cards report. `{"watts": 175}` is the single slider; `{"cards": [{"index": 0, "watts": 150}]}` changes one card at a time, each checked against its own range. The answer says which ones refused and which ones a vendor exposes no limit for. |
| `/api/power/factory` | POST | Every settable card back to its own `power.default_limit` (the manufacturer's value, not the cap a host boots with), and the saved limits are forgotten. |
| `/api/reset` | POST | The panel's own defaults back: timers, auto-switch, and no saved power limits. The cards are left where they are. |
| `/api/llama/unload` | POST | Unload every resident model. `409` when one is still `loading`: the router will not unload it and the card is not free yet. |
| `/api/llama/load` | POST | Load a model with one token: the first served one, or the one in the body (`{"model": "..."}`). Blocks until the router answers; a model already loading or loaded is a no-op. |
| `/api/llama/logs?lines=200` | GET | `journalctl` of the unit on `AI_HOST` (through `pct exec` when `AI_CTID` is set), capped at 2000 lines. Cached for 3 s and single-flight (Follow polling costs one SSH per window), model files the display filter hides are redacted, and a cookie request from another origin is refused. |
| `/api/comfy/{start,stop,restart}` | POST | The ComfyUI container on `AI_HOST`; skipped when `COMFY_CONTAINER` is empty. |
| `/api/immich/ml/{start,stop,restart}` | POST | `IMMICH_ML_CONTAINER` on `IMMICH_HOST`; skipped when it is not configured. |
| `/api/jellyfin/accel/{value}` | POST | Rewrite the config and restart `JELLYFIN_CONTAINER`; skipped when not configured. The value is one of Jellyfin's own: `none`, `amf`, `qsv`, `nvenc`, `v4l2m2m`, `vaapi`, `videotoolbox`, `rkmpp`. |

Every `502` carries one short sentence, never the failing command's own stderr:
the far side's answer has the key path, the host name and the card's address in
it, and the browser is not where those belong. The reason goes to `docker logs`
at `warning`; the page gets the sentence. A timeout is still a `502`, never a
traceback.

The power control has two shapes for the same endpoint. The slider applies one
value to every settable card; **Advanced** opens one control per card, with that
card's own range, which is what a machine with two different cards needs.

The limits are kept in the panel's state and re-applied when it starts, waiting
for a driver that is not up yet, so a reboot settles on the panel's values and
not on the boot configuration's. A card that is gone, or that no longer accepts
the saved value, is logged and skipped. Each limit is filed under the card's
uuid, not its index, so pulling a card or reloading the driver does not hand the
value to a different one.

It adapts to what the vendor actually exposes: `nvidia-smi -i` and `amd-smi -g`
take one card, `rocm-smi --setpoweroverdrive` takes one value for the whole
machine (and is refused per card rather than silently moving every card), and a
vendor with no cap (Intel, vGPU) has no control at all.

Two ways back. **Factory (250 W)** is the manufacturer's limit reported by the
card itself: the number is on the button because it is not the lower cap a host
boots with, and pressing it also forgets the saved values. **Reset settings to
defaults** puts the timers and the auto-switch back and drops the saved limits
without touching the cards.

`/api/status` is the document a widget or a script parses, so here it is,
abridged and with the numbers shortened:

```json
{
  "gpu": {
    "index": "0", "uuid": "GPU-00000000-…", "name": "Tesla P100-PCIE-16GB",
    "driver": "580.159.04", "vendor": "nvidia", "pci": "0000:01:00.0",
    "mem_used": "14478", "mem_total": "16384",
    "util": "0", "util_max": 0, "temp": "39",
    "power_draw": "36.71", "power_limit": "200.00",
    "power_min": "125.00", "power_max": "250.00", "power_limits": ["200.00"],
    "power_settable": true, "setter": "nvidia-smi",
    "bus_visible": true, "driver_visible": true,
    "clk_sm": "1328", "clk_mem": "715", "pcie_gen": "3", "pcie_width": "16",
    "processes": [{"pid": "3331196", "name": "…/llama-server", "mem_mib": 14478, "gpu": "0"}]
  },
  "gpus": [ "…one entry per card, the shape of `gpu` above…" ],
  "auto": {
    "enabled": true, "llama_idle_min": 60, "ml_idle_min": 0, "comfy_idle_min": 10,
    "idle_seconds": 42, "llm_blocked": true,
    "last_action": "LLM in use: Immich ML stopped (card free for llama.cpp)",
    "last_action_at": "2026-11-05 08:25:32"
  },
  "inventory": {
    "count": 2, "expected": 2, "missing": 0, "state": "ok", "expected_ids": [],
    "present": [{
      "key": "GPU-00000000-…", "uuid": "GPU-00000000-…", "index": "0",
      "name": "Tesla P100-PCIE-16GB", "pci": "0000:01:00.0", "vendor": "nvidia",
      "driver": "580.159.04", "bus_visible": true, "driver_visible": true,
      "power_settable": true, "aer": {"fatal": "0", "nonfatal": "0", "correctable": "0"}
    }],
    "absent": [], "flapping": [], "events": [], "last_change": null,
    "probe": {"host_ok": true, "tools": {"nvidia-smi": true}, "errors": [], "nvidia_smi": "0"}
  },
  "configured": {"immich": true, "jellyfin": true, "comfyui": true, "comfyui_api": true, "llama_logs": true,
                 "llama_models_dir": true},
  "immich_ml": "running",
  "immich_ffmpeg": {"accel": "nvenc", "preferredHwDevice": ""},
  "jellyfin_accel": "vaapi",
  "llama": [{"id": "some-model", "status": "loaded"}],
  "llama_counts": {"total": 7, "loaded": 1, "loading": 0},
  "disk_models": [{"id": "some-model", "size": 22749880640, "mtime": 1793230206, "served": true, "loaded": true}],
  "comfyui": {"state": "created"}
}
```

The readings are strings exactly as `nvidia-smi` prints them, `N/A` included; the
two computed fields are `util_max` (an int) for the idle clock and `power_limits`
(one per card) for the dashboard. `llama_counts.loading` counts the models the
router is still loading: they already hold the VRAM, so the dashboard treats
them as in use. A consumer that is not configured answers
`"unconfigured"` instead of an object, so a client can tell it apart from a
consumer that is down. `disk_models` is `[]` until `LLAMA_MODELS_DIR` is set,
and `{"error": …}` when the folder cannot be read. `disk_counts` carries
`total`, `hidden`, `served` and `partial`: a model the display filter
(`LLAMA_PUBLIC_MODELS`) hides is still detected and counted, and `partial`
means `find` printed rows and then failed (a permission or a timeout), so the
list is what it could read. `models_dir` repeats the configured roots. The folder and ComfyUI's
state are read by the background tick, not by the request: a poll never pays
their second of `pct exec`, and a failure is remembered for 30 s. `served`
and `loaded` are `false` for every row while the router does not answer.

`LLAMA_MODELS_DIR` may name more than one folder (comma-separated): they are
scanned by one `find -L`, two levels deep, so a model installed in its own tree
is still found. The same file reached through two roots is listed once, by
`dev:ino`, and the entry whose name carries the shard wins: a top-level
convenience symlink does not cost the row its `parts`.

Each `disk_models` row is a model, not a file: a quant folder's
`...-00001-of-00002.gguf` names it, a later shard (or an `engram-*.gguf`) is
the n-gram table llama.cpp takes with `--ple` and is reported as
`engram_size`, and an `mmproj-*` is the vision projector (`vision`,
`mmproj_size`; with more than one projector in the folder only `vision`). `parts` says which shards are present and whether the quant is
complete; the Unsloth Qwen4 quants are complete with shard 1 plus the engram.
`size` is the weights only. `size` is the size of the file the name points at,
not of the link (`find -L`), so a model that is a symlink into the pool
reports the pool's size. `mmproj-*` never gets a row of its own, because the
router does not publish one. The dashboard marks a row `●` loaded (which
includes `loading`), `○` served but not loaded, and `·` on disk and not
served; a row the router serves from outside the scanned folders says so
instead of disappearing.

## Configuration

| Variable | Default | Notes |
| --- | --- | --- |
| `GPU_HOST` | — | **Required.** `user@host` where `nvidia-smi` answers. Proxmox not needed. |
| `LLAMA_URL` | — | **Required.** Base URL of the router. |
| `PANEL_PASSWORD` | — | **Required.** Rotating it logs every browser out. |
| `PANEL_TOKEN` | — | **Required.** Rotating it does the same. |
| `PANEL_USER` | `admin` | |
| `SESSION_TTL` | `604800` | Seconds. |
| `LOGIN_DELAY` | `0.4` | Seconds burned on a bad password. |
| `LOGIN_MAX_FAILURES` | `5` | Failed logins from one address before the answer is `429`. `0` disables it. |
| `TRUSTED_PROXIES` | empty | Comma-separated addresses or CIDR blocks of the reverse proxy in front. Only then are `X-Forwarded-For` and `X-Forwarded-Proto` believed. Behind Docker the peer is the bridge gateway, not the proxy: include the bridge network (e.g. `172.16.0.0/12`) or use `PROXY_SECRET`. Empty means the headers are ignored. |
| `PROXY_SECRET` | empty | A value the proxy sets as `X-Panel-Proxy-Token`; a request carrying it is trusted for forwarded headers even when the peer address is the Docker bridge. Keep the panel LAN-only: anything that can reach the port directly could spoof the header. |
| `LOGIN_WINDOW` | `300` | Seconds the failures are counted over. |
| `STATE_PATH` | `/state/auto.json` | Inside the container; the Compose file bind-mounts `./state` there. |
| `AI_HOST` | `GPU_HOST` | Where llama.cpp and ComfyUI run. |
| `AI_CTID` | empty | Proxmox VM/CT id: commands run through `pct exec` there. Empty = on the host itself. |
| `LLAMA_LOG_UNIT` | `llama-server` | The systemd unit whose journal is shown. |
| `LLAMA_PUBLIC_MODELS` | empty | Comma-separated substrings of the model ids the dashboard may name; it is a display filter. Empty names every model. What it hides is still detected and counted in `disk_counts.hidden` / `llama_counts.hidden`. |
| `LLAMA_MODELS_DIR` | empty | One or more models folders (comma-separated) as llama.cpp sees them (inside `AI_CTID` when there is one), scanned over SSH two levels deep. Empty = the disk is never read. |
| `GPU_EXPECTED` | `0` | Cards the host should have. `0` reports what the probe answers without calling anything missing. |
| `GPU_EXPECTED_IDS` | empty | The exact set: comma-separated PCI addresses (`0000:02:00.0`) or UUIDs. Names the missing card when a count cannot. |
| `GPU_EVIDENCE` | `1` | Collect the kernel lines (`NVRM`, `Xid`, `AER`) around a change. `0` disables the extra SSH. |
| `IMMICH_HOST` | empty | Empty = no Immich. |
| `IMMICH_ML_CONTAINER` | `immich_machine_learning` | |
| `IMMICH_PG_CONTAINER` | `immich_postgres` | Read for Immich's own ffmpeg settings. |
| `IMMICH_REDIS_CONTAINER` | `immich_redis` | |
| `IMMICH_QUEUE_PREFIX` | `immich_bull` | Queue prefix, without the `:` or the queue name. |
| `IMMICH_ML_QUEUES` | `faceDetection,smartSearch,ocr` | Queues that mean the ML container has work. |
| `JELLYFIN_HOST` | empty | Empty = no Jellyfin. Needs `JELLYFIN_XML` too. |
| `JELLYFIN_XML` | empty | Absolute path of `encoding.xml` on that host. |
| `JELLYFIN_CONTAINER` | `jellyfin` | Restarted around the rewrite. |
| `JELLYFIN_FALLBACK` | `vaapi` | Where Jellyfin goes while llama.cpp owns the card; one of Jellyfin's own values, `none` restores CPU. |
| `JELLYFIN_ACCEL_GPU` | `nvenc` | Where Jellyfin goes back to when the card is free: the card's own encoder. |
| `COMFY_CONTAINER` | empty | Empty = no start/stop control. |
| `COMFY_URL` | empty | Its API, for the queue depth and the VRAM it sees. |
| `COMFY_UI_URL` | empty | Link out to its web UI. |

The Compose file itself reads four variables that `app.py` never sees:

| Variable | Default | Notes |
| --- | --- | --- |
| `PUBLISH_ADDR` | `0.0.0.0` | Address the port is published on. `127.0.0.1` keeps the panel off the LAN, which is what you want behind a proxy on the same host; a proxy on another host needs that host's address **and** a firewall rule. |
| `PUBLISH_PORT` | — | **Required.** Host port mapped to the container's 8099. |
| `SSH_PATH` | `/root/.ssh` | Directory mounted read-only as the container's `/root/.ssh`. The container runs as root for this mount alone. |
| `TZ` | `Etc/UTC` | |


`LLAMA_PUBLIC_MODELS` is the only display filter: unlisted models still load and
unload through the panel, they are just never printed — a count stands in for
them. That keeps a model the lab does not advertise out of a screenshot. It
hides files in `LLAMA_MODELS_DIR` the same way.

The router and the folder answer different questions: the router says what it
**serves**, the folder says what is **there**. With `LLAMA_MODELS_DIR` set,
`/api/status` reports both crossed, so a model that is on disk but in no preset
is visible instead of missing.

## Adapting it to your setup

The panel is opinionated about *which* consumers exist — llama.cpp, Immich ML,
Jellyfin and ComfyUI — and not at all about the machines they live on:

| You have | Set |
| --- | --- |
| A card + the router | `GPU_HOST`, `LLAMA_URL`. Nothing else. |
| llama.cpp on another host | `AI_HOST` |
| …inside a Proxmox container | `AI_HOST` (the node) + `AI_CTID` |
| The folder the models sit in | `LLAMA_MODELS_DIR`, as llama.cpp sees it |
| Immich | `IMMICH_HOST` |
| Jellyfin | `JELLYFIN_HOST` + `JELLYFIN_XML` |
| ComfyUI in Docker | `COMFY_CONTAINER` (and `COMFY_URL` for its stats) |

Anything left empty is reported as `not configured` in `/api/status`
(`configured`), the dashboard disables that consumer's buttons, and the switch
logic never claims an action it did not take — the last-action line lists only
what actually moved. `/api/mode/...` still works with a subset: `mode llm` on a
deployment with no Immich simply frees the card for llama.cpp.

Names that changed when the panel became generic keep working as aliases:
`PVE_HOST` for `GPU_HOST`, `FRONTEND_HOST` for `JELLYFIN_HOST`.

What is *not* generic, by design: the four consumers above. Each one is a small
block of code that knows how to stop it, start it or read its state, and there is
no plugin interface — a fifth consumer is a patch to `app.py`, not a config
file. The alternative (a generic "run this command" consumer) would have to
guess whether a process is busy before killing it, which is the one thing these
four probes do properly.

## State

`/state/auto.json` — `./state` on the host, bind-mounted so it is visible and
backupable — holds what has to survive a
recreate: the auto-switch settings, the power limit of each card (re-applied on
start), the last action and when it happened, the
revoked session nonces (sessions are stateless, so a logout has to remember one),
the Jellyfin device to restore and the card inventory (`gpus_known`, the names of
cards that have since disappeared, and the last change). Losing it costs a re-login and the timers
going back to their defaults; the card is where the truth is.

A state file that cannot be written is a startup failure, not a warning: the
panel raises `RuntimeError` and exits instead of serving without persisting,
because the revoked nonces are the part that has to survive a restart. With
`restart: unless-stopped` that is a container that restarts in a loop and never
answers; `docker compose logs gpu-panel` names the file and the errno. The check
covers both halves of a save — creating and renaming a probe file in the
directory, and opening the state file itself for writing when it already exists
— so a file bind-mounted `:ro` fails at startup instead of losing the nonces on
the first save. A single failed save later on is logged and retried by the next
one.

What the check cannot see is a mount that is not there at all: Docker creates
the directory in the container's own layer, every probe passes, and the state
dies with the container.

## Licence

MIT — see [`LICENSE`](LICENSE). A hosted derivative that must stay open is the
one thing this licence does not require; AGPL-3.0 would, and it is a single file
to replace.

## Troubleshooting

| Symptom | What it means |
| --- | --- |
| `502 could not read the cards on the GPU host` | the key in `/root/.ssh` does not reach `GPU_HOST`, or the host is unreachable; nothing else will work either. `docker logs` has the far side's answer |
| `502` after about thirty seconds, on a host that used to answer | the SSH call gave up: the machine is off, hung or off the network. The panel answers `502` with one sentence, never a `500` |
| everything reads `not configured` | those variables are empty on purpose; see [Adapting it to your setup](#adapting-it-to-your-setup) |
| `1 of 2 · 1 card missing` | `GPU_EXPECTED` is above what the probe answers: the card is not initialising |
| `no card answers` | the host replies and the driver lists no card: `nvidia-smi` fails, the module is unloaded, or every card is off the bus |
| `driver does not see it` | the card is on the bus and `nvidia-smi` does not list it (`Xid 79`); the kernel lines under the alert say which |
| `a card keeps going and coming back` | three or more drops in the hour: a link, a riser or a power problem, not a card that is simply absent |
| `429 too many failed logins` | `LOGIN_MAX_FAILURES` failures within `LOGIN_WINDOW`; wait the window out |
| `Power limit: not reported by the card` | the card exposes no settable range (typical on vGPU); the slider is disabled |
| `N card(s) refused … W` | the limit was set on the cards that accept it; the others refused it, and `docker logs` has each driver's own answer |
| `Power limit: not settable` | no card on this host reports a range: an Intel iGPU, a vGPU, or an AMD card without `amd-smi`/`rocm-smi` |
| signed out after changing a password or the token | the session key is derived from both, so rotating either revokes every cookie |
| the browser keeps asking to log in behind a proxy | the cookie is `Secure` only when the request says HTTPS; forward `X-Forwarded-Proto` |
| `403 cross-origin request rejected` | a write came from another origin with a session cookie; use the bearer token for scripts |

## Secrets

Three, and none of them is in this repository: the panel's password, its token
(`openssl rand -hex 32` each) and the SSH key that reaches the three hosts. In
the lab the first two live in the Ansible vault and reach the container through
the rendered `.env`; the key is `/root/.ssh` on the AI host, mounted read-only.

## Fonts

The dashboard bundles the variable Latin subsets of **Space Grotesk** and
**Inter** in `static/fonts/` under the SIL Open Font License 1.1 (the two
`OFL-*.txt` files next to them). They are served from the panel itself: no font
CDN, no request leaves the LAN. The body falls back to the system UI font if a
browser refuses the `woff2`.
