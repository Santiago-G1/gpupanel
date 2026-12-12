"""GPU control panel: one card, several consumers, one owner at a time.

The cards are read and driven over SSH (nvidia-smi, the power limit), and every
consumer is a setting: llama.cpp over its HTTP router, Immich and Jellyfin and
ComfyUI through the host that runs them. Nothing here is tied to a particular
machine — only GPU_HOST and LLAMA_URL are required.

Auth is a signed session cookie plus a bearer token for automation.
"""

import asyncio
import base64
import contextlib
import copy
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import mimetypes
import os
import posixpath
import re
import secrets
import shlex
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import httpx
from fastapi import Body, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = os.path.dirname(os.path.abspath(__file__))


def required(*names):
    """The first of these variables that is set, or a message naming them all.

    Compose only reports that the container exited, so the traceback has to say
    which variable was empty. More than one name covers a variable that was
    renamed here: the old spelling keeps working.
    """
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    raise RuntimeError(f"{' or '.join(names)} is required and must not be empty")


def optional(*names):
    """The first of these variables that is set, or "" when none of them is.

    An empty consumer is not an error: the panel reports it as not configured
    and leaves that part of the card alone.
    """
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def number(name, default, cast=int):
    raw = optional(name)
    if not raw:
        return cast(default)
    try:
        return cast(raw)
    except ValueError:
        raise RuntimeError(f"{name} must be a number, not {raw!r}") from None


def _finite_number(value):
    """A finite float, or None. `nan`/`inf` are readings no card actually gave."""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def as_number(value, default=0.0):
    """A reading from nvidia-smi, or a default.

    Every field the tool queries can answer `N/A`: a card that does not report a
    power limit, a `utilization.gpu` with no driver support, a virtualised GPU.
    Those are not zero and must not become a traceback either.
    """
    number = _finite_number(value)
    return default if number is None else number


# --- the cards, and the model server on them ---
# Any SSH target where nvidia-smi answers: no Proxmox, no specific distro. The
# old name of this variable still works.
GPU_HOST = required("GPU_HOST", "PVE_HOST")
# The llama.cpp router. The panel only speaks HTTP to it, so it can be anywhere
# it can reach. A router started with `--api-key` (or behind a proxy that wants
# one) needs `LLAMA_API_KEY`; nothing is sent when it is empty.
# `.rstrip("/")`: a URL pasted from a browser ends with one, and `//v1/models` is
# not what every router expects.
LLAMA_URL = required("LLAMA_URL").rstrip("/")
LLAMA_API_KEY = optional("LLAMA_API_KEY")
LLAMA_HEADERS = {"Authorization": f"Bearer {LLAMA_API_KEY}"} if LLAMA_API_KEY else {}

# llama.cpp and ComfyUI: the machine they run on, and optionally the Proxmox CT
# to enter there with `pct exec`. No CT id means they run on that host itself.
AI_HOST = optional("AI_HOST") or GPU_HOST
AI_CTID = optional("AI_CTID")
LLAMA_LOG_UNIT = optional("LLAMA_LOG_UNIT") or "llama-server"
LLAMA_LOG_MAX = 2000
# The folder the models live in, as llama.cpp sees it: inside the CT when there
# is an AI_CTID, on AI_HOST otherwise. Empty means the panel never reads a disk.
LLAMA_MODELS_DIR = optional("LLAMA_MODELS_DIR")

# The panel's own credentials. Both are required: an empty password would leave
# the panel unloggable, and an empty token would sign every session with a key
# derived from it.
PANEL_USER = optional("PANEL_USER") or "admin"
PANEL_PASSWORD = required("PANEL_PASSWORD")
PANEL_TOKEN = required("PANEL_TOKEN")
SESSION_COOKIE = optional("SESSION_COOKIE") or "panel_session"
SESSION_TTL = number("SESSION_TTL", 7 * 24 * 3600)
LOGIN_DELAY = number("LOGIN_DELAY", 0.4, float)
# Addresses whose `X-Forwarded-For` is believed. Empty means none: a client that
# reaches the panel directly writes that header itself.
TRUSTED_PROXIES = [p.strip() for p in (optional("TRUSTED_PROXIES") or "").split(",") if p.strip()]
# A shared header the reverse proxy adds: the only way to prove a request came
# through it when Docker rewrites the peer address (the container sees the
# bridge gateway, not the proxy).
PROXY_SECRET = optional("PROXY_SECRET")
STATE_PATH = optional("STATE_PATH") or "/state/auto.json"

# --- the consumers, each one optional ---
# Immich. Its container names come from Immich itself and they have changed
# between releases, so they are settings rather than constants.
IMMICH_HOST = optional("IMMICH_HOST")
IMMICH_ML_CONTAINER = optional("IMMICH_ML_CONTAINER") or "immich_machine_learning"
IMMICH_PG_CONTAINER = optional("IMMICH_PG_CONTAINER") or "immich_postgres"
IMMICH_REDIS_CONTAINER = optional("IMMICH_REDIS_CONTAINER") or "immich_redis"
IMMICH_QUEUE_PREFIX = optional("IMMICH_QUEUE_PREFIX") or "immich_bull"
# Queues that mean somebody is waiting for the ML container.
IMMICH_ML_QUEUES = [q.strip() for q in (optional("IMMICH_ML_QUEUES") or "faceDetection,smartSearch,ocr").split(",") if q.strip()]

# Jellyfin needs the host and the file it rewrites, or it is not there.
JELLYFIN_HOST = optional("JELLYFIN_HOST", "FRONTEND_HOST")
JELLYFIN_XML = optional("JELLYFIN_XML")
JELLYFIN_CONTAINER = optional("JELLYFIN_CONTAINER") or "jellyfin"

# ComfyUI: a container to start and stop, its API for the queue depth, or both.
COMFY_CONTAINER = optional("COMFY_CONTAINER")
COMFY_URL = optional("COMFY_URL")
COMFY_UI_URL = optional("COMFY_UI_URL")

# What this deployment actually has. The dashboard hides what is missing and the
# switch logic never claims an action it did not take.
IMMICH = bool(IMMICH_HOST)
JELLYFIN = bool(JELLYFIN_HOST and JELLYFIN_XML)
COMFY = bool(COMFY_CONTAINER)
COMFY_API = bool(COMFY_URL)

# Jellyfin's own acceleration enum, as the build itself accepts it. The panel
# does not guess better than the build it talks to: any host (AMD, Intel, ARM,
# macOS) uses its own value, and the two names below are plain configuration.
JELLYFIN_ACCEL_TYPES = ("none", "amf", "qsv", "nvenc", "v4l2m2m", "vaapi", "videotoolbox", "rkmpp")
JELLYFIN_ACCEL_LABELS = {
    "none": "CPU (no acceleration)",
    "amf": "AMD AMF",
    "qsv": "Intel QuickSync (QSV)",
    "nvenc": "NVIDIA NVENC",
    "v4l2m2m": "V4L2 M2M",
    "vaapi": "VAAPI",
    "videotoolbox": "VideoToolbox",
    "rkmpp": "Rockchip MPP",
}


def accel_or_fail(value, name, default):
    """A configured accelerator, or a loud stop: a typo must not fall back."""
    chosen = (value or default).strip().lower()
    if chosen not in JELLYFIN_ACCEL_TYPES:
        raise RuntimeError(f"{name}={chosen!r} is not one of {', '.join(JELLYFIN_ACCEL_TYPES)}")
    return chosen


# Where Jellyfin goes while llama.cpp owns the card.
JELLYFIN_FALLBACK = accel_or_fail(optional("JELLYFIN_FALLBACK"), "JELLYFIN_FALLBACK", "vaapi")
# The card's own accelerator, for the modes that hand the card back to it.
JELLYFIN_ACCEL_GPU = accel_or_fail(optional("JELLYFIN_ACCEL_GPU"), "JELLYFIN_ACCEL_GPU", "nvenc")


def accel_label(value):
    return JELLYFIN_ACCEL_LABELS.get(value, value)

# Models the dashboard may name (case-insensitive substrings). Anything else the
# router serves still loads and unloads, but is never printed. Empty lists all.
LLAMA_PUBLIC_MODELS = [m.strip().lower() for m in optional("LLAMA_PUBLIC_MODELS").split(",") if m.strip()]

# Cards the node is supposed to have. A card that does not initialise is not an
# error anywhere else: nvidia-smi simply lists one card less. 0 = the panel
# reports what it sees and calls nothing missing.
GPU_EXPECTED = number("GPU_EXPECTED", 0)
# The exact set, when a count is not enough: a PCI address (0000:02:00.0) or a
# UUID per card. Empty falls back to the count above.
GPU_EXPECTED_IDS = [x.strip() for x in optional("GPU_EXPECTED_IDS").split(",") if x.strip()]
# Kernel evidence (NVRM, Xid, AER, amdgpu resets) is collected when the card set
# changes. It is the difference between "a card is gone" and "the card fell off
# the bus at 03:12", and it costs one SSH only when something happened.
GPU_EVIDENCE = optional("GPU_EVIDENCE").strip().lower() not in ("0", "false", "no", "off")
# How many card events the state file keeps. The newest is the one the
# dashboard shows; the rest is what makes a flapping card visible.
GPU_EVENTS_MAX = 50
# How many automatic actions are kept on disk. One `last_action` answered
# "what is it doing"; the ring answers "what did it do at 03:12".
ACTION_HISTORY = 50

# Delivered base64: the psql quoting does not survive nested shells.
IMMICH_CFG_SCRIPT = r"""docker exec %s sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "select value from system_metadata where key = '"'"'system-config'"'"';"'"""

GPU_FIELDS = (
    "index,uuid,name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,"
    "power.draw,power.limit,power.default_limit,power.min_limit,power.max_limit,"
    "clocks.current.sm,clocks.current.memory,pcie.link.gen.current,pcie.link.width.current"
)
GPU_KEYS = [
    "index", "uuid", "name", "driver", "mem_used", "mem_total", "util", "temp",
    "power_draw", "power_limit", "power_default", "power_min", "power_max",
    "clk_sm", "clk_mem", "pcie_gen", "pcie_width",
]

# PCI vendor ids, which is the only thing every vendor agrees on. The cards are
# read through the driver that owns them: nvidia-smi for NVIDIA, sysfs for AMD
# and Intel. Nothing here requires a card to be an NVIDIA one.
VENDORS = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}
VENDOR_LABEL = {"nvidia": "NVIDIA", "amd": "AMD", "intel": "Intel"}

# One SSH, one report. The sysfs half is vendor-neutral (a card that is not on
# the bus is not in /sys/class/drm either) and nvidia-smi is what says whether
# the *driver* sees the cards it can see. When those two disagree the panel can
# finally tell a dead card from a crashed driver.
PROBE_SCRIPT = r"""
# One line, always: a multi-line value would break the record it lives in.
p() { head -1 "$1" 2>/dev/null || true; }
# The AER counters are a table; only the total is a reading.
aer() { awk -v key="$2" '$1 == key { print $2; exit }' "$1" 2>/dev/null; }
have() { command -v "$1" >/dev/null 2>&1 && echo 1 || echo 0; }
kv() { printf '\t%s=%s' "$1" "$2"; }

echo "@@tools"
echo "tool$(kv nvidia-smi "$(have nvidia-smi)")$(kv amd-smi "$(have amd-smi)")$(kv rocm-smi "$(have rocm-smi)")$(kv lspci "$(have lspci)")"

echo "@@sysfs"
for dev in /sys/class/drm/card[0-9]*/device; do
  [ -e "$dev/vendor" ] || continue
  bdf=$(basename "$(readlink -f "$dev" 2>/dev/null)" 2>/dev/null)
  drm=$(basename "$(dirname "$dev")")
  drv=$(basename "$(readlink -f "$dev/driver" 2>/dev/null)" 2>/dev/null)
  nm=$(p "$dev/product_name")
  if [ -z "$nm" ] && command -v lspci >/dev/null 2>&1; then
    nm=$(lspci -s "$bdf" 2>/dev/null | head -1 | sed -e 's/^[^ ]* //' -e 's/^[^:]*: //')
  fi
  hw=$(ls -d "$dev"/hwmon/hwmon* 2>/dev/null | head -1)
  echo "card$(kv bdf "$bdf")$(kv drm "$drm")$(kv vendor "$(p "$dev/vendor")")$(kv driver "$drv")$(kv name "$nm")$(kv vram_used "$(p "$dev/mem_info_vram_used")")$(kv vram_total "$(p "$dev/mem_info_vram_total")")$(kv busy "$(p "$dev/gpu_busy_percent")")$(kv temp "$(p "$hw/temp1_input")")$(kv power "$(p "$hw/power1_average")")$(kv cap "$(p "$hw/power1_cap")")$(kv cap_default "$(p "$hw/power1_cap_default")")$(kv cap_min "$(p "$hw/power1_cap_min")")$(kv cap_max "$(p "$hw/power1_cap_max")")$(kv clk "$(p "$hw/freq1_input")")$(kv clk_mem "$(p "$hw/freq2_input")")$(kv link_speed "$(p "$dev/current_link_speed")")$(kv link_width "$(p "$dev/current_link_width")")$(kv unique_id "$(p "$dev/unique_id")")$(kv aer_fatal "$(aer "$dev/aer_dev_fatal" TOTAL_ERR_FATAL)")$(kv aer_nonfatal "$(aer "$dev/aer_dev_nonfatal" TOTAL_ERR_NONFATAL)")$(kv aer_correctable "$(aer "$dev/aer_dev_correctable" TOTAL_ERR_COR)")"
done

echo "@@nvinfo"
for f in /proc/driver/nvidia/gpus/*/information; do
  [ -e "$f" ] || continue
  echo "nv$(kv uuid "$(sed -n 's/^GPU UUID:[[:space:]]*//p' "$f" | head -1)")$(kv bdf "$(sed -n 's/^Bus Location:[[:space:]]*//p' "$f" | head -1)")"
done

# A wedged card can make nvidia-smi hang; the sysfs half has already been
# printed by then, and the timeout keeps this probe from hanging with it.
NV=""
command -v timeout >/dev/null 2>&1 && NV="timeout 10"

echo "@@gpu"
if command -v nvidia-smi >/dev/null 2>&1; then
  out=$($NV nvidia-smi --query-gpu=@FIELDS@ --format=csv,noheader,nounits 2>&1); rc=$?
  printf '%s\n' "$out"
else
  rc=127
fi
echo "@@gpu_rc"
printf '%s\n' "$rc"

echo "@@procs"
if command -v nvidia-smi >/dev/null 2>&1; then
  out=$($NV nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>&1); rc=$?
  printf '%s\n' "$out"
else
  rc=127
fi
echo "@@procs_rc"
printf '%s\n' "$rc"

echo "@@end"
"""

# comfy_idle_min: with an empty queue and an idle card, the GPU goes back to
# llama.cpp by itself. 0 disables the timer.
#
# gpus_known is the baseline the inventory is compared against, gpus_names keeps
# what is known about every card ever seen (name, PCI address, UUID) including
# the ones that have since disappeared, gpus_events is a short history and
# gpus_down is the cards that are missing right now with the moment they went.
# gpus_seq counts the writes to gpus_known, so a caller that took its snapshot
# before a slow SSH can tell whether the view it is about to write is stale.
# last_busy is persisted so a container restart does not reset the idle timer.
DEFAULTS = {
    "enabled": True,
    "llama_idle_min": 60,
    "ml_idle_min": 0,
    "comfy_idle_min": 10,
    "last_action": None,
    "last_action_at": None,
    "actions": [],
    "revoked": {},
    "jellyfin_before_llm": None,
    "gpus_known": None,
    "gpus_names": {},
    "gpus_last_change": None,
    "gpus_events": [],
    "gpus_down": {},
    "gpus_blind": [],
    "gpus_seq": 0,
    # Per card: the limit the panel last set, so a restart does not lose it.
    "power_limits": {},
    # Limits the boot-time restore could not apply (a card still initialising):
    # kept so a later tick retries instead of saying "350 W" while the card
    # runs 250 W.
    "power_limits_unapplied": {},
    "gpus_aer": {},
    "last_busy": None,
}


# Uvicorn configures its own loggers and nothing configures this one, so
# `log.info` would go nowhere: the boot-time limit restore has to be readable in
# `docker logs` or nobody can tell it happened.
logging.basicConfig(level=logging.INFO, datefmt="%Y-%m-%dT%H:%M:%S%z",
                    format="%(asctime)s %(levelname)s %(name)s[%(threadName)s]: %(message)s")
log = logging.getLogger("gpu-panel")
# TRUSTED_PROXIES accepts single addresses and CIDR blocks (the Docker bridge
# is 172.x when the panel is published through it).
TRUSTED_NETWORKS = []
for _entry in TRUSTED_PROXIES:
    try:
        TRUSTED_NETWORKS.append(ipaddress.ip_network(_entry, strict=False))
    except ValueError:
        log.warning("TRUSTED_PROXIES: %r is not an address or a network; ignored", _entry)

# Derived from the credentials: rotating either one logs every browser out.
SESSION_KEY = hashlib.sha256(f"session|{PANEL_PASSWORD}|{PANEL_TOKEN}".encode()).digest()

# deepcopy, not dict(): DEFAULTS holds dicts and lists, and a shallow copy
# would let set_power() poison the defaults the reset button restores.
state = copy.deepcopy(DEFAULTS)
# Reentrant: record_action() takes it and then saves, which takes it again.
STATE_LOCK = threading.RLock()
# Whether the last write of the state file worked, and how many have failed.
# A disk-full or read-only volume used to be one warning in the log while the
# panel kept answering as if revocations and power limits were being saved.
STATE_WRITABLE = True
STATE_SAVE_FAILURES = 0
# One writer at a time around read-the-card, apply, remember: two of these
# racing leave the saved value decided by whichever command finished last, not
# by the one the operator asked for.
POWER_LOCK = threading.Lock()
# One consumer transition at a time: `/api/mode` and the auto tick both move
# the same containers, and the tick skips its actions while a mode change runs.
MODE_LOCK = threading.Lock()
# A transition can run for minutes; a second click used to wait forever and
# then execute after the browser had given up. The gate answers 503 instead.
MODE_LOCK_TIMEOUT = 20.0
MODE_STATE = {"busy": False, "since": 0.0}
# One restore (or retry) at a time: the boot thread and a later tick must not
# both drive the same card, and the flag is what stops a retry per tick.
POWER_RESTORE = {"running": False, "cards": None}
# One owner for the restore thread, and a retry schedule that backs off instead
# of spawning a fresh attempt on every tick.
RESTORE_LOCK = threading.Lock()
POWER_BACKOFF = (60, 120, 300, 900, 1800)
POWER_GIVE_UP = 8
POWER_RETRY = {"next": 0.0, "tries": 0, "keys": frozenset(), "seq": None, "last": 0.0}
# A limit whose card never comes back is logged once, not once per attempt.
POWER_NOTE = {"at": 0.0, "text": None}
# One kernel-evidence SSH at a time. The dashboard polls every 5 s, and every
# caller that sees a change before one of them has recorded it would otherwise
# run its own `journalctl` of up to 20 s on a host whose card is falling off
# the bus. The lines are best effort: the event is recorded with or without them.
EVIDENCE_GATE = threading.Lock()
# The consumer probes are independent SSH/HTTP round trips; run them at once.
PROBE_POOL = ThreadPoolExecutor(max_workers=6, thread_name_prefix="probe")
last_busy = time.time()
llm_blocked = False
# Whether the last read of `/v1/models` worked: what `/api/health` publishes.
router_ok = True
# A consumer that would not move is retried, not latched: one failed `docker
# stop` used to mean hours of Immich ML on the same card as llama.cpp. The
# retry is spaced so a consumer host that is down is not SSH'd every tick.
LLM_RETRY_SECONDS = 60
last_llm_try = 0.0
# Two consecutive idle readings before an unload, and a fresh one right before
# it: a request that arrived while the tick was reading is not an idle card.
idle_hits = 0
# When each consumer was first seen up. Its idle timer counts from the card
# going quiet *or* the consumer appearing, whichever is later: a ComfyUI started
# on a card that had been idle for an hour is not idle the moment it starts.
CONSUMERS = {"comfyui": {"up": False, "since": 0.0}, "immich_ml": {"up": False, "since": 0.0}}


def note_consumer(track, up, now=None):
    """Record whether a consumer is up, and answer the quiet seconds that count."""
    now = time.time() if now is None else now
    if up and not track["up"]:
        track["since"] = now
    elif not up:
        track["since"] = 0.0
    track["up"] = up
    return max(last_busy, track["since"])
# Whether the last card probe failed, so an unreachable host costs one log line
# instead of one per poll while the dashboard is open.
probe_failing = False
# The auto tick's heartbeat and per-consumer probe counters. `/api/status` only
# says "Auto: on" from the saved flag, so a dead tick used to look like a quiet
# one; and a failing consumer probe logged once per 5 s poll, which rotates the
# 30 MB container log away in days and takes the action history with it.
AUTO_TICK = {"at": 0.0, "error": None, "failures": 0}
PROBE_FAILING = {}
PROBE_FAILURES = {}
# The last /api/status answer, for /metrics: a scrape never touches SSH.
LAST_STATUS = {}
# What the tick itself last read. /metrics must not be blind until someone
# opens the dashboard: this is updated by the tick, from the cards it already
# probed, with no extra SSH.
LAST_CARDS = {"at": 0.0, "gpus": [], "auto": {}}

@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the saved settings and start the auto-switch tick."""
    load_state()
    check_state_writable()
    if COMFY and not COMFY_API:
        log.info("ComfyUI: COMFY_URL is not set, so the idle release cannot see its queue")
    _start_restore(attempts=20, delay=30)
    task = asyncio.create_task(auto_loop())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


# No /docs, /redoc, /openapi.json: the schema names every endpoint and every
# field, and it was served to anyone who asked for it.
app = FastAPI(title="GPU control panel", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)
# Shared by the dashboard and the guide.
# Fonts are served by this process, and the security headers include
# `X-Content-Type-Options: nosniff`: a woff2 answered as text/plain is a font
# the browser refuses to decode. Register the types before the mount, which
# caches its guesses per extension on the first request.
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("font/woff", ".woff")
app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")

# The page is a single document with its script inline, so the policy cannot
# forbid inline script; what it does forbid is being framed (a click on "set
# 350 W" inside someone else's page) and loading anything from elsewhere.
# A panel request is a few hundred bytes of JSON; anything bigger is not a
# dashboard write, and reading it into memory is the only cost an unauthenticated
# caller can impose on the container.
MAX_API_BODY = 64 * 1024

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; base-uri 'none'; object-src 'none'; "
        "frame-ancestors 'none'; form-action 'self'; img-src 'self' data:; "
        # The login page carries its display font inline (it is served with no
        # session and may not load /static): a data: font is still a font.
        "font-src 'self' data:; "
        "connect-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'"
    ),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


@app.middleware("http")
async def security_headers(request: Request, call_next):
    path = request.url.path
    response = None
    if path.startswith("/api/"):
        length = request.headers.get("content-length")
        if request.headers.get("transfer-encoding"):
            response = JSONResponse({"detail": "chunked requests are not accepted"}, status_code=411)
        elif length and length.isdigit() and int(length) > MAX_API_BODY:
            response = JSONResponse({"detail": "request body too large"}, status_code=413)
    elif path.startswith("/static/") and posixpath.normpath(path).lower().endswith((".html", ".htm")):
        # The pages have their own routes, behind the login check: the static
        # mount is for CSS and the rest, and used to hand out the dashboard
        # markup to anyone who asked for its path. Normalize first: Starlette
        # resolves `index.html/` back to the file, which bypassed the suffix
        # check.
        response = JSONResponse({"detail": "Not Found"}, status_code=404)
    if response is None:
        response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        # setdefault: the pages bring their own Cache-Control and must keep it.
        response.headers.setdefault(name, value)
    if path.startswith("/api/") or path == "/metrics":
        response.headers.setdefault("Cache-Control", "no-store")
    # Only over TLS: a browser ignores HSTS on a plain-HTTP answer, and the
    # header is what pins the proxy's certificate for a year.
    if is_https(request):
        response.headers.setdefault("Strict-Transport-Security",
                                    "max-age=31536000; includeSubDomains")
    return response


# --- state ---
# What each saved value has to be. The state file is documented as visible and
# editable, so a hand edit that breaks a type is dropped with a warning instead
# of ending the start or failing every tick.
WHOLE_STATE = ("llama_idle_min", "ml_idle_min", "comfy_idle_min", "gpus_seq")
REAL_STATE = ("last_busy",)
MAP_STATE = ("revoked", "power_limits", "power_limits_unapplied", "gpus_names", "gpus_down", "gpus_aer")
LIST_STATE = ("gpus_events", "gpus_blind", "actions")


def _usable_event(event):
    """An event the dashboard can actually read.

    The state file is documented as visible and hand-editable. One event
    without a `key`, or with `ts` as a word, used to raise inside
    `inventory_view` and make every `/api/status` a 500.
    """
    if not isinstance(event, dict) or not isinstance(event.get("key"), str):
        return False
    return _finite_number(event.get("ts")) is not None


def clean_state(stored):
    """The saved settings that still make sense, key by key."""
    clean = {k: v for k, v in stored.items() if k in DEFAULTS}
    for key in WHOLE_STATE + REAL_STATE:
        if key not in clean:
            continue
        try:
            if isinstance(clean[key], bool):
                raise ValueError(clean[key])
            number = _finite_number(clean[key])
            if number is None:
                raise ValueError(clean[key])
            clean[key] = int(number) if key in WHOLE_STATE else number
        except (TypeError, ValueError):
            log.warning("state: dropping %s=%r", key, clean.pop(key))
    for key in MAP_STATE + LIST_STATE:
        want = dict if key in MAP_STATE else list
        if key in clean and not isinstance(clean[key], want):
            log.warning("state: dropping %s=%r", key, clean.pop(key))
    if "enabled" in clean and not isinstance(clean["enabled"], bool):
        log.warning("state: dropping enabled=%r", clean.pop("enabled"))
    revoked = {}
    now = time.time()
    for nonce, exp in (clean.get("revoked") or {}).items():
        number = _finite_number(exp)
        if number is None:
            log.warning("state: dropping revoked nonce %r", nonce)
            continue
        if number > now:
            revoked[str(nonce)] = int(number)
    clean["revoked"] = revoked
    # Same for the elements: `gpus_known` is compared with `in`, the events are
    # read with `.get`, and a string or an int there breaks the dashboard.
    known = clean.get("gpus_known")
    if isinstance(known, dict):
        clean["gpus_known"] = [str(key) for key in known]
    elif isinstance(known, list | tuple):
        clean["gpus_known"] = [str(key) for key in known if isinstance(key, str | int)]
    elif "gpus_known" in clean:
        log.warning("state: dropping gpus_known=%r", clean.pop("gpus_known"))
    if isinstance(clean.get("gpus_events"), list):
        clean["gpus_events"] = [event for event in clean["gpus_events"] if _usable_event(event)]
    if isinstance(clean.get("gpus_blind"), list):
        clean["gpus_blind"] = [key for key in clean["gpus_blind"] if isinstance(key, str)]
    if isinstance(clean.get("actions"), list):
        clean["actions"] = [entry for entry in clean["actions"]
                            if isinstance(entry, dict) and isinstance(entry.get("text"), str)
                            and as_number(entry.get("ts"), None) is not None][-ACTION_HISTORY:]
    for key, want in (("gpus_down", dict), ("gpus_aer", dict), ("gpus_names", (dict, str))):
        if isinstance(clean.get(key), dict):
            clean[key] = {str(k): v for k, v in clean[key].items() if isinstance(v, want)}
    if isinstance(clean.get("gpus_down"), dict):
        for info in clean["gpus_down"].values():
            # `since_ts` is subtracted from `now`; a hand-edited word there is
            # an unreadable absence, so it is dropped and `since` (the text)
            # remains what the dashboard prints.
            since = as_number(info.get("since_ts"), None)
            if since is None:
                info.pop("since_ts", None)
            else:
                info["since_ts"] = since
            if "lost" in info:
                lost = as_number(info["lost"], None)
                if lost is None or lost < 0:
                    info.pop("lost", None)
                else:
                    info["lost"] = int(lost)
    if isinstance(clean.get("power_limits"), dict):
        limits = {}
        for key, value in clean["power_limits"].items():
            number = _finite_number(value)
            if number is None:
                log.warning("state: dropping power limit %r=%r", key, value)
                continue
            limits[str(key)] = int(number)
        clean["power_limits"] = limits
    clean.setdefault("power_limits", {})
    return clean


def load_state():
    """Settings from the volume. A missing file is normal; a broken one is not."""
    stored = None
    source = STATE_PATH
    try:
        with open(STATE_PATH) as fh:
            stored = json.load(fh)
    except FileNotFoundError:
        return
    except Exception as exc:  # noqa: BLE001 - a bad file must not stop the panel
        # A truncated write or a hand edit that broke the JSON should not reset
        # every setting: the previous save is one copy back.
        backup = f"{STATE_PATH}.bak"
        try:
            with open(backup) as fh:
                stored = json.load(fh)
            source = backup
        except Exception:  # noqa: BLE001 - the backup is best effort
            log.warning("ignoring %s: %s", STATE_PATH, exc)
            return
        log.warning("%s is unreadable (%s); recovered %s", STATE_PATH, exc, backup)
        # Keep the broken file: it is the only evidence of what went wrong.
        try:
            os.replace(STATE_PATH, f"{STATE_PATH}.corrupt-{int(time.time())}")
        except OSError as rename_exc:
            log.warning("could not keep %s: %s", STATE_PATH, rename_exc)
    if not isinstance(stored, dict):
        # A valid JSON array/string is corruption too, not a first run: the
        # backup may still hold the revoked nonces.
        backup = f"{STATE_PATH}.bak"
        try:
            with open(backup) as fh:
                candidate = json.load(fh)
        except Exception:  # noqa: BLE001 - the backup is best effort
            candidate = None
        if not isinstance(candidate, dict):
            log.warning("ignoring %s: not an object", source)
            return
        log.warning("%s is not an object; recovered %s", source, backup)
        try:
            os.replace(STATE_PATH, f"{STATE_PATH}.corrupt-{int(time.time())}")
        except OSError as exc:
            log.warning("could not keep %s: %s", STATE_PATH, exc)
        stored, source = candidate, backup
    global last_busy
    with STATE_LOCK:
        state.update(clean_state(stored))
    if state.get("last_busy"):
        # A restart is not an idle period: keep counting from before it.
        last_busy = float(state["last_busy"])


def save_state():
    """Written to a temporary file and renamed: a crash must not truncate it.

    The endpoints run in a thread pool, so two saves can overlap; the rename is
    atomic and the lock keeps them from writing the same temporary file. The
    previous copy is kept as `.bak` and the directory is fsynced, so a power cut
    leaves either the old file or the new one, and a corrupt file can be
    recovered on the next start.
    """
    global STATE_WRITABLE, STATE_SAVE_FAILURES
    parent = os.path.dirname(STATE_PATH) or "."
    with STATE_LOCK:
        try:
            blob = json.dumps(dict(state), indent=2)
        except (TypeError, ValueError) as exc:
            # A value that cannot be serialised used to be one warning and a
            # silent no-op: every later save kept failing while /api/status
            # still said state_writable. Make it visible and retryable.
            STATE_SAVE_FAILURES += 1
            STATE_WRITABLE = False
            log.error("state is not serialisable: %s", exc)
            return
        tmp = f"{STATE_PATH}.tmp"
        backup = f"{STATE_PATH}.bak"
        try:
            os.makedirs(parent, exist_ok=True)
            if os.path.exists(STATE_PATH):
                try:
                    shutil.copyfile(STATE_PATH, backup)
                    # The backup holds the same revoked nonces as the live file.
                    os.chmod(backup, 0o600)
                except OSError as exc:
                    # Not fatal: the new state is still written.
                    log.warning("could not keep a backup of %s: %s", STATE_PATH, exc)
            with open(tmp, "w") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, STATE_PATH)
            os.chmod(STATE_PATH, 0o600)
            # The rename itself has to be durable: without this a power cut can
            # leave the directory entry pointing at the old inode.
            dir_fd = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError as exc:
            STATE_SAVE_FAILURES += 1
            if STATE_WRITABLE:
                log.warning("could not save %s: %s", STATE_PATH, exc)
            STATE_WRITABLE = False
            return
        if not STATE_WRITABLE:
            log.info("state is writable again: %s", STATE_PATH)
        STATE_WRITABLE = True


def check_state_writable():
    """Refuse to start when the state file cannot be written.

    `save_state()` only logs, which is right for one failed save and wrong for
    a read-only mount: the panel would keep answering, the revoked nonces would
    die with the process, and a cookie from a closed session would be accepted
    again after a restart. Two probes, because a save needs both: a file the
    directory allows creating and renaming — which a read-only file mount does
    not — and, when the state file already exists, a writable open of it, since
    a `-v ./auto.json:/state/auto.json:ro` bind mount leaves the directory
    writable and makes every later `os.replace()` fail.

    What it cannot catch is a mount that is simply absent: Docker creates the
    parent directory in the container's own layer, the checks pass, and the
    state dies with the container.
    """
    parent = os.path.dirname(STATE_PATH) or "."
    probe = f"{STATE_PATH}.probe"
    try:
        os.makedirs(parent, exist_ok=True)
        with open(probe, "w") as fh:
            fh.write("")
            fh.flush()
            os.fsync(fh.fileno())
        os.unlink(probe)
        if os.path.exists(STATE_PATH):
            # No truncation: this only asks the kernel whether it would let the
            # save write here. The state itself is left untouched.
            os.close(os.open(STATE_PATH, os.O_WRONLY))
    except OSError as exc:
        raise RuntimeError(f"the state file cannot be written: {STATE_PATH}: {exc}") from exc


# --- auth: login page -> signed session cookie; bearer token for automation ---
def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def same_text(a: str, b: str) -> bool:
    """compare_digest for text. A non-ASCII password must be a 401, not a 500."""
    return secrets.compare_digest(a.encode("utf-8", "replace"), b.encode("utf-8", "replace"))


def is_trusted_proxy(request: Request) -> bool:
    """Whether forwarded headers from this request may be believed.

    Two proofs: the peer is a configured address/network, or the request carries
    the shared `X-Panel-Proxy-Token` the proxy adds. The second one exists
    because Docker NAT hides the proxy's address behind the bridge gateway.
    """
    if PROXY_SECRET and same_text(request.headers.get("x-panel-proxy-token", ""), PROXY_SECRET):
        return True
    peer = getattr(getattr(request, "client", None), "host", None) or ""
    if peer in TRUSTED_PROXIES:
        return True
    try:
        address = ipaddress.ip_address(peer)
    except ValueError:
        return False
    return any(address in network for network in TRUSTED_NETWORKS)


def trusting_address(host: str) -> bool:
    """Whether one forwarded hop is one of our proxies."""
    if host in TRUSTED_PROXIES:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(address in network for network in TRUSTED_NETWORKS)


def is_https(request: Request) -> bool:
    if is_trusted_proxy(request):
        # A proxy may append: the first value is the one it saw.
        proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        if proto:
            return proto == "https"
    url = getattr(request, "url", None)
    scheme = getattr(url, "scheme", "") or str(url or "").split(":", 1)[0]
    return scheme == "https"


def make_session(user: str) -> str:
    payload = {"u": user, "exp": int(time.time()) + SESSION_TTL, "n": secrets.token_urlsafe(12)}
    body = _b64e(json.dumps(payload, separators=(",", ":")).encode())
    sig = _b64e(hmac.new(SESSION_KEY, body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def session_payload(request: Request) -> dict:
    """Verified session payload, or {} when the cookie is absent/invalid/revoked."""
    raw = request.cookies.get(SESSION_COOKIE, "")
    body, _, sig = raw.partition(".")
    if not body or not sig:
        return {}
    expected = _b64e(hmac.new(SESSION_KEY, body.encode(), hashlib.sha256).digest())
    if not same_text(sig, expected):
        return {}
    try:
        payload = json.loads(_b64d(body))
    except (ValueError, TypeError):
        return {}
    if int(payload.get("exp", 0)) < time.time():
        return {}
    if payload.get("n") in state.get("revoked", {}):
        return {}
    if payload.get("u") != PANEL_USER:
        return {}
    return payload


def read_session(request: Request) -> str:
    return str(session_payload(request).get("u") or "")


def has_bearer(request: Request) -> bool:
    header = request.headers.get("authorization", "")
    return bool(PANEL_TOKEN) and (
        same_text(header, f"Bearer {PANEL_TOKEN}")
        or same_text(request.headers.get("x-api-token", ""), PANEL_TOKEN)
    )


def same_origin(request: Request) -> bool:
    """Whether an unsafe request comes from this page's own origin.

    `Origin` is what a browser sends on a cross-site POST; `Sec-Fetch-Site`
    covers the ones that do not. A request with neither is a script, and a
    script that already holds the session cookie is not a CSRF.
    """
    site = request.headers.get("sec-fetch-site")
    if site and site not in ("same-origin", "none"):
        return False
    origin = request.headers.get("origin")
    if origin:
        return urlparse(origin).netloc == request.headers.get("host", "")
    return True


def require_auth(request: Request) -> str:
    if has_bearer(request):
        return "token"
    user = read_session(request)
    if user:
        # Cookie-authenticated writes must come from this same origin.
        if request.method not in ("GET", "HEAD", "OPTIONS") and not same_origin(request):
            raise HTTPException(403, "cross-origin request rejected")
        return user
    raise HTTPException(401, "unauthorized")


@contextlib.contextmanager
def mode_gate(operation="mode change", mode=None):
    """One consumer transition at a time, with a bounded wait.

    `/api/mode` holds it for the whole multi-minute move; a manual consumer
    action takes it for its own side effect. When it is busy the caller gets a
    503 that names the holder, not a request that hangs past every proxy
    timeout and then fires in the background.
    """
    if not MODE_LOCK.acquire(timeout=MODE_LOCK_TIMEOUT):
        holder = MODE_STATE.get("operation") or "another consumer transition"
        raise HTTPException(503, f"{holder} is already running; retry in a minute",
                            headers={"Retry-After": "5"})
    MODE_STATE.update({"busy": True, "since": time.time(),
                       "operation": operation, "mode": mode})
    try:
        yield
    finally:
        MODE_STATE.update({"busy": False, "since": 0.0, "operation": None, "mode": None})
        MODE_LOCK.release()


# --- helpers ---
def _text(value):
    """A captured stream as text.

    `subprocess.TimeoutExpired` hands back the raw bytes even when the call was
    made with `text=True`, so every caller that reads `.stdout` after a timeout
    would compare bytes with a string.
    """
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value or ""


def run(cmd, timeout=30, **kwargs):
    """A command, with its timeout and its missing binary turned into a result.

    Every caller checks `returncode` and answers with one sentence of its own:
    what the far side said goes to the log, which is a far more useful place
    than a 500 from an unreachable host.
    """
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kwargs)
    except subprocess.TimeoutExpired as exc:
        # The rows a `find` printed before the deadline are still a listing:
        # throwing them away turned a slow folder into "could not read".
        return subprocess.CompletedProcess(cmd, 124, _text(exc.stdout),
                                           _text(exc.stderr) or f"timed out after {timeout}s")
    except OSError as exc:
        return subprocess.CompletedProcess(cmd, 127, "", str(exc))


def submit_probes(jobs):
    """Start the independent probes; the caller collects them when it needs them."""
    return {name: PROBE_POOL.submit(job) for name, job in jobs.items()}


def collect_probes(futures):
    """Keep every answer, including failures, under one deadline for the batch."""
    deadline = time.monotonic() + 90
    out = {}
    for name, future in futures.items():
        try:
            out[name] = future.result(timeout=max(0.0, deadline - time.monotonic()))
        except Exception as exc:  # noqa: BLE001 - a failed probe is an answer
            future.cancel()
            out[name] = exc
    return out


def gather_probes(jobs):
    """Run independent probes at once and keep every answer, including failures."""
    return collect_probes(submit_probes(jobs))


def llama_request(method, path, **kwargs):
    """A call to the router, with the key if one is configured."""
    kwargs.setdefault("timeout", 8)
    return httpx.request(method, f"{LLAMA_URL}{path}", headers=dict(LLAMA_HEADERS), **kwargs)


# One TCP session, reused: every probe is 6 SSH calls and a fresh handshake is
# ~150 ms each. `%C` is a hash of host/user/port, so the path stays short.
SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=6",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=/tmp/gpu-panel-%C",
    "-o", "ControlPersist=60",
    # A host that stops answering (reboot, kernel hang) must end the call, not
    # leave a probe worker waiting for the TCP stack to notice.
    "-o", "ServerAliveInterval=5",
    "-o", "ServerAliveCountMax=3",
]


def ssh(host, command, timeout=30):
    return run(["ssh", *SSH_OPTS, host, command], timeout)


def ssh_failure(p, message):
    """A short 502 for the browser, with the reason only in the log.

    The stderr of an SSH round trip carries the key path, the host name and
    whatever the remote tool printed. None of that belongs in a response body:
    the operator has `docker logs`, the page gets one sentence.
    """
    detail = (p.stderr or p.stdout or "").strip()
    if detail:
        log.warning("%s: %s", message, detail[:500])
    return HTTPException(502, message)


def ai_cmd(command):
    """A command where llama.cpp and ComfyUI live: on AI_HOST, or in its CT."""
    return f"pct exec {AI_CTID} -- {command}" if AI_CTID else command


def ssh_script(host, script, timeout=60):
    payload = base64.b64encode(script.encode()).decode()
    return run(["ssh", *SSH_OPTS, host, "base64 -d | sh"], timeout, input=payload)


def _tidy(value, scale=1, digits=None):
    """A sysfs number as the string nvidia-smi would have printed, or `N/A`.

    The dashboard was written against nvidia-smi's strings and keeps working on
    them: the AMD half of the probe produces the same ones, in the same units.
    """
    raw = _finite_number(value)
    if raw is None:
        return "N/A"
    scaled = raw / scale
    return str(int(round(scaled))) if digits is None else f"{scaled:.{digits}f}"


def _pcie_gen(speed):
    """`16.0 GT/s PCIe` -> `4`. AMD reports the rate, not the generation."""
    for rate, gen in (("2.5", "1"), ("5.0", "2"), ("8.0", "3"), ("16.0", "4"), ("32.0", "5"), ("64.0", "6")):
        if str(speed or "").strip().startswith(rate):
            return gen
    return "N/A"


def _fields(parts):
    """The `k=v` fields of one probe line, without trusting any of them."""
    out = {}
    for item in parts:
        key, sep, value = item.partition("=")
        if sep and key:
            out[key] = value
    return out


def _aer(raw):
    """PCIe error counters for one card, when the kernel exposes them."""
    counters = {name: _tidy(raw.get(f"aer_{name}")) for name in ("fatal", "nonfatal", "correctable")}
    if all(value == "N/A" for value in counters.values()):
        return None
    return counters


def parse_probe(text):
    """The probe's sections. Anything unrecognised is dropped, not trusted."""
    sections = {"tools": {}, "sysfs": [], "nvinfo": [], "gpu": [], "procs": [], "rc": {}}
    current = ""
    for line in text.splitlines():
        if line.startswith("@@"):
            current = line[2:].strip()
            continue
        if current == "tools" and line.startswith("tool\t"):
            sections["tools"].update({k: v == "1" for k, v in _fields(line.split("\t")[1:]).items()})
        elif current == "sysfs" and line.startswith("card\t"):
            sections["sysfs"].append(_fields(line.split("\t")[1:]))
        elif current == "nvinfo" and line.startswith("nv\t"):
            sections["nvinfo"].append(_fields(line.split("\t")[1:]))
        elif current == "gpu":
            sections["gpu"].append(line)
        elif current == "procs":
            sections["procs"].append(line)
        elif current.endswith("_rc") and line.strip():
            sections["rc"][current[: -len("_rc")]] = line.strip()
    return sections


def sysfs_card(raw, vendor, tools):
    """A card read from sysfs: no vendor tool, no ROCm, no driver-specific code.

    AMD exposes everything the dashboard shows through /sys/class/drm, which is
    in the kernel and not in ROCm. Intel exposes presence and its driver; the
    panel reports it because Jellyfin's VAAPI fallback depends on that GPU, and
    not drawing it was the panel lying about the machine.
    """
    cap_min, cap_max = raw.get("cap_min"), raw.get("cap_max")
    setter = None
    if _tidy(cap_min) != "N/A" and _tidy(cap_max) != "N/A":
        if vendor == "amd":
            setter = "amd-smi" if tools.get("amd-smi") else ("rocm-smi" if tools.get("rocm-smi") else "sysfs")
        else:
            # Intel Arc and any other card whose driver exposes power1_cap: the
            # kernel takes the write even when the vendor ships no tool.
            setter = "sysfs"
    return {
        "index": str(raw.get("drm") or "").removeprefix("card") or None,
        "drm": raw.get("drm") or None,
        # The UUID is what nvidia-smi calls identity; amdgpu has `unique_id` and
        # the PCI address is the one every vendor has.
        "uuid": raw.get("unique_id") or raw.get("bdf") or None,
        "pci": _bdf(raw.get("bdf")),
        "vendor": vendor,
        "name": raw.get("name") or VENDOR_LABEL.get(vendor, "GPU"),
        "driver": raw.get("driver") or "",
        "mem_used": _tidy(raw.get("vram_used"), 2**20),
        "mem_total": _tidy(raw.get("vram_total"), 2**20),
        "util": _tidy(raw.get("busy")),
        "temp": _tidy(raw.get("temp"), 1000),
        "power_draw": _tidy(raw.get("power"), 10**6),
        "power_limit": _tidy(raw.get("cap"), 10**6, 2),
        "power_default": _tidy(raw.get("cap_default"), 10**6, 2),
        "power_min": _tidy(raw.get("cap_min"), 10**6),
        "power_max": _tidy(raw.get("cap_max"), 10**6),
        "clk_sm": _tidy(raw.get("clk"), 10**6),
        "clk_mem": _tidy(raw.get("clk_mem"), 10**6),
        "pcie_gen": _pcie_gen(raw.get("link_speed")),
        "pcie_width": _tidy(raw.get("link_width")),
        "processes": [],
        "bus_visible": True,
        "driver_visible": bool(raw.get("driver")),
        "power_settable": bool(setter),
        # `amd-smi set -g` takes one card; `rocm-smi --setpoweroverdrive` is one
        # value for the whole machine, so per-card is a promise it cannot keep.
        "power_per_card": setter in ("amd-smi", "sysfs", "nvidia-smi"),
        "setter": setter,
        "aer": _aer(raw),
    }


def _gpu_row(line):
    """nvidia-smi's CSV for one card, even when its name contains a comma.

    `name` is the only free-text column and the columns after it are fixed, so
    a row that does not split into exactly `GPU_KEYS` fields is rebuilt from
    both ends instead of being dropped as unreadable. One comma in a card name
    used to remove that card from the dashboard.
    """
    raw = line.split(",")
    parts = [value.strip() for value in raw]
    if len(parts) == len(GPU_KEYS):
        return parts
    tail = len(GPU_KEYS) - 3
    if len(parts) <= tail + 2 or tail < 0:
        return None
    # The raw join keeps the separator's own spacing: `Tesla P100, 16GB` does
    # not become `Tesla P100,16GB`.
    name = ",".join(raw[2:-tail]).strip()
    return [parts[0], parts[1], name, *parts[-tail:]]


def _bdf(value):
    """A PCI address as `domain:bus:dev.fn`, whichever domain width printed it.

    The kernel's `/sys` always uses four hex digits, while the NVIDIA driver
    has printed eight (`00000000:01:00.0`). Comparing the raw strings made one
    card look like a bus card *and* a lost driver card.
    """
    text = str(value or "").strip().lower()
    parts = text.split(":")
    if len(parts) != 3:
        return text
    try:
        return f"{int(parts[0], 16):04x}:{parts[1]}:{parts[2]}"
    except ValueError:
        return text


def build_cards(sections):
    """One card list from the two views the probe returns, and the errors.

    nvidia-smi is the driver's view and sysfs is the bus's. A card in both is a
    healthy card; a card only on the bus is one the driver lost (`Xid 79`, a
    crashed module); a card in neither is off the bus. The list keeps the two
    flags so the dashboard can say which of the three happened.
    """
    tools = sections["tools"]
    errors = []
    bus = {_bdf(raw.get("bdf")): raw for raw in sections["sysfs"] if raw.get("bdf")}
    # /proc/driver/nvidia is the only place that ties nvidia-smi's UUID to the
    # PCI address the bus reports, and both directions are needed: one to attach
    # the address to the driver's row, the other to keep the UUID of a card the
    # driver stopped listing.
    uuid_by_bdf = {_bdf(r.get("bdf")): r["uuid"] for r in sections["nvinfo"] if r.get("bdf") and r.get("uuid")}
    bdf_by_uuid = {r["uuid"]: _bdf(r.get("bdf")) for r in sections["nvinfo"] if r.get("bdf") and r.get("uuid")}
    cards = []
    claimed = set()

    for line in sections["gpu"]:
        parts = _gpu_row(line)
        if parts is None:
            if line.strip():
                # `Unable to determine the device handle for GPU 0000:01:00.0:
                # GPU is lost.` lands here, and it is evidence, not noise.
                errors.append(line.strip()[:300])
            continue
        card = dict(zip(GPU_KEYS, parts, strict=True))
        card["pci"] = bdf_by_uuid.get(card.get("uuid")) or ""
        card["vendor"] = "nvidia"
        # An empty bus view (a headless host with no nvidia-drm node) is not
        # evidence that the card is off the bus.
        card["bus_visible"] = (card["pci"] in bus) if (card["pci"] and bus) else None
        card["driver_visible"] = True
        card["setter"] = "nvidia-smi" if tools.get("nvidia-smi", True) else None
        card["power_per_card"] = True
        card["power_settable"] = (
            as_number(card.get("power_min"), None) is not None
            and as_number(card.get("power_max"), None) is not None
        )
        card["aer"] = _aer(bus.get(card["pci"]) or {})
        card["processes"] = []
        if card["pci"]:
            claimed.add(card["pci"])
        cards.append(card)

    by_uuid = {card.get("uuid"): card for card in cards}
    for line in sections["procs"]:
        parts = [value.strip() for value in line.split(",")]
        # The process name is free text too: uuid, pid, name (commas and all),
        # memory. A name with a comma dropped the row and left the card "idle".
        if len(parts) < 4 or not parts[1].isdigit():
            if line.strip():
                errors.append(line.strip()[:200])
            continue
        proc = {"pid": parts[1], "name": ",".join(parts[2:-1]),
                "mem_mib": int(parts[-1]) if parts[-1].isdigit() else 0}
        target = by_uuid.get(parts[0])
        if target is not None:
            proc["gpu"] = target["index"]
            target["processes"].append(proc)

    for bdf, raw in bus.items():
        if bdf in claimed:
            continue
        vendor = VENDORS.get(str(raw.get("vendor") or "").lower(), "unknown")
        card = sysfs_card(raw, vendor, tools)
        if uuid_by_bdf.get(bdf):
            card["uuid"] = uuid_by_bdf[bdf]
        if vendor == "nvidia":
            # On the bus, invisible to nvidia-smi: this is a card the driver
            # gave up on, not a card that is missing from the machine.
            card["driver_visible"] = False
        cards.append(card)

    order = {"nvidia": 0, "amd": 1, "intel": 2}
    cards.sort(key=lambda card: (order.get(card.get("vendor"), 3), as_number(card.get("index"), 99)))
    return cards, errors


def power_command(card, watts):
    """The vendor command that sets a power limit, or None when there is none.

    NVIDIA answers to `nvidia-smi -i <index> -pl`. AMD answers to `amd-smi set`
    when that tool is installed, and to the older `rocm-smi --setpoweroverdrive`
    (one machine-wide value, not one per card) when it is not. Intel exposes no
    power cap at all, and that is not a failure: it is a card the dashboard must
    not offer a slider for.
    """
    setter = card.get("setter")
    if setter is None:
        # A card the driver gave up on has a sysfs index, not an nvidia-smi one:
        # `-i 0` would change the limit of a healthy card.
        if card.get("driver_visible", True) is not True:
            return None
        setter = "nvidia-smi" if card.get("vendor") in (None, "nvidia") else ""
    index = card.get("index")
    if setter == "nvidia-smi" and index is not None:
        return f"nvidia-smi -i {index} -pl {watts}"
    if setter == "amd-smi":
        # amd-smi's `-g` is not the DRM card number: it takes a BDF/UUID (or
        # its own discovery-order index). Passing "card1" as "1" hits the wrong
        # device as soon as any other DRM card exists, so the PCI address that
        # every AMD card reports is the only safe target.
        target = card.get("pci") or index
        if target:
            return f"amd-smi set -g {target} --power-cap {watts}"
    if setter == "rocm-smi":
        return f"rocm-smi --setpoweroverdrive {watts}"
    if setter == "sysfs" and card.get("drm"):
        micro = int(round(float(watts) * 1000000))
        # The hwmon number is assigned by the driver, so it is globbed rather
        # than remembered: reinstalling the driver renumbers it.
        return (f"for f in /sys/class/drm/{card['drm']}/device/hwmon/hwmon*/power1_cap; "
                f"do echo {micro} > \"$f\" || exit 1; done")
    return None


# The last card probe, read by /api/health: the healthcheck runs every 30 s and
# must not spend an SSH round trip of its own on every tick.
PROBE_STATE = {"at": 0.0, "ok": False, "cards": 0, "reason": "none"}
# Older than this and the panel has not seen the host for six ticks: not healthy.
HEALTH_PROBE_MAX_AGE = 120


def probe_cards():
    """Every card, or why there are none. This one does not raise.

    A host that answers with zero cards is not a broken host: it is a machine
    whose driver is unloaded or whose cards are gone, and that is the event the
    inventory exists to record. Only a host that cannot be read at all is an
    error, and it is raised by `gpu_status`.
    """
    p = ssh_script(GPU_HOST, PROBE_SCRIPT.replace("@FIELDS@", GPU_FIELDS), timeout=30)
    text = p.stdout or ""
    if "@@end" not in text:
        detail = (p.stderr or p.stdout or "").strip().splitlines()
        reason = "ssh"
        probe = {
            "host_ok": False,
            "cards": [],
            "errors": [detail[-1][:300]] if detail else [f"the probe returned nothing (exit {p.returncode})"],
            "tools": {},
            "rc": {},
        }
    else:
        sections = parse_probe(text)
        cards, errors = build_cards(sections)
        # A wedged `nvidia-smi` is not a card the driver lost: the probe kills it
        # after 10 s and only the bus view comes back, which used to be recorded
        # as `blind` and counted as flapping every time it happened. Any other
        # non-zero exit is the same unknown driver view, and a missing tool is
        # not an error on an AMD-only host.
        gpu_rc = sections["rc"].get("gpu") or ""
        if gpu_rc == "124":
            errors.append("nvidia-smi did not answer in 10 s: the driver's view is unknown")
            for card in cards:
                if card.get("vendor") == "nvidia" and card.get("driver_visible") is False:
                    card["driver_visible"] = None
            reason = "wedged"
        elif gpu_rc == "127":
            for card in cards:
                if card.get("vendor") == "nvidia" and card.get("driver_visible") is False:
                    card["driver_visible"] = None
            reason = "ok" if cards else "empty"
        elif gpu_rc not in ("", "0"):
            errors.append(f"nvidia-smi exited {gpu_rc}: the driver's view is unknown")
            for card in cards:
                if card.get("vendor") == "nvidia" and card.get("driver_visible") is False:
                    card["driver_visible"] = None
            reason = "wedged"
        elif not cards:
            # The host answered and the machine has no card: a real (and
            # different) state, not a failure of the probe.
            reason = "empty"
        else:
            reason = "ok"
        procs_rc = sections["rc"].get("procs") or ""
        if procs_rc not in ("", "0", "127"):
            errors.append(f"nvidia-smi compute-apps exited {procs_rc}: processes unknown")
            for card in cards:
                if card.get("vendor") == "nvidia":
                    card["processes_unknown"] = True
        probe = {
            "host_ok": True,
            "cards": cards,
            "errors": errors,
            "tools": sections["tools"],
            "rc": sections["rc"],
        }
    probe["reason"] = reason
    # Only a probe that reached the host counts: a host that is rebooting has to
    # turn the container unhealthy instead of leaving the last good answer in
    # place forever.
    PROBE_STATE.update({"at": time.time(), "ok": probe["host_ok"],
                        "cards": len(probe["cards"]), "reason": reason})
    return probe


def probe_view(probe):
    """The part of a probe that belongs in /api/status: what failed and why."""
    return {
        "host_ok": probe.get("host_ok"),
        "reason": probe.get("reason"),
        "tools": probe.get("tools") or {},
        "errors": list(probe.get("errors") or [])[:5],
        "nvidia_smi": (probe.get("rc") or {}).get("gpu"),
    }


def is_llama_process(proc):
    """Whether a compute process is llama.cpp itself.

    The router's child keeps the VRAM while idle between requests, so it must
    not keep the idle clock at zero forever; another consumer with the card is
    activity, and a process list we could not read is unknown, not idle.
    """
    return "llama" in str(proc.get("name") or "").lower()


def single_card(cards, probe=None):
    """The first card, with every card attached: what the controls read."""
    if not cards:
        empty = dict.fromkeys(GPU_KEYS, "N/A")
        empty.update({
            "index": None, "uuid": None, "name": "no cards", "driver": "", "vendor": None,
            "pci": "", "processes": [], "util_max": 0, "busy": False, "power_limits": [], "gpus": [],
            "power_settable": False, "bus_visible": None, "driver_visible": None,
        })
        if probe is not None:
            empty["probe"] = probe_view(probe)
        return empty
    gpu = dict(cards[0])
    # A card is busy if any card is busy. `N/A` counts as zero for the number,
    # but a process holding VRAM is proof that the card is in use: MIG and some
    # APUs never report a utilization percentage, and treating that as idle
    # unloaded llama.cpp in the middle of an inference.
    gpu["util_max"] = max(int(as_number(card.get("util"))) for card in cards)
    gpu["busy"] = (
        gpu["util_max"] > 0
        or any(card.get("processes_unknown") for card in cards)
        or any(not is_llama_process(proc)
               for card in cards for proc in (card.get("processes") or []))
    )
    gpu["power_limits"] = [card.get("power_limit") for card in cards]
    gpu["gpus"] = cards
    if probe is not None:
        gpu["probe"] = probe_view(probe)
    return gpu


def gpu_status():
    """Every card, plus the single-card shape the power controls still read.

    Processes are attributed by UUID: without that the second card looks idle.
    Zero cards is not a 502: the inventory turns it into an event with a time.
    """
    global probe_failing
    probe = probe_cards()
    if not probe["host_ok"]:
        # Once per failure, not once per poll: the dashboard asks every 5 s and
        # a host that is off would write twelve identical warnings a minute.
        if not probe_failing:
            errors = probe.get("errors") or ["no answer"]
            log.warning("card probe failed: %s", errors[0][:500])
            probe_failing = True
        raise HTTPException(502, "could not read the cards on the GPU host")
    if probe_failing:
        probe_failing = False
        log.info("card probe answers again")
    return single_card(probe["cards"], probe)


def card_is_busy():
    """A fresh look at the cards, for the moment before an unload.

    The tick reads the card once and then decides; a request that arrived while
    that SSH ran has to count. A card host that does not answer is not proof of
    use, so the router's own idle answer stands.
    """
    try:
        gpu = gpu_status()
    except HTTPException:
        return False
    return bool(gpu.get("busy", gpu.get("util_max", 0) > 0))


def llama_models():
    """Every model the router serves, with its status.

    The last answer is remembered as a flag: `/api/health` can then say that the
    router is not answering without an SSH or a second request on the path of
    the container healthcheck.
    """
    global router_ok
    try:
        r = llama_request("GET", "/v1/models")
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            # A proxy's HTML error page or a `{"data": null}` is not a router
            # with no models, and it must not become a 200 with an error inside.
            raise ValueError("the router did not answer with a model list")
        models = [
            {"id": m.get("id"), "status": (m.get("status") or {}).get("value", "unknown")}
            for m in data["data"] if isinstance(m, dict)
        ]
    except Exception:
        router_ok = False
        raise
    router_ok = True
    return models


def llama_loaded():
    """Models holding the card: `loading` included.

    The router asks for the VRAM before it reports `loaded`, and a model on its
    way in is not a free card: `/api/llama/unload` used to answer an empty list
    and the dashboard said "Models unloaded" over 8 GB of them.
    """
    return [m for m in llama_models() if str(m.get("status", "")).lower().startswith("load")]


def llama_unload_all():
    """Unload every resident model. A refusal is an error, not an unload.

    `POST /models/unload` answered 404/500 used to be counted as done, and the
    caller then announced a freed card that still held 15 GB. A model that is
    still `loading` cannot be unloaded; it is reported as a 409, which the mode
    and the dashboard both read as "the card is not free yet".
    """
    resident = llama_loaded()
    waiting = [m["id"] for m in resident if m["status"] != "loaded"]
    out, refused = [], []
    for m in resident:
        if m["status"] != "loaded":
            continue
        r = llama_request("POST", "/models/unload", json={"model": m["id"]}, timeout=60)
        if 200 <= r.status_code < 300:
            out.append({"model": m["id"], "http": r.status_code})
        else:
            refused.append({"model": m["id"], "http": r.status_code})
    if refused:
        log.warning("the router did not unload %s",
                    ", ".join(f"{m['model']} ({m['http']})" for m in refused))
        raise HTTPException(502, f"the router did not unload {len(refused)} model(s)")
    if waiting:
        raise HTTPException(409, f"the router is still loading {len(waiting)} model(s)")
    return out


def llama_holding_card():
    """Whether a llama.cpp process still holds memory on a card.

    Only for the case where the router does not answer: a router that is down is
    not a router with no model, and its child keeps the 15 GB. `None` means the
    card could not be read, and then nothing is refused on a guess.
    """
    try:
        cards = gpu_status()["gpus"]
    except HTTPException:
        return None
    if any(card.get("processes_unknown") for card in cards):
        # A process list that could not be read is not an empty one: starting
        # a consumer here would be the OOM this check exists to avoid.
        return True
    for card in cards:
        for proc in card.get("processes") or []:
            name = str(proc.get("name") or "").lower()
            if "llama" in name and int(proc.get("mem_mib") or 0) > 1024:
                return True
    return False


# A log tail is one SSH of up to 25 s and the page polls it while Follow is on.
LLAMA_LOG_TTL = 3
LLAMA_LOG_CACHE = {"at": 0.0, "key": None, "value": None}
LLAMA_LOG_LOCK = threading.Lock()
# One reader at a time: two tabs polling Follow used to start two journalctl
# SSH calls for the same tail.
LLAMA_LOG_READ = threading.Lock()
# A path or a bare file name in the journal: the unit prints both.
GGUF_TOKEN = re.compile(r"[^\s'\"<>()\[\],;]+\.gguf", re.I)


def redact_log(lines):
    """Keep model names the display filter hides out of the tail.

    The tail is for debugging a load, not for naming a model the operator chose
    not to show; the rest of the line is left alone.
    """
    if not LLAMA_PUBLIC_MODELS:
        return list(lines)

    def hide(match):
        token = match.group(0)
        base = token.rsplit("/", 1)[-1]
        # Projectors and engrams are components, not models: hiding their path
        # only makes a failed vision load harder to read.
        if base.lower().startswith(("mmproj", "engram")):
            return token
        return token if public_model({"id": base}) else "[hidden model]"

    return [GGUF_TOKEN.sub(hide, line) for line in lines]


def llama_log_tail(lines=200):
    """The tail, cached for a few seconds: Follow polls, journald does not."""
    try:
        lines = max(20, min(int(lines), LLAMA_LOG_MAX))
    except (TypeError, ValueError):
        raise HTTPException(400, "lines must be an integer") from None
    key = (LLAMA_LOG_UNIT, lines)
    now = time.monotonic()
    with LLAMA_LOG_LOCK:
        hit = LLAMA_LOG_CACHE
        if hit["value"] is not None and hit["key"] == key and now - hit["at"] < LLAMA_LOG_TTL:
            return list(hit["value"])
    with LLAMA_LOG_READ:
        # Another caller may have filled the cache while this one waited.
        with LLAMA_LOG_LOCK:
            hit = LLAMA_LOG_CACHE
            if hit["value"] is not None and hit["key"] == key and time.monotonic() - hit["at"] < LLAMA_LOG_TTL:
                return list(hit["value"])
        out = redact_log(llama_logs(lines))
        with LLAMA_LOG_LOCK:
            LLAMA_LOG_CACHE.update({"at": time.monotonic(), "key": key, "value": list(out)})
    return out


def llama_logs(lines=200):
    """Last N journald lines of the llama.cpp unit, capped here and not in the browser."""
    try:
        lines = max(20, min(int(lines), LLAMA_LOG_MAX))
    except (TypeError, ValueError):
        raise HTTPException(400, "lines must be an integer") from None
    p = ssh(
        AI_HOST,
        ai_cmd(f"journalctl -u {shlex.quote(LLAMA_LOG_UNIT)} -n {lines} --no-pager -o short-iso"),
        timeout=25,
    )
    if p.returncode != 0:
        raise ssh_failure(p, "could not read the llama.cpp log")
    return [line for line in p.stdout.splitlines() if line.strip()]


# The models folder is an SSH round trip worth a full second, and the dashboard
# polls /api/status every five. Same shape as COMFY_STATE: a value and when it
# was read, and a caller that can force it.
DISK_STATE_TTL = 30
# A folder that cannot be read costs the whole `find` (8 s, `pct exec` included)
# and the poll happens every five: remembering the failure is what keeps a
# broken mount from answering the dashboard eight seconds late forever.
DISK_FAIL_TTL = 30
DISK_STATE = {"at": 0.0, "value": None, "error": None, "partial": False}


# The shard suffix llama.cpp writes on a split GGUF: `...-00001-of-00002`.
# In the Unsloth Qwen4 quants the last shard is the engram table (the n-gram
# embedding llama.cpp takes with `--ple`), not more weights, so a quant with
# shard 1 plus its engram is a complete model.
SHARD_SUFFIX = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})$")


def disk_roots():
    """The folders to scan: LLAMA_MODELS_DIR accepts a comma-separated list."""
    return [root.strip() for root in (LLAMA_MODELS_DIR or "").split(",") if root.strip()]


def _path_root(path, roots):
    """The configured root a scanned path belongs to, and the path inside it."""
    for root in sorted(roots, key=len, reverse=True):
        prefix = root.rstrip("/") + "/"
        if path.startswith(prefix):
            return root, path[len(prefix):]
    return None, None


def _disk_entries(lines, roots):
    """The find output as entries, deduplicated by the file behind a symlink.

    Two roots can reach the same file (a symlink under one, the real file under
    the other): `dev:ino` is the same for both, and the real file wins, because
    only its path carries the shard name the router's preset does not.
    """
    chosen = {}
    for line in lines:
        parts = line.split("\t")
        link = ""
        if len(parts) > 5:
            # A tab in the file name pushes the fields: split from the right.
            parts = line.rsplit("\t", 4)
        if len(parts) == 3:
            # The oldest shape (name, size, mtime), still accepted. A path that
            # is already absolute is not prefixed again.
            path, size, mtime = parts
            if roots and not path.startswith("/"):
                path = f"{roots[0].rstrip('/')}/{path}"
            ident = None
        elif len(parts) == 4:
            path, size, mtime, ident = parts
        elif len(parts) == 5:
            path, link, size, mtime, ident = parts
        else:
            log.warning("models folder: skipping unreadable line %r", line)
            continue
        if ident is not None and not re.fullmatch(r"\d+:\d+", ident):
            log.warning("models folder: skipping unreadable line %r", line)
            continue
        if ident is not None and ident.rsplit(":", 1)[-1] == "0":
            # FUSE/NAS mounts report st_ino 0 for every file: using it as
            # identity would collapse the whole listing into one row.
            ident = None
        try:
            root, rel = _path_root(path, roots)
            if root is None:
                # A truncated line (the 8 s deadline) or a path from a root
                # that is no longer configured: not a model of this listing.
                log.warning("models folder: skipping a path outside every root: %r", line[:200])
                continue
            entry = {"path": path, "link": link, "size": int(size),
                     "mtime": int(float(mtime)), "rel": rel, "root": root, "ident": ident}
        except ValueError:
            log.warning("models folder: skipping unreadable line %r", line)
            continue
        # find prunes these, but the parser is also fed by tests and by an
        # older find: a download cache is never a model.
        if any(part in (".cache", ".git", ".locks") for part in rel.split("/")[:-1]):
            continue
        if ident is None:
            chosen[("path", root, rel)] = entry
            continue
        current = chosen.get(ident)
        if current is None:
            entry["aliases"] = set()
            chosen[ident] = entry
        elif _prefer_entry(entry, current):
            # The name that lost the identity still names the same file: keep
            # it so a preset written against either one is served.
            entry["aliases"] = set(current.get("aliases") or ())
            entry["aliases"].add(current["rel"])
            chosen[ident] = entry
        else:
            current.setdefault("aliases", set()).add(entry["rel"])
    return list(chosen.values())


def _prefer_entry(candidate, current):
    """Keep the entry that names the file, then the shortest path.

    `find -L` follows the links, so `%l` is empty for a symlink and cannot tell
    it from its target. What it can tell is the name: the real file inside a
    quant folder carries the shard suffix, while a convenience symlink at the
    top of another root usually does not. Keeping the shard keeps `parts` and
    the engram attachment; otherwise the shortest path wins.
    """
    def score(entry):
        name = entry["rel"].rsplit("/", 1)[-1]
        stem = name[:-5] if name.lower().endswith(".gguf") else name
        return (0 if SHARD_SUFFIX.match(stem) else 1,
                entry["rel"].count("/"), len(entry["rel"]))
    return score(candidate) < score(current)


def _model_rows(entries):
    """One row per model, with its shards, engram and projector folded in.

    A quant lives in its own folder. The first shard is the model, a later
    shard (or a file named `engram-*`) is the n-gram table, and `mmproj` is the
    vision projector. The last two are not models of their own: they are
    labelled on the row they belong to, and the engram is optional.
    """
    by_dir = {}
    for entry in entries:
        rel = entry["rel"]
        directory, _, base = rel.rpartition("/")
        stem = base[:-5] if base.lower().endswith(".gguf") else base
        low = stem.lower()
        # The directory is relative to its own root: the same "" from two roots
        # is not the same folder, and an engram must not attach across roots.
        folder = (entry["root"], directory)
        group = by_dir.setdefault(folder, {"models": {}, "engrams": [], "vision": []})
        if low.startswith("mmproj"):
            group["vision"].append(entry)
            continue
        if re.match(r"^engram[-_.]", low):
            # The component, not a model that happens to be named Engram.
            group["engrams"].append(entry)
            continue
        shard = SHARD_SUFFIX.match(stem)
        if shard:
            name = shard.group("stem")
            info = group["models"].setdefault(name, {"rel": rel, "size": 0, "mtime": 0,
                                                     "parts": set(), "total": 0,
                                                     "aliases": set(), "root": entry["root"]})
            info.setdefault("aliases", set()).update(entry.get("aliases") or ())
            info["parts"].add(int(shard.group("part")))
            info["total"] = max(info["total"], int(shard.group("total")))
            if int(shard.group("part")) == 1:
                info["rel"] = rel
        else:
            info = group["models"].setdefault(stem, {"rel": rel, "size": 0, "mtime": 0,
                                                     "parts": {1}, "total": 1,
                                                     "aliases": set(), "root": entry["root"]})
        info.setdefault("aliases", set()).update(entry.get("aliases") or ())
        info["size"] += entry["size"]  # weights only; the engram is reported apart
        info["mtime"] = max(info["mtime"], entry["mtime"])

    rows = []
    for (_root, directory), group in by_dir.items():
        models = group["models"]
        if not models:
            # A folder with only an engram or a projector is not a model.
            continue
        for name, info in models.items():
            row = {"id": f"{directory}/{name}" if directory else name,
                   "size": info["size"], "mtime": info["mtime"]}
            total = info["total"] or 1
            missing = [part for part in range(1, total + 1) if part not in info["parts"]]
            # Components are attached to the only model in the folder; with more
            # than one, guessing which engram belongs to which would be wrong.
            if len(models) == 1 and group["engrams"]:
                row["engram"] = True
                row["engram_size"] = sum(entry["size"] for entry in group["engrams"])
                if missing == [total]:
                    # The last shard is this engram: the quant is complete.
                    missing = []
            if len(models) == 1 and group["vision"]:
                row["vision"] = True
                # Two projectors in one folder are two precisions, not a sum:
                # the label survives, the number does not.
                if len(group["vision"]) == 1:
                    row["mmproj_size"] = group["vision"][0]["size"]
            if total > 1:
                row["parts"] = {"have": sorted(info["parts"]), "of": total,
                                "complete": not missing}
            if info["rel"] != f"{row['id']}.gguf":
                row["path"] = info["rel"]
            aliases = sorted(alias for alias in (info.get("aliases") or ()) if alias != info["rel"])
            if aliases:
                row["aliases"] = aliases
            row["_root"] = info.get("root") or ""
            rows.append(row)
    # Two roots can hold the same relative name: disambiguate only those rows,
    # so every simple row keeps exactly the shape the API always had.
    counts = {}
    for row in rows:
        counts[row["id"]] = counts.get(row["id"], 0) + 1
    for row in rows:
        if counts[row["id"]] > 1:
            row["root"] = row.pop("_root", "")
        else:
            row.pop("_root", None)
    return sorted(rows, key=lambda model: model["id"].casefold())


def models_on_disk(force=False):
    """The GGUF models under LLAMA_MODELS_DIR, as llama.cpp sees them.

    One `find` over every configured root, two levels deep: Unsloth keeps each
    quant in its own folder (`<quant>/...-00001-of-00002.gguf` plus the engram).
    `%p` is the path as it was scanned and `%D:%i` the identity of the file
    behind it, so a symlink and its target are listed once.

    One SSH round trip per cache window: /api/status is polled every five
    seconds and this is a full second of it, while the folder changes at the
    speed of a `cp`. A failure is remembered for its own, shorter window: it is
    the same 8 s and a folder that comes back is seen within half a minute.
    """
    roots = disk_roots()
    if not roots:
        return []
    if not force and time.time() - DISK_STATE["at"] < (
            DISK_FAIL_TTL if DISK_STATE["error"] else DISK_STATE_TTL):
        if DISK_STATE["error"]:
            raise RuntimeError(DISK_STATE["error"])
        if DISK_STATE["value"] is not None:
            return DISK_STATE["value"]
    command = (
        "find -L " + " ".join(shlex.quote(root) for root in roots) +
        " -mindepth 1 -maxdepth 2 \\( -name .cache -o -name .git -o -name .locks \\) -prune "
        "-o -type f -name '*.gguf' -printf '%p\\t%l\\t%s\\t%T@\\t%D:%i\\n'"
    )
    # Eight seconds: the dashboard polls every five, and PROBE_POOL has six
    # workers for six probes, so a probe slower than the poll never gives its
    # worker back. A hung SSH is not worth the whole card.
    p = ssh(AI_HOST, ai_cmd(command), timeout=8)
    stdout = p.stdout or ""
    if p.returncode == 124 and stdout and not stdout.endswith("\n"):
        # A record the deadline cut in half is not a row: parse what completed.
        stdout = stdout.rsplit("\n", 1)[0]
    rows = [line for line in stdout.splitlines() if line.strip()]
    models = _model_rows(_disk_entries(rows, roots))
    # A folder with one unreadable subdirectory still lists the rest: `find`
    # says so on stderr and exits non-zero, but what it printed is a listing.
    if p.returncode != 0:
        if not rows:
            log.warning("models folder: could not read %s: %s", ", ".join(roots),
                        (p.stderr or p.stdout).strip()[:500])
            DISK_STATE.update({"at": time.time(), "value": None, "partial": False,
                               "error": "could not read the models folder"})
            raise RuntimeError("could not read the models folder")
        log.debug("find over %s exited %s: %s", ", ".join(roots), p.returncode,
                  (p.stderr or p.stdout).strip())
    DISK_STATE.update({"at": time.time(), "value": models, "error": None,
                       "partial": bool(p.returncode)})
    return models


def public_model(model):
    """Whether the panel may name this id at all (see LLAMA_PUBLIC_MODELS).

    The filter is a substring of the basename, never of the folder prefix, and
    a full id whose family matches an entry names the same model.
    """
    if not LLAMA_PUBLIC_MODELS:
        return True
    # A substring of the basename, never the folder prefix. Family equality is
    # deliberately not used here: two quants of one model are different files,
    # and naming one must not reveal the other.
    name = model_key(model.get("id"))
    return any(p in name for p in LLAMA_PUBLIC_MODELS)


def listed_models(models):
    """Keep only the models the panel is allowed to name (see LLAMA_PUBLIC_MODELS)."""
    return [m for m in models if public_model(m)]


def model_key(name):
    """A model's name on both sides: no directory, no `.gguf`, no case.

    The router answers with whatever its presets say (`x`, `x.gguf`, a full
    path); the folder answers with `%f`, already bare.
    """
    base = str(name or "").rsplit("/", 1)[-1]
    if base.lower().endswith(".gguf"):
        base = base[:-len(".gguf")]
    # The folder lists the first shard; the router lists the preset name. Both
    # sides lose the suffix so the load mark crosses to the file.
    base = re.sub(r"-\d{5}-of-\d{5}$", "", base)
    return base.lower()


# The quant tag in a file or preset name: `UD-IQ4_XS`, `Q4_K_XL`, `BF16`.
QUANT_TOKEN = re.compile(
    r"(?:^|[-_.])(?:ud[-_])?"
    r"(?:iq\d+(?:[_-][a-z0-9]+)?|q\d+(?:[_-][a-z0-9]+)*|bf16|f16|f32|mx[a-z0-9]+)"
    r"(?=$|[-_.])",
    re.I,
)


def family_key(name):
    """The model a file and its preset share, with the quant tag removed.

    Unsloth names a file `<model>-UD-IQ4_XS` and the preset `<model>-IQ4_XS`;
    comparing the stems alone leaves the row unserved. Only an exact family is
    used, and only when it is unique on both sides.
    """
    key = model_key(name)
    family = re.sub(r"[-_.]{2,}", "-", QUANT_TOKEN.sub("-", key)).strip("-._")
    return family or key


def model_keys(model):
    """Every name a row may be served under."""
    ident = str(model.get("id") or "")
    keys = {model_key(ident), family_key(ident)}
    directory = ident.rpartition("/")[0]
    if directory:
        keys.add(model_key(directory))
    for alias in model.get("aliases") or ():
        keys.add(model_key(alias))
        keys.add(family_key(alias))
    return {key for key in keys if key}


def disk_models_view(models, served=()):
    """The folder says what there is, the router what it serves: mark both.

    A router that does not answer costs the marks, never the listing. The
    display filter (`LLAMA_PUBLIC_MODELS`) is applied by the caller, not here:
    a model hidden by policy is still a model the folder detected, and the
    counts have to be able to say so.
    """
    states = {model_key(m.get("id")): str(m.get("status") or "") for m in served or ()}
    families = {}
    for model in served or ():
        families.setdefault(family_key(model.get("id")), []).append(str(model.get("status") or ""))
    family_rows = {}
    for model in models:
        family = family_key(model.get("id"))
        family_rows[family] = family_rows.get(family, 0) + 1
    view = []
    for model in models:
        keys = model_keys(model)
        match = next((key for key in keys if key in states), None)
        status = states.get(match, "") if match else ""
        matched = "stem" if match else None
        if match is None:
            # Only a unique family on both sides is a match: guessing between
            # two quants of the same model would mark the wrong file served.
            family = family_key(model.get("id"))
            hits = families.get(family)
            if hits and len(hits) == 1 and family_rows.get(family) == 1:
                status, matched = hits[0], "family"
        row = {**model, "served": matched is not None,
               "loaded": status.startswith("load")}
        if matched:
            row["matched"] = matched
        if not public_model(model):
            row["hidden"] = True
        view.append(row)
    return view


def model_names(models):
    """Names for messages: the listed ids, plus how many unlisted ones were touched."""
    listed = listed_models(models)
    names = [m.get("id") for m in listed]
    unlisted = len(models) - len(listed)
    if unlisted:
        names.append(f"{unlisted} unlisted")
    return names


# Reads that do not change between polls. The value is copied on the way out:
# callers put it in the JSON answer and must not share the cached object.
READ_CACHE = {}
READ_LOCKS = {}
READ_LOCK = threading.Lock()


def _read_lock(key):
    with READ_LOCK:
        return READ_LOCKS.setdefault(key, threading.Lock())


def cached_read(key, ttl, read):
    now = time.monotonic()
    hit = READ_CACHE.get(key)
    if hit and now - hit[0] < ttl:
        return copy.deepcopy(hit[1])
    # One lock per key: three independent SSH reads used to run one after the
    # other behind a single global lock.
    with _read_lock(key):
        hit = READ_CACHE.get(key)
        now = time.monotonic()
        if hit and now - hit[0] < ttl:
            return copy.deepcopy(hit[1])
        value = read()
        READ_CACHE[key] = (now, value)
        return copy.deepcopy(value)


def forget_reading(*keys):
    for key in keys:
        with _read_lock(key):
            READ_CACHE.pop(key, None)


def immich_ml_state():
    if not IMMICH:
        return "unconfigured"
    p = ssh(IMMICH_HOST, f"docker inspect -f '{{{{.State.Status}}}}' {IMMICH_ML_CONTAINER}", timeout=8)
    return p.stdout.strip() or "unknown"


# A stopped ComfyUI has no API to answer with, so its state comes from the
# container: `pct exec` plus `docker inspect` is over a second, and a container
# does not change state between two dashboard polls. Actions force it.
COMFY_STATE_TTL = 15
# A container that is not there at all is not news every 15 s: each look is a
# `pct exec` of over a second, and the answer only changes when it is created.
COMFY_UNKNOWN_TTL = 120
COMFY_STATE = {"at": 0.0, "value": None, "ttl": COMFY_STATE_TTL}


def comfy_state(force=False):
    """Whether ComfyUI is up. HTTP first: it answers in five ms.

    The container is the fallback, because a ComfyUI that is still booting has
    no API yet but is not stopped either. That fallback is remembered for
    COMFY_STATE_TTL seconds — and a start/stop/restart asks again.
    """
    if not COMFY:
        return "unconfigured"
    if COMFY_API:
        try:
            if httpx.get(f"{COMFY_URL}/system_stats", timeout=3).is_success:
                COMFY_STATE.update({"at": time.time(), "value": "running", "ttl": COMFY_STATE_TTL})
                return "running"
        except Exception:  # noqa: BLE001 - not answering: ask the container
            pass
    now = time.time()
    if not force and COMFY_STATE["value"] and now - COMFY_STATE["at"] < COMFY_STATE["ttl"]:
        return COMFY_STATE["value"]
    p = ssh(AI_HOST, ai_cmd(f"docker inspect -f '{{{{.State.Status}}}}' {shlex.quote(COMFY_CONTAINER)}"))
    value = p.stdout.strip() or "unknown"
    ttl = COMFY_STATE_TTL if value != "unknown" else COMFY_UNKNOWN_TTL
    COMFY_STATE.update({"at": now, "value": value, "ttl": ttl})
    return value


def comfy(action):
    if action not in ("start", "stop", "restart"):
        raise HTTPException(400, "action must be start, stop or restart")
    if not COMFY:
        return {"action": action, "skipped": "ComfyUI is not configured"}
    p = ssh(AI_HOST, ai_cmd(f"docker {action} {shlex.quote(COMFY_CONTAINER)}"), timeout=90)
    if p.returncode != 0:
        raise ssh_failure(p, f"ComfyUI did not {action}")
    # The remembered state is now wrong on purpose: ask again.
    comfy_state(force=True)
    return {"action": action, "ok": True}


def comfy_queue_depth():
    """Prompts running or waiting: stopping the container would kill them.

    No API means unknown, not empty: the timer is inert without `COMFY_URL`, and
    a release that cannot see the queue must leave the container alone.
    """
    if not COMFY_API:
        return None
    try:
        queue = httpx.get(f"{COMFY_URL}/queue", timeout=6).json()
        return len(queue.get("queue_running") or []) + len(queue.get("queue_pending") or [])
    except Exception:  # noqa: BLE001 - a starting container has no API yet
        # Unknown, not empty: stopping on this would kill prompts in flight.
        return None


def comfy_release(why=None):
    """Stop ComfyUI (only when idle) and hand the card back."""
    if not COMFY_API:
        # Without the API the queue is unknown, and stopping would kill a
        # prompt. The timer is inert, not a warning every twenty seconds.
        return False
    depth = comfy_queue_depth()
    if depth is None:
        log.warning("ComfyUI: could not read its queue, leaving it alone")
        return False
    if depth:
        return False
    with contextlib.suppress(HTTPException):
        comfy("stop")
        if why:
            record_action(why)
        return True
    return False


def comfy_stats():
    """State from ComfyUI itself: running, how much VRAM it sees free and how
    many prompts are queued. Silently empty when the container is down."""
    if not COMFY_API:
        return {"state": comfy_state()}
    # The cached state decides: a stopped container has no API, and probing it
    # on every poll was 8 s of timeout.
    known = COMFY_STATE.get("value")
    if known and known != "running" and time.time() - COMFY_STATE.get("at", 0) < COMFY_STATE.get("ttl", COMFY_STATE_TTL):
        return {"state": known}
    try:
        response = httpx.get(f"{COMFY_URL}/system_stats", timeout=8)
        response.raise_for_status()
        stats = response.json()
        # The API answering is the state: no second probe of the same URL.
        COMFY_STATE.update({"at": time.time(), "value": "running", "ttl": COMFY_STATE_TTL})
        out = {"state": "running"}
        device = (stats.get("devices") or [{}])[0]
        out["device"] = device.get("name")
        out["type"] = device.get("type")
        out["vram_free"] = round((device.get("vram_free") or 0) / 2**20)
        out["vram_total"] = round((device.get("vram_total") or 0) / 2**20)
        out["torch"] = (stats.get("system") or {}).get("pytorch_version")
        queue = httpx.get(f"{COMFY_URL}/queue", timeout=8)
        queue.raise_for_status()
        queue = queue.json()
        out["queue"] = len(queue.get("queue_running") or []) + len(queue.get("queue_pending") or [])
    except Exception as exc:  # noqa: BLE001 - a starting container has no API yet
        # The exception carries the internal COMFY_URL; the page gets a
        # sentence, the operator gets the detail in `docker logs`.
        log.warning("ComfyUI stats: %s", exc)
        out = {"state": comfy_state()}
        if out["state"] == "running":
            out["error"] = "ComfyUI's API did not answer"
    return out


def immich_ml(action):
    if not IMMICH:
        return {"action": action, "skipped": "Immich is not configured"}
    forget_reading("immich_ml", "immich_ffmpeg")
    try:
        # Ninety seconds, like ComfyUI: `docker stop` waits out the container's
        # own grace period, and the default thirty gave up in the middle of it.
        p = ssh(IMMICH_HOST, f"docker {action} {shlex.quote(IMMICH_ML_CONTAINER)}", timeout=90)
        if p.returncode != 0:
            raise ssh_failure(p, f"Immich ML did not {action}")
        return {"action": action, "ok": True}
    finally:
        # Also after: the SSH takes seconds, and a poll that ran meanwhile
        # could re-cache the state this action just changed.
        forget_reading("immich_ml", "immich_ffmpeg")


def immich_ml_queue_active():
    """Jobs running or waiting on the queues that want the ML container."""
    if not IMMICH:
        return 0
    script = "\n".join(
        f'echo "$(docker exec {IMMICH_REDIS_CONTAINER} redis-cli llen {IMMICH_QUEUE_PREFIX}:{q}:active) '
        f'$(docker exec {IMMICH_REDIS_CONTAINER} redis-cli llen {IMMICH_QUEUE_PREFIX}:{q}:wait)"'
        for q in IMMICH_ML_QUEUES
    )
    p = ssh_script(IMMICH_HOST, script)
    if p.returncode != 0:
        log.warning("Immich: could not read the ML queues, leaving it alone: %s",
                    (p.stderr or "").strip()[:120])
        return None
    rows = [line.split() for line in p.stdout.splitlines() if line.strip()]
    # One line per queue, two counters each. `NOAUTH` or a half-answered queue
    # lands here as text; counting the digits it happens to contain read that
    # queue as idle and stopped the container with work in it.
    if len(rows) != len(IMMICH_ML_QUEUES):
        log.warning("Immich: partial ML queue read, leaving it alone: %s",
                    (p.stdout or "").strip()[:120])
        return None
    total = 0
    for row in rows:
        if len(row) != 2 or not all(value.isdigit() for value in row):
            log.warning("Immich: partial ML queue read, leaving it alone: %s",
                        (p.stdout or "").strip()[:120])
            return None
        total += int(row[0]) + int(row[1])
    return total


def immich_transcode():
    """Immich's own ffmpeg settings, read from its Postgres system config."""
    if not IMMICH:
        return {}
    p = ssh_script(IMMICH_HOST, IMMICH_CFG_SCRIPT % IMMICH_PG_CONTAINER, timeout=8)
    try:
        return json.loads(p.stdout).get("ffmpeg", {})
    except (ValueError, TypeError, AttributeError):
        log.warning("Immich: could not read its ffmpeg settings: %s",
                    (p.stdout or p.stderr).strip()[:200])
        return {"error": "could not read Immich's settings"}


def jellyfin_accel():
    if not JELLYFIN:
        return "unconfigured"
    p = ssh(JELLYFIN_HOST, f"sed -n 's:.*<HardwareAccelerationType>\\([^<]*\\).*:\\1:p' "
                           f"{shlex.quote(JELLYFIN_XML)}", timeout=8)
    return p.stdout.strip() or "unknown"


def jellyfin_state():
    """Whether the container is up, read the way Immich's state is."""
    if not JELLYFIN:
        return "unconfigured"
    p = ssh(JELLYFIN_HOST, f"docker inspect -f '{{{{.State.Status}}}}' {JELLYFIN_CONTAINER}")
    return p.stdout.strip() or "unknown"


def jellyfin_set_accel(accel):
    forget_reading("jellyfin_accel")
    if accel not in JELLYFIN_ACCEL_TYPES:
        raise HTTPException(400, "accel must be one of " + ", ".join(JELLYFIN_ACCEL_TYPES))
    if not JELLYFIN:
        return {"accel": accel, "skipped": "Jellyfin is not configured"}
    script = (
        "set -e\n"
        f"F={shlex.quote(JELLYFIN_XML)}\n"
        # Whatever happens, the container comes back up: a failed edit must not
        # leave Jellyfin stopped. A killed SSH ends the remote shell too, and
        # that is the case EXIT alone does not cover.
        f"trap 'docker start {JELLYFIN_CONTAINER} >/dev/null 2>&1 || true' EXIT INT TERM HUP\n"
        f"docker stop {JELLYFIN_CONTAINER} >/dev/null\n"
        "sed -i 's#<HardwareAccelerationType>[^<]*</HardwareAccelerationType>"
        f"#<HardwareAccelerationType>{accel}</HardwareAccelerationType>#' \"$F\"\n"
        # sed exits 0 even when it changed nothing: without this the panel would
        # report an accelerator Jellyfin never got.
        f"grep -q '<HardwareAccelerationType>{accel}</HardwareAccelerationType>' \"$F\"\n"
        # The EXIT trap starts it best-effort; this one decides the answer.
        f"docker start {JELLYFIN_CONTAINER} >/dev/null\n"
    )
    try:
        p = ssh_script(JELLYFIN_HOST, script)
        if p.returncode != 0:
            raise ssh_failure(p, "could not change Jellyfin's accelerator")
        return {"accel": accel}
    finally:
        # A poll during the restart could cache the accelerator that is being
        # replaced; the answer has to be read after the action, not before.
        forget_reading("jellyfin_accel")


def jellyfin_ensure_accel(accel):
    if not JELLYFIN:
        return {"accel": accel, "skipped": "Jellyfin is not configured"}
    if jellyfin_accel() == accel:
        # The file is already right, but the container may not be: an edit that
        # failed after `docker stop` leaves it down, and answering "already"
        # there reports a Jellyfin that serves nothing.
        if jellyfin_state() == "running":
            return {"accel": accel, "already": True}
        p = ssh(JELLYFIN_HOST, f"docker start {JELLYFIN_CONTAINER}")
        if p.returncode != 0:
            raise ssh_failure(p, "Jellyfin was not running and did not start")
        return {"accel": accel, "already": True, "started": True}
    return jellyfin_set_accel(accel)


def jellyfin_release_gpu():
    """Move Jellyfin off the card, remembering the device it had before."""
    current = jellyfin_accel()
    # Remembered only when it is not already the fallback: a second release
    # would otherwise store the fallback as "the device it had before".
    if current in JELLYFIN_ACCEL_TYPES and current not in ("none", JELLYFIN_FALLBACK):
        state["jellyfin_before_llm"] = current
    return jellyfin_ensure_accel(JELLYFIN_FALLBACK)


def jellyfin_reclaim_gpu():
    """Undo jellyfin_release_gpu() once llama.cpp gives the card back."""
    accel = state.get("jellyfin_before_llm") or JELLYFIN_ACCEL_GPU
    state["jellyfin_before_llm"] = None
    return jellyfin_ensure_accel(accel)


def auto_snapshot():
    return {
        "enabled": state["enabled"],
        "llama_idle_min": state["llama_idle_min"],
        "ml_idle_min": state["ml_idle_min"],
        "comfy_idle_min": state["comfy_idle_min"],
        "last_action": state.get("last_action"),
        "last_action_at": state.get("last_action_at"),
        "idle_seconds": int(time.time() - last_busy),
        "llm_blocked": llm_blocked,
        # The loop's own health: without it "Auto: on" and "the tick died an
        # hour ago" rendered exactly the same.
        "last_tick_at": AUTO_TICK["at"] or None,
        "last_tick_age": int(time.time() - AUTO_TICK["at"]) if AUTO_TICK["at"] else None,
        "last_tick_error": AUTO_TICK["error"],
        "tick_failures": AUTO_TICK["failures"],
        "power_limits_unapplied": dict(state.get("power_limits_unapplied") or {}),
        "recent_actions": list(state.get("actions") or [])[-10:],
        "mode_busy": bool(MODE_STATE["busy"]),
    }


def record_action(text):
    log.info("action: %s", text)
    at = time.strftime("%Y-%m-%d %H:%M:%S")
    with STATE_LOCK:
        state["last_action"] = text
        state["last_action_at"] = at
        # Bounded, and on disk: the container log rotates, and the whole point
        # of an audit line is that it is still there tomorrow.
        history = list(state.get("actions") or [])
        history.append({"at": at, "ts": time.time(), "text": text})
        state["actions"] = history[-ACTION_HISTORY:]
    save_state()


def card_key(card):
    """Which card this is, in a way the vendor does not change.

    NVIDIA has UUIDs and they are the best identity there is, but they come
    from the driver: a card the driver stopped seeing loses its UUID too, and
    keying on it would read as a removal plus an arrival. The PCI address is on
    the bus and is what the absence of a card looks like, so it is the fallback
    that makes those two cases the same card. AMD and Intel are keyed on it
    directly.
    """
    uuid = str(card.get("uuid") or "").strip()
    if card.get("vendor") in (None, "nvidia") and uuid.startswith(("GPU-", "MIG-")):
        return uuid
    pci = str(card.get("pci") or "").strip()
    if pci and pci != "N/A":
        return pci
    if uuid and uuid != "N/A":
        return uuid
    return "?"


def _short(key):
    """The part of an identity that tells two identical cards apart.

    A PCI UUID is `GPU-<serial>-<more>`, but a MIG device is `MIG-<parent>-...`
    and the serial is not always the same length: cut at the dash instead of at
    a fixed offset, which used to leave `bbbb-222` in a message. A PCI address
    is already short and is printed whole.
    """
    text = str(key)
    if text.startswith(("GPU-", "MIG-")):
        parts = text.split("-")
        return (parts[1] if len(parts) > 1 else text)[:12] or text
    return text[:12]


def _meta(key, value):
    """What is known about a card: dicts now, plain names in older state files."""
    if isinstance(value, dict):
        uuid = value.get("uuid") or (key if str(key).startswith(("GPU-", "MIG-")) else "")
        return {"name": value.get("name") or "GPU", "pci": value.get("pci") or "",
                "uuid": uuid, "vendor": value.get("vendor") or ""}
    uuid = key if str(key).startswith(("GPU-", "MIG-")) else ""
    return {"name": value or "GPU", "pci": "", "uuid": uuid, "vendor": ""}


def gpu_evidence():
    """Kernel lines that explain a card that just changed.

    `Xid 79` is a card that fell off the bus, an `amdgpu` ring reset is a driver
    that gave up, and `pcieport` AER lines are the link: the panel cannot fix
    any of it, but it cannot call them the same thing either. One SSH, and only
    when something actually changed, and never two of them at once. `None` means
    another caller is already asking: its lines are the same and its write is
    the one that carries them, so this one must not record an empty event.
    """
    if not GPU_EVIDENCE:
        return []
    if not EVIDENCE_GATE.acquire(False):
        # A queue of 20-second SSH calls on a dying host is worse than one event
        # without kernel lines, but overwriting the caller that has them is worse
        # still.
        return None
    try:
        p = ssh(
            GPU_HOST,
            "journalctl -k --since '-10 min' -o short-iso --no-pager 2>/dev/null "
            "| grep -Ei 'NVRM|Xid|AER|pcieport|amdgpu.*(error|reset|ring)' | tail -20",
            timeout=20,
        )
        return [line.strip() for line in (p.stdout or "").splitlines() if line.strip()][-20:]
    finally:
        EVIDENCE_GATE.release()


def card_changes(gpus, keys):
    """What differs from the last observation, read against the state as it is.

    Read once, before the SSH: `gpus_seq` says whether the state moved while
    that call ran, and when it did the reading is thrown away instead of
    written over a newer one.
    """
    known = state.get("gpus_known") or []
    blind_now = sorted(card_key(card) for card in gpus if card.get("driver_visible") is False)
    blind_before = sorted(state.get("gpus_blind") or [])
    # `driver_visible is None` means "the driver's view is unknown", not "the
    # card is back": a probe whose `nvidia-smi` timed out only sees the bus.
    # Treating that as recovery dropped every blind key, wrote a false "GPU
    # visible again" event and fed the flapping counter, so an unknown card
    # keeps whatever the state already knew about it.
    unknown = {card_key(card) for card in gpus if card.get("driver_visible") is None}
    blind_now = sorted(set(blind_now) | {key for key in blind_before if key in unknown})
    return {
        "added": [card for card in gpus if card_key(card) not in known],
        "removed": [key for key in known if key not in keys],
        "blind_now": blind_now,
        "went_blind": [key for key in blind_now if key not in blind_before],
        "came_back": [key for key in blind_before if key not in blind_now and key in keys],
    }


def track_gpus(gpus):
    """Remember the card set, and record the moment it changes.

    Two card views matter and they fail differently: a card that is not on the
    bus is gone from /sys/class/drm as well (hardware, power, riser), while a
    card the driver stopped seeing is still there with its PCI address (`Xid
    79`, a crashed nvidia module). The event says which one happened, when, and
    with the kernel lines that go with it.

    The first observation after a fresh state file is the baseline, not news.
    The read-decide-write runs under STATE_LOCK: `/api/status` and the
    20-second tick both call this, and two of them reading `gpus_known` at
    once recorded the same change twice. The kernel evidence is the exception:
    that SSH is a 20 s timeout, and a card going and coming back must not hold
    `save_state()` — and with it every endpoint that takes the lock — for it.
    Taking the SSH outside the lock means the state can move while it runs, so
    the deferred write only happens if `gpus_seq` still says nobody else did.
    """
    keys = [card_key(card) for card in gpus]
    meta = {
        card_key(card): {
            "name": card.get("name") or "GPU",
            "pci": card.get("pci") or "",
            "uuid": str(card.get("uuid") or ""),
            "vendor": card.get("vendor") or "",
        }
        for card in gpus
    }
    aers = {card_key(card): card.get("aer") for card in gpus if card.get("aer")}

    with STATE_LOCK:
        if aers:
            state["gpus_aer"] = {**(state.get("gpus_aer") or {}), **aers}

        if state.get("gpus_known") is None:
            state["gpus_known"] = keys
            state["gpus_names"] = meta
            state["gpus_down"] = {}
            state["gpus_blind"] = sorted(k for k, v in zip(keys, gpus, strict=True) if v.get("driver_visible") is False)
            state["gpus_seq"] = int(state.get("gpus_seq") or 0) + 1
            save_state()
            return

        changes = card_changes(gpus, keys)
        if not any(changes[key] for key in ("added", "removed", "went_blind", "came_back")):
            # Same cards, maybe reported in another order: not a change.
            return
        # The card set this call is working from. A 20-second SSH is a long
        # time for the 20-second tick and `/api/status` both to be in here.
        seq = state.get("gpus_seq") or 0

    evidence = gpu_evidence()
    if evidence is None:
        # Another caller is holding the kernel query for this same change: it
        # writes the event, with the `Xid` lines that make it diagnosable.
        return

    with STATE_LOCK:
        if (state.get("gpus_seq") or 0) != seq:
            # Another caller recorded a newer card set while the SSH ran, and
            # this one's view is older than the state: writing it would report
            # a card that came back as lost, forget the new one, and feed the
            # flapping count with events that never happened.
            return
        added, removed = changes["added"], changes["removed"]
        went_blind, came_back = changes["went_blind"], changes["came_back"]
        # Written here, not before the SSH: it is what "went blind" is measured
        # against.
        state["gpus_blind"] = changes["blind_now"]
        at = time.strftime("%Y-%m-%d %H:%M:%S")
        now = time.time()
        seen = {key: _meta(key, value) for key, value in (state.get("gpus_names") or {}).items()}
        events = []
        down = dict(state.get("gpus_down") or {})
        for key in removed:
            info = seen.get(key) or _meta(key, "GPU")
            previous = down.get(key) or {}
            down[key] = {
                "key": key,
                "uuid": info.get("uuid") or "",
                "pci": info.get("pci") or "",
                "name": info.get("name") or "GPU",
                "vendor": info.get("vendor") or "",
                # `since` survives the event history, so a card that stays gone
                # says for how long instead of only when it was noticed.
                "since": previous.get("since") or at,
                "since_ts": as_number(previous.get("since_ts"), now),
                "lost": int(as_number(previous.get("lost"), 0)) + 1,
                "aer": previous.get("aer") or (state.get("gpus_aer") or {}).get(key),
            }
            events.append({**{k: down[key][k] for k in ("key", "uuid", "pci", "name", "vendor")},
                           "at": at, "ts": now, "kind": "removed", "count": len(keys), "evidence": evidence})
        for card in added:
            key = card_key(card)
            down.pop(key, None)
            events.append({
                "at": at, "ts": now, "kind": "added", "key": key, "uuid": str(card.get("uuid") or ""),
                "pci": card.get("pci") or "", "name": card.get("name") or "GPU",
                "vendor": card.get("vendor") or "", "count": len(keys),
                "evidence": evidence if removed else None,
            })
        for key in went_blind:
            info = meta.get(key) or seen.get(key) or _meta(key, "GPU")
            events.append({"at": at, "ts": now, "kind": "blind", "key": key, "uuid": info.get("uuid") or "",
                           "pci": info.get("pci") or "", "name": info.get("name") or "GPU",
                           "vendor": info.get("vendor") or "", "count": len(keys), "evidence": evidence})
        for key in came_back:
            info = meta.get(key) or seen.get(key) or _meta(key, "GPU")
            down.pop(key, None)
            events.append({"at": at, "ts": now, "kind": "visible", "key": key, "uuid": info.get("uuid") or "",
                           "pci": info.get("pci") or "", "name": info.get("name") or "GPU",
                           "vendor": info.get("vendor") or "", "count": len(keys)})

        def listed(kind):
            return [{"key": e["key"], "uuid": e["uuid"], "name": e["name"], "pci": e["pci"]}
                    for e in events if e["kind"] == kind]

        state["gpus_known"] = keys
        state["gpus_seq"] = int(state.get("gpus_seq") or 0) + 1
        # A card that is gone keeps its name, which is what makes the next
        # "lost" message readable.
        state["gpus_names"] = {**{key: value for key, value in seen.items() if key in keys or key in down}, **meta}
        state["gpus_down"] = down
        state["gpus_events"] = (list(state.get("gpus_events") or []) + events)[-GPU_EVENTS_MAX:]
        state["gpus_last_change"] = {
            "at": at,
            "count": len(keys),
            "added": listed("added"),
            "removed": listed("removed"),
        }

        def label(cards):
            return ", ".join(f"{card['name']} ({_short(card['key'])})" for card in cards)

        parts = []
        if added:
            parts.append(f"{len(added)} new GPU: {label(listed('added'))}")
        if removed:
            parts.append(f"{len(removed)} GPU lost: {label(listed('removed'))}")
        if went_blind:
            parts.append(f"{len(went_blind)} GPU on the bus but not in the driver: {label(listed('blind'))}")
        if came_back:
            # Without this the message ended in ": " when a card only recovered.
            parts.append(f"{len(came_back)} GPU visible again: {label(listed('visible'))}")
        record_action(f"cards changed (now {len(keys)}): {'; '.join(parts)}")


def inventory_view(gpus, probe=None):
    """What the dashboard needs to say whether the card set is complete.

    `missing` is the count the settings promise; `absent` is the same idea with
    the identity and the moment each card went, which is the only version that
    can be acted on. `state` turns the three into one word.
    """
    keys = {card_key(card) for card in gpus}
    now = time.time()
    down = {key: value for key, value in (state.get("gpus_down") or {}).items() if key not in keys}
    absent = []
    for key, info in down.items():
        if not isinstance(info, dict):
            continue
        since_ts = as_number(info.get("since_ts"), now)
        absent.append({
            **info,
            "seconds": int(max(0, now - since_ts)),
            "wanted": bool(GPU_EXPECTED_IDS) and key in GPU_EXPECTED_IDS,
        })
    # A card the settings require and this machine has never shown is not an
    # absence with a timestamp: it is a card that has never been there, and the
    # dashboard has to be able to say exactly that.
    seen = set(state.get("gpus_known") or []) | set((state.get("gpus_names") or {}).keys())
    for wanted in GPU_EXPECTED_IDS:
        if wanted in keys or wanted in down or wanted in seen:
            continue
        absent.append({
            "key": wanted, "uuid": "" if not wanted.startswith(("GPU-", "MIG-")) else wanted,
            "pci": "" if wanted.startswith(("GPU-", "MIG-")) else wanted,
            "name": "not seen", "since": None, "seconds": None, "wanted": True, "lost": 0,
        })
    absent.sort(key=lambda info: info.get("since_ts") or 0)
    # A card that comes and goes is a different problem from a card that is
    # gone, and the history is the only place that remembers the difference.
    drops = {}
    for event in state.get("gpus_events") or []:
        # A hand-edited event is skipped, not allowed to 500 the dashboard.
        if not _usable_event(event):
            continue
        if event.get("kind") in ("removed", "blind") and float(event["ts"]) >= now - 3600:
            drops[event["key"]] = drops.get(event["key"], 0) + 1
    flapping = []
    for key, count in drops.items():
        if count < 3:
            continue
        known = (state.get("gpus_names") or {}).get(key)
        flapping.append({"key": key, "name": _meta(key, known)["name"] if known else "GPU", "lost": count})
    count = len(gpus)
    missing = max(0, GPU_EXPECTED - count) if GPU_EXPECTED else len(absent)
    health = "empty" if count == 0 else ("partial" if (missing or absent or flapping) else "ok")
    return {
        "count": count,
        "expected": GPU_EXPECTED,
        "expected_ids": GPU_EXPECTED_IDS,
        "missing": missing,
        "state": health,
        "present": [
            {
                "key": card_key(card), "uuid": card.get("uuid"), "index": card.get("index"),
                "name": card.get("name"), "pci": card.get("pci"), "vendor": card.get("vendor"),
                "driver": card.get("driver"), "bus_visible": card.get("bus_visible"),
                "driver_visible": card.get("driver_visible"),
                "power_settable": card.get("power_settable"), "aer": card.get("aer"),
            }
            for card in gpus
        ],
        "absent": absent,
        "events": list(state.get("gpus_events") or [])[-10:],
        "flapping": flapping,
        "last_change": state.get("gpus_last_change"),
        # `gpu_status` already reduced the probe to what a client can use.
        "probe": probe if probe is not None else {},
    }


# --- auto switch ---
def observe_cards():
    """Read the cards and keep what does not depend on a mode change.

    The inventory, the idle clock and a pending power limit are observations:
    they must keep happening while `/api/mode` is running, because the tick's
    claim on the consumers is exactly what the lock is for.
    """
    global last_busy
    gpu = gpu_status()
    # Before the switch logic and whatever it decides: the inventory has to be
    # kept even when the auto mode is off.
    track_gpus(gpu["gpus"])
    LAST_CARDS.update({"at": time.time(), "gpus": gpu.get("gpus") or [],
                       "auto": auto_snapshot()})
    # A saved limit the boot restore could not apply is retried here, off the
    # tick's thread, instead of being abandoned for the process lifetime.
    retry_power_limits(gpu)
    if gpu["busy"]:
        last_busy = time.time()
        # Written down at most once a minute: a container restart used to reset
        # the idle timer, so a panel that came back saw "idle since now".
        if last_busy - float(state.get("last_busy") or 0) > 60:
            state["last_busy"] = last_busy
            save_state()
    return gpu


def auto_tick():
    """One tick, holding the same lock as a mode change.

    `/api/mode` runs the same multi-minute SSH transitions. A tick that read
    the cards before the operator clicked could stop what they had just
    brought back, or bring back what they had just stopped. When a mode change
    is in flight the tick keeps observing the cards and leaves the consumers
    alone; the next tick, twenty seconds later, sees the final state.
    """
    if not MODE_LOCK.acquire(blocking=False):
        observe_cards()
        return
    MODE_STATE.update({"busy": True, "since": time.time(),
                       "operation": "auto tick", "mode": None})
    try:
        _auto_tick()
    finally:
        MODE_STATE.update({"busy": False, "since": 0.0, "operation": None, "mode": None})
        MODE_LOCK.release()


def _auto_tick():
    global last_busy, llm_blocked, last_llm_try, idle_hits
    observe_cards()
    if not state["enabled"]:
        return
    idle = time.time() - last_busy

    try:
        models = llama_models()
    except Exception as exc:  # noqa: BLE001 - a failed read is not an observation
        # The router is down or refusing: "no models" would make every branch
        # below act on a card it cannot see (the same rule `/api/status` fixed).
        log.warning("auto: could not read the models: %s", exc)
        return
    # "loading" counts as in use: the router asks for the VRAM before the status
    # reads "loaded", and a 13.6 GB model does not fit next to ComfyUI.
    in_use = [m for m in models if str(m.get("status", "")).lower().startswith("load")]
    loading = [m for m in in_use if str(m.get("status", "")).lower() != "loaded"]

    comfy_now = "unknown"
    with contextlib.suppress(Exception):
        comfy_now = comfy_state()
    # A container's state is three-way: up, known down, or unreadable. Only the
    # middle one frees the card; an unreadable ComfyUI may be holding VRAM.
    comfy_up = comfy_now in ("running", "paused", "restarting")
    comfy_unknown = not comfy_up and comfy_now not in ("exited", "created", "dead", "missing", "unconfigured")
    comfy_quiet = time.time() - note_consumer(CONSUMERS["comfyui"], comfy_up)

    if in_use:
        # llama.cpp has priority over every other consumer of the card.
        done = []
        if llm_blocked:
            # A restart policy (or the operator) can put a consumer back on the
            # card behind the panel. `llm_blocked` records one failed attempt,
            # not a promise that nothing will ever appear again.
            if IMMICH and immich_ml_state() == "running":
                llm_blocked = False
            if JELLYFIN:
                current = jellyfin_accel()
                if current in JELLYFIN_ACCEL_TYPES and current not in ("none", JELLYFIN_FALLBACK):
                    llm_blocked = False
        if comfy_up and comfy_release():
            comfy_up = False
            done.append("ComfyUI stopped")
        if not llm_blocked and time.time() - last_llm_try >= LLM_RETRY_SECONDS:
            last_llm_try = time.time()
            # Immich ML cannot share the card, and Jellyfin keeps transcoding on
            # whatever device the fallback names. Each one is tried on its own:
            # the first failing must not keep the second from moving.
            stuck = []
            if IMMICH:
                try:
                    immich_ml("stop")
                    done.append("Immich ML stopped")
                except HTTPException:
                    stuck.append("Immich ML")
            if JELLYFIN:
                try:
                    jellyfin_release_gpu()
                    done.append(f"Jellyfin on {accel_label(JELLYFIN_FALLBACK)}")
                except HTTPException:
                    stuck.append("Jellyfin")
            # ComfyUI holds the card exactly as hard when it would not stop: a
            # prompt in flight, a container that ignored `stop`.
            if comfy_up:
                stuck.append("ComfyUI")
            if comfy_unknown:
                stuck.append("ComfyUI (state unknown)")
            # Blocked only once the card really is llama.cpp's.
            llm_blocked = not stuck
            if stuck:
                # What did move is part of the record: clearing `done` kept the
                # line from claiming a free card, but also erased a real stop.
                moved = f" (moved: {', '.join(done)})" if done else ""
                record_action(f"LLM in use: {', '.join(stuck)} still on the card, retrying{moved}")
                done.clear()
        # Outside the `llm_blocked` check: a ComfyUI that was stopped on a later
        # tick still happened, and the last-action line is the only record of it.
        if done:
            record_action(f"LLM in use: {', '.join(done)} (card free for llama.cpp)")
        if state["llama_idle_min"] and not loading and idle > state["llama_idle_min"] * 60:
            if card_is_busy():
                # A request landed while this tick was reading: not idle.
                last_busy = time.time()
                idle_hits = 0
            else:
                idle_hits += 1
            if idle_hits >= 2:
                idle_hits = 0
                # A request or a load that landed while this tick was reading
                # resets the clock. `llama_load` writes `last_busy` before it
                # returns, so this catches the model it just loaded.
                unloaded = []
                if time.time() - last_busy > state["llama_idle_min"] * 60:
                    unloaded = llama_unload_all()
                if unloaded and not comfy_up and not comfy_unknown:
                    back = []
                    if IMMICH:
                        try:
                            immich_ml("start")
                            back.append("Immich ML on")
                        except HTTPException as exc:
                            log.warning("Immich ML did not start: %s", exc)
                    if JELLYFIN:
                        try:
                            accel = jellyfin_reclaim_gpu().get("accel")
                            back.append(f"Jellyfin back to {accel_label(accel)}")
                        except HTTPException as exc:
                            log.warning("Jellyfin did not come back: %s", exc)
                    llm_blocked = False
                    names = ", ".join(model_names([{"id": u["model"]} for u in unloaded]))
                    record_action(f"GPU idle {int(idle // 60)} min: unloaded {names}"
                                  f"{('; ' + ', '.join(back)) if back else ''}")
        else:
            idle_hits = 0
    else:
        llm_blocked = False
        last_llm_try = 0.0
        idle_hits = 0
        # An idle ComfyUI hands the card back on its own.
        if comfy_up and state["comfy_idle_min"] and comfy_quiet > state["comfy_idle_min"] * 60:
            if comfy_release(f"ComfyUI idle {int(comfy_quiet // 60)} min: stopped, card free again"):
                comfy_up = False

    if IMMICH and state["ml_idle_min"]:
        ml_up = immich_ml_state() == "running"
        ml_quiet = time.time() - note_consumer(CONSUMERS["immich_ml"], ml_up)
        if ml_up and ml_quiet > state["ml_idle_min"] * 60 and immich_ml_queue_active() == 0:
            try:
                immich_ml("stop")
            except HTTPException as exc:
                log.warning("Immich ML did not stop: %s", exc)
            else:
                record_action(f"Immich ML idle {int(ml_quiet // 60)} min: stopped to free VRAM")
    else:
        # The timer is off: forget the consumer so enabling it starts from now.
        note_consumer(CONSUMERS["immich_ml"], False)


def refresh_slow_readings():
    """Keep the two slow probes warm, so no request pays for them.

    The models folder is a `pct exec` worth over a second and ComfyUI's state is
    another; the dashboard polls every five seconds and both answer the same
    between two of these ticks. Reading them here moves the cost off the request
    path, which is what made one poll in three take 1.5 s.
    """
    if LLAMA_MODELS_DIR:
        with contextlib.suppress(Exception):
            # Not forced: DISK_STATE_TTL keeps the SSH to one per window, and a
            # broken root costs one 8 s attempt per window, not one per tick.
            models_on_disk()
    if COMFY:
        with contextlib.suppress(Exception):
            comfy_state()


async def auto_loop():
    while True:
        try:
            await asyncio.to_thread(auto_tick)
        except Exception as exc:  # noqa: BLE001 - one bad tick must not end the loop
            # Swallowed, this used to leave the auto switch dead with the page
            # still showing "Auto: on". The message is kept for `/api/status`.
            AUTO_TICK["failures"] += 1
            AUTO_TICK["error"] = f"{type(exc).__name__}: {exc}"[:200]
            log.exception("the auto switch tick failed")
        else:
            AUTO_TICK["error"] = None
        finally:
            # Liveness, not success: a loop that keeps failing still updates it.
            AUTO_TICK["at"] = time.time()
        try:
            await asyncio.to_thread(refresh_slow_readings)
        except Exception:  # noqa: BLE001 - a warm-up is best effort
            log.exception("the cached readings could not be refreshed")
        await asyncio.sleep(20)


# --- pages ---
NO_STORE = {"Cache-Control": "no-store"}


@app.get("/login")
def login_page():
    return FileResponse(os.path.join(APP_DIR, "static", "login.html"), headers=NO_STORE)


@app.get("/")
def index(request: Request):
    if not (read_session(request) or has_bearer(request)):
        return RedirectResponse("/login", status_code=303)
    return FileResponse(os.path.join(APP_DIR, "static", "index.html"), headers=NO_STORE)


@app.get("/howto")
def howto(request: Request):
    """The guide: what each mode does and how to use the four consumers."""
    if not (read_session(request) or has_bearer(request)):
        return RedirectResponse("/login?next=/howto", status_code=303)
    return FileResponse(os.path.join(APP_DIR, "static", "howto.html"), headers=NO_STORE)


# Guessing the password from the LAN is slow already (LOGIN_DELAY); this makes
# it stop instead. In memory on purpose: a restart is not a reason to forget.
LOGIN_MAX_FAILURES = number("LOGIN_MAX_FAILURES", 5)
LOGIN_WINDOW = number("LOGIN_WINDOW", 300)
# One bucket per address, and the address can be an IPv6 /128 or a forwarded
# header. Bound the map so a rotating source cannot grow it without limit.
LOGIN_MAX_KEYS = 4096
LOGIN_FAILURES = {}
LOGIN_LOCK = threading.Lock()


def client_key(request):
    """Who a failed login is counted against, through the reverse proxy too.

    Every request that arrives through the proxy comes from one address, so
    counting by the peer alone let five bad passwords lock every browser out
    for the whole window. The proxy appends the address it saw as the *last*
    forwarded entry: anything to its left is the client's own text, and the
    last one cannot be written by the client. Only a configured proxy is
    believed at all: the panel is reachable directly too.
    """
    peer = getattr(getattr(request, "client", None), "host", None) or "unknown"
    if not is_trusted_proxy(request):
        return peer
    hops = [hop.strip() for hop in request.headers.get("x-forwarded-for", "").split(",") if hop.strip()]
    # Right to left, skipping our proxies: the nearest proxy appends the
    # address it saw as the LAST entry, so the first untrusted hop walking
    # backwards is the client. Everything to its left is the client's own text
    # and must never pick the throttle bucket.
    for hop in reversed(hops):
        try:
            ipaddress.ip_address(hop)
        except ValueError:
            return peer
        if not trusting_address(hop):
            return hop
    return peer


def login_throttled(where):
    """True when this caller has used up its failures in the window."""
    if not LOGIN_MAX_FAILURES:
        return False
    now = time.time()
    with LOGIN_LOCK:
        # Pop and reinsert so only a caller with recent failures keeps a
        # bucket: a check from a new address used to add an empty one.
        recent = [when for when in LOGIN_FAILURES.pop(where, []) if now - when < LOGIN_WINDOW]
        if recent:
            LOGIN_FAILURES[where] = recent
        return len(recent) >= LOGIN_MAX_FAILURES


def login_failed(where):
    log.warning("login failed from %s", where)
    if not LOGIN_MAX_FAILURES:
        return
    now = time.time()
    with LOGIN_LOCK:
        LOGIN_FAILURES.setdefault(where, []).append(now)
        if len(LOGIN_FAILURES) <= LOGIN_MAX_KEYS:
            return
        # Expired buckets first; a rotating source that fills the map still
        # loses its oldest entry instead of growing it forever.
        cutoff = now - LOGIN_WINDOW
        for key in [k for k, v in LOGIN_FAILURES.items() if not v or v[-1] < cutoff]:
            LOGIN_FAILURES.pop(key, None)
        while len(LOGIN_FAILURES) > LOGIN_MAX_KEYS:
            LOGIN_FAILURES.pop(next(iter(LOGIN_FAILURES)))


def login(request: Request, body: dict):
    """The login decision, without the delay: the endpoint awaits it."""
    where = client_key(request)
    user = str(body.get("user") or "").strip()
    password = str(body.get("password") or "")
    ok = bool(PANEL_PASSWORD) and same_text(user, PANEL_USER) and same_text(password, PANEL_PASSWORD)
    if not ok:
        # The limit is checked after the password: behind a shared proxy every
        # browser has one address, and five typos used to lock out the correct
        # password too. A throttled caller still cannot guess faster.
        if login_throttled(where):
            raise HTTPException(429, "too many failed logins, try again later",
                                headers={"Retry-After": str(LOGIN_WINDOW)})
        login_failed(where)
        raise HTTPException(401, "wrong user or password")
    with LOGIN_LOCK:
        LOGIN_FAILURES.pop(where, None)
    log.info("login ok: user=%s from %s", user, where)
    response = JSONResponse({"ok": True, "user": user})
    response.set_cookie(
        SESSION_COOKIE,
        make_session(user),
        max_age=SESSION_TTL,
        httponly=True,
        samesite="lax",
        secure=is_https(request),
        path="/",
    )
    return response


@app.post("/api/login")
async def login_endpoint(request: Request, body: dict = Body(...)):
    try:
        return login(request, body)
    except HTTPException as exc:
        if exc.status_code in (401, 429):
            # Awaited, not slept: a sync handler holds a threadpool worker, and
            # bad guesses would queue every SSH probe behind them. The 429 path
            # needs it too: without the wait, a full bucket became an unlimited
            # rate-limit-free oracle for the next guess.
            await asyncio.sleep(LOGIN_DELAY)
        raise


@app.post("/api/logout")
def logout(request: Request):
    # A cross-site logout is not a data loss, but it is a cookie-authenticated
    # write: the same rule as every other one.
    if not has_bearer(request) and request.method == "POST" and not same_origin(request):
        raise HTTPException(403, "cross-origin request rejected")
    payload = session_payload(request)
    if payload.get("n"):
        # Sessions are stateless, so logout has to remember the nonce. Under the
        # lock, like every other writer: two logouts used to drop one nonce and
        # that cookie stayed valid for a week.
        with STATE_LOCK:
            revoked = {n: exp for n, exp in state.get("revoked", {}).items() if int(exp) > time.time()}
            revoked[str(payload["n"])] = int(payload.get("exp") or time.time())
            state["revoked"] = revoked
            save_state()
    response = JSONResponse({"ok": True})
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


@app.get("/api/session")
def session_info(request: Request):
    if has_bearer(request):
        return {"authenticated": True, "user": "token", "mode": "token"}
    user = read_session(request)
    return {"authenticated": bool(user), "user": user or None, "mode": "session" if user else None}


@app.get("/api/health")
def health():
    """Whether the panel can still see the machine, and no SSH to find out.

    `/api/session` only said that uvicorn answered. What matters is whether the
    card host is readable, and the 20-second tick already collects that: this
    reads the last answer back. A probe that never reached the host, or one
    older than HEALTH_PROBE_MAX_AGE, is a 503 — the dashboard would be showing
    readings it can no longer refresh.
    """
    age = time.time() - PROBE_STATE["at"]
    fresh = bool(PROBE_STATE["ok"]) and age < HEALTH_PROBE_MAX_AGE
    # No age in the body: the seconds since the last probe move as soon as the
    # dashboard is open, which is nobody else's business. The reason stays a
    # coarse word ("ssh", "wedged", "empty", "ok") so a monitor can alarm on it
    # without learning the panel's internals.
    return JSONResponse(
        {
            "ok": fresh,
            "probe_ok": bool(PROBE_STATE["ok"]),
            "reason": PROBE_STATE.get("reason") or "none",
            "cards": PROBE_STATE["cards"],
            # The card host is liveness; the router is not. A router restart
            # makes the dashboard stale, and saying so without turning the
            # container unhealthy on every model switch is the honest line.
            "expected": GPU_EXPECTED,
            "router_ok": router_ok,
        },
        status_code=200 if fresh else 503,
    )


# --- api ---
# What the page can say about a probe that failed. The exception itself carries
# the internal URL or the SSH command line, and that belongs in `docker logs`.
PROBE_LABELS = {
    "immich_ml": "Immich ML",
    "immich_ffmpeg": "Immich",
    "jellyfin_accel": "Jellyfin",
    "llama": "the router",
    "comfyui": "ComfyUI",
}


@app.get("/api/status")
def status(_: str = Depends(require_auth)):
    jobs = {
        "immich_ml": lambda: cached_read("immich_ml", 15, immich_ml_state),
        "immich_ffmpeg": lambda: cached_read("immich_ffmpeg", 60, immich_transcode),
        "jellyfin_accel": lambda: cached_read("jellyfin_accel", 15, jellyfin_accel),
        "llama": llama_models,
        "comfyui": comfy_stats,
    }
    if LLAMA_MODELS_DIR:
        jobs["disk"] = models_on_disk
    # Started before the card probe so the two overlap: they used to add up.
    futures = submit_probes(jobs)
    try:
        gpu = gpu_status()
    except Exception:
        # A card host that is down must not leave this poll's consumer probes
        # running on the pool after the request has already failed.
        for future in futures.values():
            future.cancel()
        raise
    out = {"gpu": gpu, "gpus": gpu.pop("gpus"), "auto": auto_snapshot()}
    # One consumer transition at a time, and the page can say which one:
    # mode_gate and the auto tick publish the holder here.
    out["busy"] = {
        "operation": MODE_STATE.get("operation"),
        "mode": MODE_STATE.get("mode"),
        "seconds": int(time.time() - MODE_STATE["since"]) if MODE_STATE["busy"] else 0,
        "power_restore": bool(POWER_RESTORE["running"]),
        "power_retry_in": (max(0, int(POWER_RETRY["next"] - time.time()))
                           if state.get("power_limits_unapplied") else 0),
    }
    # A promise the panel keeps: settings that say "saved" and then do not
    # survive a restart are worse than a visible failure.
    out["state_writable"] = STATE_WRITABLE
    probe = gpu.pop("probe", None)
    # A page load is also an observation: the set is compared here, not only on
    # the 20-second tick, so a card that just came back shows up at once.
    track_gpus(out["gpus"])
    out["inventory"] = inventory_view(out["gpus"], probe)
    # What this deployment has: the dashboard says "not configured" instead of
    # showing a consumer's controls as broken.
    out["configured"] = {
        "immich": IMMICH,
        "jellyfin": JELLYFIN,
        "jellyfin_fallback": JELLYFIN_FALLBACK,
        "jellyfin_accel_gpu": JELLYFIN_ACCEL_GPU,
        "jellyfin_accel_types": [{"value": v, "label": JELLYFIN_ACCEL_LABELS[v]}
                                 for v in JELLYFIN_ACCEL_TYPES],
        "comfyui": COMFY,
        "comfyui_api": COMFY_API,
        "llama_logs": bool(AI_HOST),
        "llama_models_dir": bool(LLAMA_MODELS_DIR),
    }
    probes = collect_probes(futures)
    # Popped before the loop: the answers land under their own name (`llama`),
    # and this one is crossed with the router's before it is published.
    disk = probes.pop("disk", [])
    for key, value in probes.items():
        # Each answer is kept, including the ones that are exceptions: a probe
        # that failed is a reading too, and it is not worth a 500.
        if isinstance(value, Exception):
            PROBE_FAILURES[key] = PROBE_FAILURES.get(key, 0) + 1
            # Once per failure, not once per 5 s poll: the log is the only
            # record of the actions, and this used to rotate it away in days.
            if not PROBE_FAILING.get(key):
                log.warning("%s probe failed: %s", key, value)
                PROBE_FAILING[key] = True
            out[key] = {"error": f"{PROBE_LABELS.get(key, key)} did not answer"}
        else:
            if PROBE_FAILING.pop(key, None):
                log.info("%s probe answers again", key)
            out[key] = value

    models = out.get("llama")
    if isinstance(models, dict):
        out["llama_counts"] = {"error": models.get("error")}
    else:
        # Counts cover every model, not only the listed ones.
        out["llama"] = listed_models(models)
        # `loading` is reported apart, not folded into `loaded`: the router is
        # already holding the VRAM, so the page must count it as in use.
        loading = [model for model in models
                   if str(model["status"]).lower().startswith("load") and model["status"] != "loaded"]
        out["llama_counts"] = {
            "total": len(models),
            "loaded": sum(1 for model in models if model["status"] == "loaded"),
            "loading": len(loading),
        }
        hidden = len(models) - len(out["llama"])
        if hidden:
            out["llama_counts"]["hidden"] = hidden
    if isinstance(disk, Exception):
        out["disk_models"] = {"error": str(disk)}
        out["disk_counts"] = {"total": 0, "hidden": 0, "served": 0, "partial": False}
    else:
        view = disk_models_view(disk, models if isinstance(models, list) else [])
        visible = [model for model in view if not model.get("hidden")]
        out["disk_models"] = visible
        # Detection is not the display filter: a model hidden by
        # LLAMA_PUBLIC_MODELS is counted, so the page can say "N more".
        out["disk_counts"] = {
            "total": len(view),
            "hidden": len(view) - len(visible),
            "served": sum(1 for model in visible if model["served"]),
            "partial": bool(DISK_STATE.get("partial")),
        }
    out["models_dir"] = LLAMA_MODELS_DIR
    comfyui = out.get("comfyui")
    if not isinstance(comfyui, dict):
        out["comfyui"] = {"state": "unknown", "error": "unexpected answer"}
    elif "error" in comfyui and "state" not in comfyui:
        out["comfyui"] = {"state": "unknown", **comfyui}
    out["comfyui"]["url"] = COMFY_UI_URL
    # The scrape path reads this and never probes: Prometheus must not add an
    # SSH round trip to a host the dashboard already asks every five seconds.
    global LAST_STATUS
    LAST_STATUS = out
    return out


# --- metrics ---------------------------------------------------------------
# Hand-rendered text exposition: the whole point of this panel is to add no
# service, and a scrape must never cost an SSH round trip.
def _label(value):
    """A Prometheus label value: the three characters the format escapes."""
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _reading(value):
    """A card reading as a float, or None when the card reported no number."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


GPU_METRICS = (
    ("gpu_panel_gpu_utilization_ratio", "GPU utilization, 0 to 1.", "util", 0.01),
    ("gpu_panel_gpu_memory_used_bytes", "VRAM in use, in bytes.", "mem_used", 1048576.0),
    ("gpu_panel_gpu_memory_total_bytes", "VRAM total, in bytes.", "mem_total", 1048576.0),
    ("gpu_panel_gpu_temperature_celsius", "GPU temperature, in Celsius.", "temp", 1.0),
    ("gpu_panel_gpu_power_draw_watts", "GPU power draw, in watts.", "power_draw", 1.0),
    ("gpu_panel_gpu_power_limit_watts", "GPU power limit, in watts.", "power_limit", 1.0),
)


def metrics_text():
    """The last answer as Prometheus text: no probe, no SSH, no lock."""
    last = LAST_STATUS or {}
    snapshot = LAST_CARDS or {}
    ok = bool(PROBE_STATE["ok"])
    auto = last.get("auto") or snapshot.get("auto") or {}
    lines = [
        "# HELP gpu_panel_up 1 while the panel is serving.",
        "# TYPE gpu_panel_up gauge",
        "gpu_panel_up 1",
        "# HELP gpu_panel_probe_up 1 when the last card probe reached the host.",
        "# TYPE gpu_panel_probe_up gauge",
        f'gpu_panel_probe_up{{reason="{_label(PROBE_STATE.get("reason") or "none")}"}} {1 if ok else 0}',
        "# HELP gpu_panel_probe_last_success_timestamp_seconds Unix time of the last successful probe.",
        "# TYPE gpu_panel_probe_last_success_timestamp_seconds gauge",
        f"gpu_panel_probe_last_success_timestamp_seconds {PROBE_STATE['at'] if ok else 0}",
        "# HELP gpu_panel_cards Cards the last successful probe returned.",
        "# TYPE gpu_panel_cards gauge",
        f"gpu_panel_cards {int(PROBE_STATE['cards'] or 0)}",
        "# HELP gpu_panel_state_writable 1 when the state file can be written.",
        "# TYPE gpu_panel_state_writable gauge",
        f"gpu_panel_state_writable {1 if STATE_WRITABLE else 0}",
        "# HELP gpu_panel_auto_enabled 1 when the autonomous switch is enabled.",
        "# TYPE gpu_panel_auto_enabled gauge",
        f"gpu_panel_auto_enabled {1 if auto.get('enabled') else 0}",
        "# HELP gpu_panel_auto_last_tick_timestamp_seconds Unix time of the last auto tick.",
        "# TYPE gpu_panel_auto_last_tick_timestamp_seconds gauge",
        f"gpu_panel_auto_last_tick_timestamp_seconds {AUTO_TICK['at']}",
        "# HELP gpu_panel_auto_tick_failures_total Auto ticks that raised.",
        "# TYPE gpu_panel_auto_tick_failures_total counter",
        f"gpu_panel_auto_tick_failures_total {AUTO_TICK['failures']}",
        "# HELP gpu_panel_probe_failures_total Consumer probe answers that raised.",
        "# TYPE gpu_panel_probe_failures_total counter",
    ]
    # A snapshot: status() inserts into the live dict while a scrape runs.
    for key, count in sorted(dict(PROBE_FAILURES).items()):
        lines.append(f'gpu_panel_probe_failures_total{{probe="{_label(key)}"}} {count}')
    lines += ["# HELP gpu_panel_consumer_up 1 when the consumer is using the card.",
              "# TYPE gpu_panel_consumer_up gauge"]
    consumers = {}
    ml = last.get("immich_ml")
    if isinstance(ml, str) and ml:
        consumers["immich_ml"] = 1 if ml == "running" else 0
    comfy = last.get("comfyui")
    if isinstance(comfy, dict) and comfy.get("state") not in (None, "unknown"):
        consumers["comfyui"] = 1 if comfy.get("state") == "running" else 0
    jf = last.get("jellyfin_accel")
    if isinstance(jf, str) and jf and jf != "unknown":
        consumers["jellyfin"] = 1 if jf not in ("none", "unconfigured", JELLYFIN_FALLBACK) else 0
    for key, value in consumers.items():
        lines.append(f'gpu_panel_consumer_up{{consumer="{_label(key)}"}} {value}')
    # A failed probe must not leave the last good readings looking current.
    gpus = (last.get("gpus") or snapshot.get("gpus") or []) if ok else []
    for name, help_text, field, scale in GPU_METRICS:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} gauge")
        for card in gpus if isinstance(gpus, list) else []:
            value = _reading(card.get(field))
            if value is None:
                continue
            labels = (f'gpu="{_label(card_key(card))}",vendor="{_label(card.get("vendor") or "unknown")}",'
                      f'index="{_label(card.get("index") or "")}"')
            lines.append(f"{name}{{{labels}}} {value * scale:.6g}")
    return "\n".join(lines) + "\n"


@app.get("/metrics")
def metrics(request: Request):
    """Prometheus exposition, for the bearer token only: no browser session.

    Scrapers send the token; a browser that happens to be logged in does not
    get the card inventory from a URL that ends up in proxy logs.
    """
    if not has_bearer(request):
        raise HTTPException(401, "a bearer token is required")
    return PlainTextResponse(metrics_text(), media_type="text/plain; version=0.0.4; charset=utf-8")


def attempt(result, key, action, done, label=None):
    """Run one consumer action, keep its answer, and never claim a skip.

    The mode endpoints used to raise halfway through: ComfyUI stopped, the
    router down, and `last_action` still saying nothing happened. Each action
    now answers for itself and the message says only what ran.
    """
    try:
        result[key] = action()
    except Exception as exc:  # noqa: BLE001 - one consumer failing is not the mode
        result[key] = {"error": str(exc)}
        return False
    if label:
        done.append(label)
    return True


def unload_models(result, done):
    """Unload llama.cpp, and only say so when something was actually unloaded."""
    try:
        unloaded = llama_unload_all()
    except HTTPException as exc:
        # The router answered and refused: the models are still resident.
        result["llama"] = {"error": str(exc.detail)}
        return False
    except Exception as exc:  # noqa: BLE001 - a router that is down is an answer
        result["llama"] = {"error": str(exc), "unreachable": True}
        return False
    result["llama"] = unloaded
    if unloaded:
        done.append("llama.cpp unloaded")
        return True
    return False


def card_freed(result, done):
    """Unload the models and say whether the card is really llama.cpp's to give.

    A router that is down, or one that refused the unload, still holds the VRAM:
    starting ComfyUI or Immich ML on top of it is the OOM the mode exists to
    prevent. Nothing loaded is a different answer — there is nothing to free.
    """
    unloaded = unload_models(result, done)
    answer = result.get("llama")
    if isinstance(answer, dict) and answer.get("error"):
        if not answer.get("unreachable"):
            return False
        # A router that does not answer is not proof of anything, but its child
        # keeps the VRAM: read the card before starting a consumer on top.
        return llama_holding_card() is not True
    return unloaded or answer == []


def failed_keys(result):
    """The consumers that answered with an error, for the action line."""
    return [key for key, value in result.items()
            if isinstance(value, dict) and value.get("error")]


def failed_note(result):
    """What the action line adds about the consumers that did not follow."""
    stuck = failed_keys(result)
    return f" ({', '.join(stuck)} did not follow)" if stuck else ""


@app.post("/api/mode/{mode}")
def set_mode(mode: str, _: str = Depends(require_auth)):
    """One mode change at a time, and never while the tick is deciding.

    Both run the same multi-minute SSH transitions. Without the lock, a tick
    that read the cards before the operator clicked could stop a consumer the
    operator had just brought back (or bring one back that was just stopped).
    """
    with mode_gate(f"mode {mode}", mode):
        return _set_mode(mode)


def _set_mode(mode):
    global llm_blocked
    # Validated before anything is stopped: an unknown mode used to stop ComfyUI
    # and then answer 400.
    if mode not in ("llm", "media", "balanced", "image"):
        raise HTTPException(400, "mode must be llm, media, balanced or image")
    result = {}
    done = []
    # ComfyUI would keep holding the card: stop it before leaving Image mode.
    # A state that cannot be read is not a free card, and `docker stop` on a
    # container that is already down is a no-op.
    if mode in ("llm", "media", "balanced") and COMFY:
        comfy_now = "unknown"
        with contextlib.suppress(Exception):
            comfy_now = comfy_state(force=True)
        if comfy_now not in ("exited", "created", "dead", "missing", "unconfigured"):
            attempt(result, "comfyui", lambda: comfy("stop"), done, "ComfyUI stopped")

    if mode == "llm":
        if IMMICH:
            attempt(result, "immich_ml", lambda: immich_ml("stop"), done, "Immich ML stopped")
        if JELLYFIN:
            attempt(result, "jellyfin", jellyfin_release_gpu, done,
                    f"Jellyfin on {accel_label(JELLYFIN_FALLBACK)}")
        # A consumer that did not move still holds the card: claiming the card is
        # free is how the operator ends up with an OOM instead of an error.
        stuck = failed_keys(result)
        llm_blocked = not stuck
        record_action(f"mode LLM: {', '.join(done) or 'nothing to move'}"
                      + (f" ({', '.join(stuck)} did not follow)" if stuck else " (card free for llama.cpp)"))
    elif mode == "media":
        if not card_freed(result, done):
            record_action("mode Media: the router did not free the card, nothing started")
            return result
        if IMMICH:
            attempt(result, "immich_ml", lambda: immich_ml("start"), done, "Immich ML on")
        if JELLYFIN:
            attempt(result, "jellyfin", lambda: jellyfin_ensure_accel(JELLYFIN_ACCEL_GPU), done,
                    f"Jellyfin on {accel_label(JELLYFIN_ACCEL_GPU)}")
        state["jellyfin_before_llm"] = None
        llm_blocked = False
        record_action(f"mode Media: {', '.join(done) or 'nothing to move'}" + failed_note(result))
    elif mode == "balanced":
        if IMMICH:
            attempt(result, "immich_ml", lambda: immich_ml("start"), done, "Immich ML on")
        if JELLYFIN:
            attempt(result, "jellyfin", lambda: jellyfin_ensure_accel(JELLYFIN_ACCEL_GPU), done,
                    f"Jellyfin on {accel_label(JELLYFIN_ACCEL_GPU)}")
        state["jellyfin_before_llm"] = None
        llm_blocked = False
        record_action(f"mode Shared: {', '.join(done) or 'nothing to move'} (llama.cpp not unloaded)"
                      + failed_note(result))
    else:
        # Image generation needs the whole card: unload llama.cpp, stop the
        # Immich workload and move Jellyfin off (it keeps transcoding).
        if not card_freed(result, done):
            record_action("mode Image: the router did not free the card, nothing started")
            return result
        if IMMICH:
            attempt(result, "immich_ml", lambda: immich_ml("stop"), done, "Immich ML stopped")
        if JELLYFIN:
            attempt(result, "jellyfin", jellyfin_release_gpu, done,
                    f"Jellyfin on {accel_label(JELLYFIN_FALLBACK)}")
        if COMFY:
            attempt(result, "comfyui", lambda: comfy("start"), done,
                    "ComfyUI started with the card to itself")
        llm_blocked = False
        record_action(f"mode Image: {', '.join(done) or 'nothing to move'}" + failed_note(result))
    return result


@app.post("/api/auto")
def set_auto(body: dict = Body(...), _: str = Depends(require_auth)):
    changes = {}
    if "enabled" in body:
        if not isinstance(body["enabled"], bool):
            raise HTTPException(400, "enabled must be true or false")
        changes["enabled"] = body["enabled"]
    for key in ("llama_idle_min", "ml_idle_min", "comfy_idle_min"):
        if key in body:
            try:
                value = int(body[key])
            except (TypeError, ValueError, OverflowError):
                raise HTTPException(400, f"{key} must be a whole number of minutes") from None
            if value < 0 or value > 1440:
                raise HTTPException(400, f"{key} must be 0..1440 minutes")
            changes[key] = value
    # Nothing is applied until every value validated: a 400 leaves the state as
    # it was, and the write is serialized with the tick.
    with STATE_LOCK:
        state.update(changes)
        save_state()
    return auto_snapshot()


def limit_key(card):
    """What a saved limit is filed under: the card, not the slot it sits in.

    `index` is the driver's enumeration order, and it moves when a card is added,
    pulled or re-initialised. The uuid is the same string `nvidia-smi` calls
    identity and `amdgpu` calls `unique_id`; the PCI address stands in for a card
    that reports neither.
    """
    uuid = str(card.get("uuid") or "").strip()
    if uuid and uuid != "N/A":
        return f"uuid:{uuid}"
    pci = str(card.get("pci") or "").strip()
    if pci and pci != "N/A":
        return f"pci:{pci}"
    return f"index:{card.get('index')}"


def card_for_key(key, by_uuid, by_index, by_pci=None):
    """The card a saved limit belongs to, including state files keyed by index."""
    if key.startswith("uuid:"):
        value = key[5:]
        card = by_uuid.get(value)
        # An older AMD file stored the BDF as the uuid when `unique_id` was
        # absent; the same card can still be found through its PCI address.
        if card is None and ":" in value:
            card = (by_pci or {}).get(_bdf(value))
        return card
    if key.startswith("pci:"):
        return (by_pci or {}).get(key[4:])
    if key.startswith("index:"):
        candidates = by_index.get(key[6:])
    else:
        candidates = by_index.get(key)
    if isinstance(candidates, list):
        return candidates[0] if len(candidates) == 1 else None
    return candidates


def _apply_power(planned):
    """Run one command per card. Returns the per-card answer, refusals included."""
    settable = [(card, watts, command) for card, watts, command in planned if command]
    skipped = [card for card, _, command in planned if not command]
    if not settable:
        raise HTTPException(400, "no card on this host exposes a settable power limit")

    results = []
    for card, watts, command in settable:
        p = ssh(GPU_HOST, command)
        entry = {"index": card.get("index"), "vendor": card.get("vendor"),
                 "key": limit_key(card), "ok": p.returncode == 0}
        if p.returncode != 0:
            # The driver's own words carry the card's address and bus: the
            # operator reads them in `docker logs`, the page gets one sentence.
            detail = (p.stderr or p.stdout or "").strip()
            if detail:
                log.warning("power limit: GPU %s refused %s W: %s",
                            card.get("index"), watts, detail[:500])
            entry["error"] = "the driver refused the limit"
        results.append(entry)
    for card in skipped:
        # Not a refusal: a vendor with no power cap is a different answer than
        # a card that was asked and said no.
        results.append({"index": card.get("index"), "vendor": card.get("vendor"),
                        "key": limit_key(card), "skipped": "this vendor exposes no power limit"})
    if not any(entry.get("ok") for entry in results):
        raise HTTPException(502, "no card accepted the limit")
    return results


def restore_power_limits(attempts=20, delay=30):
    """Re-apply the limits this panel last set, once the card host answers.

    The panel starts after the machine, and `nvidia-smi` can be slow on a host
    that has just booted: a probe that answers with no cards, or with cards
    whose saved key is not enumerated yet, is waited out instead of being taken
    as "nothing to do". Returning on that first answer left both cards on the
    250 W they had just booted with, in silence.

    The sleep is outside POWER_LOCK: a host that takes two minutes to come up
    must not keep `POST /api/power` waiting for it.
    """
    with STATE_LOCK:
        pending = list(state.get("power_limits") or {})
    cards = POWER_RESTORE.pop("cards", None)
    try:
        for attempt in range(attempts):
            if not pending:
                return
            if attempt:
                time.sleep(delay)
            try:
                with POWER_LOCK:
                    pending = _restore_power_limits(pending, attempt, attempts, cards)
            except Exception as exc:  # noqa: BLE001 - the dashboard must come up anyway
                log.warning("power limits: %s (attempt %d/%d)", exc, attempt + 1, attempts)
            _mark_power_pending(pending)
            cards = None  # the next attempt reads the cards itself
        if pending:
            log.warning("power limits: %d card(s) not applied in %d attempts: %s",
                        len(pending), attempts, ", ".join(pending))
            _record_power_once(f"power limits: {len(pending)} card(s) not applied")
    finally:
        with RESTORE_LOCK:
            POWER_RESTORE["running"] = False
            if not pending:
                POWER_RETRY.update({"next": 0.0, "tries": 0, "keys": frozenset()})
        POWER_RESTORE.pop("cards", None)


def _record_power_once(text):
    """The same power outcome is one action line per hour, not one per tick."""
    now = time.time()
    if POWER_NOTE["text"] == text and now - POWER_NOTE["at"] < 3600:
        return
    POWER_NOTE.update({"at": now, "text": text})
    record_action(text)


def _start_restore(**kwargs):
    """Start the restore thread, or say it is already running.

    The flag is claimed here, under its lock, before the thread starts: the
    boot thread and the tick used to check and set it in different places, so
    two restores could overlap and clear each other's flag.
    """
    with RESTORE_LOCK:
        if POWER_RESTORE["running"]:
            return False
        POWER_RESTORE["running"] = True
    try:
        threading.Thread(target=restore_power_limits, kwargs=kwargs,
                         name="restore-power", daemon=True).start()
    except Exception:
        with RESTORE_LOCK:
            POWER_RESTORE["running"] = False
        raise
    return True


def _mark_power_pending(pending):
    """Remember, on disk, the limits that still need a card.

    The restore thread gives up after its attempts; without this a limit the
    host refused while the driver was still initialising was lost for the
    process lifetime while the saved value kept saying it applied.
    """
    with STATE_LOCK:
        saved = state.get("power_limits") or {}
        left = {key: saved[key] for key in pending if key in saved}
        if state.get("power_limits_unapplied") == left:
            return
        state["power_limits_unapplied"] = left
    save_state()


def retry_power_limits(gpu):
    """One restore attempt from the tick, never two at once and never blocking.

    Backed off: a key whose card is gone cannot resolve, and retrying it every
    20 s wrote two fsyncs and two action slots each time, wiping the audit ring
    in minutes. After a few tries it stops and leaves the saved value alone
    until the pending set changes.
    """
    with STATE_LOCK:
        pending = dict(state.get("power_limits_unapplied") or {})
        seq = state.get("gpus_seq")
    if not pending:
        POWER_RETRY.update({"next": 0.0, "tries": 0, "keys": frozenset()})
        return
    keys = frozenset(pending)
    if keys != POWER_RETRY["keys"] or seq != POWER_RETRY["seq"]:
        # A different card set (a card came back) or a different pending set is
        # new information: the give-up counter starts again.
        POWER_RETRY.update({"keys": keys, "seq": seq, "tries": 0, "next": 0.0})
    now = time.time()
    if (not gpu.get("gpus") or POWER_RESTORE["running"] or now < POWER_RETRY["next"]):
        return
    if POWER_RETRY["tries"] >= POWER_GIVE_UP:
        # A host that was down for hours must get one more chance, not stay
        # latched until the container is recreated.
        if now - POWER_RETRY["last"] < 1800:
            return
        POWER_RETRY["tries"] = 0
    POWER_RETRY["tries"] += 1
    POWER_RETRY["last"] = now
    POWER_RETRY["next"] = now + POWER_BACKOFF[min(POWER_RETRY["tries"] - 1,
                                                  len(POWER_BACKOFF) - 1)]
    POWER_RESTORE["cards"] = gpu.get("gpus")
    if not _start_restore(attempts=1, delay=0):
        POWER_RESTORE.pop("cards", None)


def _remember_limit_card(key, card):
    """File an old index-keyed limit under the card it was restored on.

    The older state files were keyed by `index`, which moves when a card is
    re-enumerated. Once the value has been matched to a card, the uuid/pci key
    keeps it on that card across a reboot or a slot change.
    """
    new = limit_key(card)
    if new == key:
        return
    with STATE_LOCK:
        limits = state.get("power_limits")
        if isinstance(limits, dict) and key in limits:
            limits[new] = limits.pop(key)
            save_state()


def _restore_power_limits(pending, attempt, attempts, cards=None):
    """One attempt, under POWER_LOCK. Returns the keys that still need a card."""
    # Re-read under the lock: a limit the operator changed, or forgot, while
    # this thread was waiting must not be overwritten with the value it saw at
    # start.
    with STATE_LOCK:
        saved = dict(state.get("power_limits") or {})
    if cards is None:
        # A retry from the tick already has this tick's cards: probing again
        # milliseconds later is a second SSH for the same answer.
        cards = gpu_status()["gpus"]
    if not cards:
        log.info("power limits: the host answers with no cards yet (attempt %d/%d)",
                 attempt + 1, attempts)
        return [key for key in pending if key in saved]

    by_uuid = {card.get("uuid"): card for card in cards if card.get("uuid")}
    by_index = {}
    for card in cards:
        by_index.setdefault(str(card.get("index")), []).append(card)
    by_pci = {_bdf(card.get("pci")): card for card in cards if card.get("pci")}
    # A machine-wide setter has one value for every card it owns; the check has
    # to look at all of them, not only the card named by the saved key.
    shared_cards = {}
    for card in cards:
        if card.get("power_per_card") is False:
            shared_cards.setdefault(card.get("setter"), []).append(card)
    applied, refused, shared, left = [], [], {}, []
    for key in pending:
        if key not in saved:
            continue
        raw_watts = saved[key]
        watts = as_number(raw_watts, None)
        if watts is None:
            log.warning("power limits: %s holds %r, not a number", key, raw_watts)
            left.append(key)
            continue
        # The tools take whole watts; a stored 150.0 must not become "150.0".
        watts = int(watts)
        card = card_for_key(key, by_uuid, by_index, by_pci)
        if card is None:
            log.info("power limits: nothing on this host matches %s yet (attempt %d/%d)",
                     key, attempt + 1, attempts)
            left.append(key)
            continue
        low = as_number(card.get("power_min"), None)
        high = as_number(card.get("power_max"), None)
        if low is not None and high is not None and not low <= watts <= high:
            log.warning("power limits: %s cannot take %s W (%s-%s)", key, watts, low, high)
            left.append(key)
            continue
        command = power_command(card, watts)
        if not command:
            if as_number(card.get("power_limit"), None) == watts:
                _remember_limit_card(key, card)
            else:
                # The card cannot take a limit: keep it visible as unapplied
                # instead of clearing `power_limits_unapplied` and claiming all
                # saved values are in force.
                left.append(key)
            continue
        if card.get("power_per_card") is False:
            # One value for every card that vendor owns: two saved values for
            # the same tool cannot both be honoured, so the first one wins.
            setter = card.get("setter")
            if setter in shared:
                if shared[setter] != watts:
                    log.warning("power limits: %s is one value for every card, "
                                "keeping %s W", setter, shared[setter])
                _remember_limit_card(key, card)
                continue
            peers = shared_cards.get(setter) or [card]
            if all(as_number(peer.get("power_limit"), None) == watts for peer in peers):
                _remember_limit_card(key, card)
                shared[setter] = watts
                continue
        elif as_number(card.get("power_limit"), None) == watts:
            _remember_limit_card(key, card)
            continue

        p = ssh(GPU_HOST, command)
        if p.returncode == 0:
            _remember_limit_card(key, card)
            if card.get("power_per_card") is False:
                shared[card.get("setter")] = watts
            applied.append(f"GPU {card.get('index')} = {watts} W")
        else:
            refused.append(f"GPU {card.get('index')}")
            # Tried again on the next attempt: a card the driver has not
            # finished initialising refuses for a while, not forever.
            left.append(key)
            log.warning("power limits: GPU %s refused %s W: %s", card.get("index"), watts,
                        (p.stderr or p.stdout or "").strip()[:120])
    if applied:
        log.info("power limits restored: %s", ", ".join(applied))
        record_action("power limits restored: " + ", ".join(applied))
    if refused:
        _record_power_once(f"power limits: {len(refused)} card(s) refused the saved value")
    return left


@app.post("/api/power")
def set_power(body: dict = Body(...), _: str = Depends(require_auth)):
    """One limit for every card, or one limit for one card.

    `{"watts": 175}` drives the dashboard's single slider: the same value for
    every settable card. `{"cards": [{"index": 0, "watts": 150}]}` is the
    advanced control, where each card answers for its own range.
    """
    with POWER_LOCK:
        return _set_power(body)


def _set_power(body):
    cards = gpu_status()["gpus"]
    advanced = body.get("cards")

    if advanced is None:
        try:
            watts = int(body.get("watts"))
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(400, "watts must be an integer") from None
        planned = [(card, watts, power_command(card, watts)) for card in cards]
        # The range is the cards', not a constant, and two cards in one machine
        # can differ: validate against the widest range and then let each card
        # answer for itself, because `nvidia-smi -pl` without `-i` fails as a
        # whole as soon as one of them does not accept the value.
        known = []
        for card, _, command in planned:
            if not command:
                continue
            low = as_number(card.get("power_min"), None)
            high = as_number(card.get("power_max"), None)
            if low is not None and high is not None:
                known.append((low, high))
        if known:
            low, high = min(low for low, _ in known), max(high for _, high in known)
            if not low <= watts <= high:
                raise HTTPException(400, f"watts must be between {int(low)} and {int(high)}")
    else:
        if not isinstance(advanced, list) or not advanced:
            raise HTTPException(400, "cards must be a non-empty list")
        # One command per entry: a list longer than the host has cards is a
        # thousand `nvidia-smi` calls, not a setting.
        if len(advanced) > len(cards):
            raise HTTPException(400, "cards lists more entries than this host has cards")
        by_uuid = {card.get("uuid"): card for card in cards if card.get("uuid")}
        by_pair = {(card.get("vendor"), str(card.get("index"))): card for card in cards}
        by_index = {}
        for card in cards:
            by_index.setdefault(str(card.get("index")), []).append(card)
        planned, seen = [], set()
        for entry in advanced:
            if not isinstance(entry, dict):
                raise HTTPException(400, "every entry of cards must be an object")
            index = entry.get("index")
            uuid = entry.get("uuid")
            vendor = entry.get("vendor")
            if uuid is not None and not isinstance(uuid, str):
                raise HTTPException(400, "cards[].uuid must be a string")
            if vendor is not None and not isinstance(vendor, str):
                raise HTTPException(400, "cards[].vendor must be a string")
            if isinstance(index, dict | list):
                raise HTTPException(400, "cards[].index must be a number or a string")
            card = by_uuid.get(uuid) if uuid else None
            if card is None and vendor:
                card = by_pair.get((vendor, str(index)))
            if card is None and not vendor and not uuid:
                candidates = by_index.get(str(index), [])
                if len(candidates) > 1:
                    raise HTTPException(400, f"GPU {index} is ambiguous on this host: "
                                             f"send vendor or uuid")
                card = candidates[0] if candidates else None
            if card is None:
                raise HTTPException(400, f"this host has no card {index!r}")
            key = limit_key(card)
            if key in seen:
                raise HTTPException(400, f"cards names GPU {index} twice")
            seen.add(key)
            if card.get("power_per_card") is False:
                # One value, every card of that vendor: pretend otherwise and the
                # operator sets GPU 1 and silently moves GPU 0 too.
                raise HTTPException(400, f"GPU {index}: this vendor's tool sets one limit "
                                         "for every card, not one per card")
            try:
                watts = int(entry.get("watts"))
            except (TypeError, ValueError, OverflowError):
                raise HTTPException(400, f"cards[{index}].watts must be an integer") from None
            low = as_number(card.get("power_min"), None)
            high = as_number(card.get("power_max"), None)
            if low is not None and high is not None and not low <= watts <= high:
                raise HTTPException(400, f"GPU {index}: watts must be between {int(low)} and {int(high)}")
            planned.append((card, watts, power_command(card, watts)))

    asked = {limit_key(card): watts for card, watts, command in planned if command}
    results = _apply_power(planned)
    took = {}
    for card, watts, command in planned:
        if not command:
            continue
        if any(entry.get("key") == limit_key(card) and entry.get("ok") for entry in results):
            took[limit_key(card)] = watts
    if took:
        with STATE_LOCK:
            if not isinstance(state.get("power_limits"), dict):
                state["power_limits"] = {}
            for card, _, command in planned:
                if command:
                    # The old files were keyed by index; drop those entries so a
                    # card does not end up with two saved values.
                    state["power_limits"].pop(str(card.get("index")), None)
                    state["power_limits"].pop(f"index:{card.get('index')}", None)
            state["power_limits"].update(took)

    refused = [entry["index"] for entry in results if entry.get("ok") is False]
    if advanced is None:
        summary = f"power limit = {asked[results[0]['key']]} W"
    else:
        applied = ", ".join(f"GPU {e['index']} = {asked[e['key']]} W" for e in results
                            if e.get("ok") and e["key"] in asked)
        summary = f"power limits: {applied or 'none accepted'}"
    if refused:
        summary += f" ({len(refused)} card(s) refused: {', '.join(str(i) for i in refused)})"
    record_action(summary)

    out = {"ok": not refused, "cards": results}
    if advanced is None:
        out["watts"] = asked[results[0]["key"]]
    return out


@app.post("/api/power/factory")
def power_factory(_: str = Depends(require_auth)):
    """Put every settable card back on the limit it shipped with.

    `power.default_limit` is the manufacturer's own value (250 W on a P100), not
    the lower cap a host may boot with. The saved limits are forgotten in the
    same breath, so the next start does not undo it.
    """
    with POWER_LOCK:
        return _power_factory()


def _power_factory():
    cards = gpu_status()["gpus"]
    planned, skipped, shared = [], [], set()
    for card in cards:
        watts = as_number(card.get("power_default"), None)
        command = power_command(card, watts) if watts is not None else None
        if watts is None or not command:
            skipped.append(card.get("index"))
            continue
        if card.get("power_per_card") is False:
            setter = card.get("setter")
            if setter in shared:
                skipped.append(card.get("index"))
                continue
            shared.add(setter)
        planned.append((card, int(watts), power_command(card, int(watts))))
    if not planned:
        raise HTTPException(400, "no card on this host reports a factory power limit")

    results = _apply_power(planned)
    moved = {limit_key(card) for card, _, _ in planned
             if any(entry.get("key") == limit_key(card) and entry.get("ok") for entry in results)}
    with STATE_LOCK:
        limits = state.get("power_limits")
        if not isinstance(limits, dict):
            limits = state["power_limits"] = {}
        shared_setters = {
            card.get("setter") for card, _, _ in planned
            if card.get("power_per_card") is False
            and any(entry.get("key") == limit_key(card) and entry.get("ok") for entry in results)
        }
        for card in cards:
            # A machine-wide command moved every card with its setter; a
            # per-card command only the ones that answered.
            if limit_key(card) not in moved and card.get("setter") not in shared_setters:
                continue
            # A card that refused keeps its saved value: the operator asked for
            # it and the next start is allowed to try again.
            limits.pop(limit_key(card), None)
            limits.pop(str(card.get("index")), None)
            limits.pop(f"index:{card.get('index')}", None)
        save_state()
    rejected = [entry["index"] for entry in results if entry.get("ok") is False]
    summary = "power limits back to factory (" + (
        ", ".join(f"GPU {card['index']} = {watts} W" for card, watts, _ in planned
                  if limit_key(card) in moved) or "none accepted") + ")"
    if rejected:
        summary += f"; refused: {', '.join(str(i) for i in rejected)}"
    record_action(summary)
    return {"ok": not rejected, "cards": results, "skipped": skipped}


@app.post("/api/reset")
def reset_settings(_: str = Depends(require_auth)):
    """Back to the panel's own defaults: timers, auto-switch, no saved limits.

    The cards are left where they are: this forgets the panel's memory, it does
    not drive the hardware.
    """
    global last_busy
    with STATE_LOCK:
        # A reset is not a logout: the nonces of logged-out sessions keep their
        # value, or the reset would hand every revoked cookie back.
        fresh = copy.deepcopy(DEFAULTS)
        fresh["revoked"] = state.get("revoked") or {}
        # The reset writes gpus_known too (back to no baseline): a caller that
        # took its snapshot before it must not write that snapshot afterwards.
        fresh["gpus_seq"] = int(state.get("gpus_seq") or 0) + 1
        # Updated, never emptied: `/api/status` reads the settings without the
        # lock, and an emptied dict is a KeyError for it.
        state.update(fresh)
        for key in [name for name in state if name not in fresh]:
            del state[key]
        save_state()
    last_busy = time.time()
    record_action("settings reset to defaults")
    return auto_snapshot()


def llama_load(model=None):
    """Load a model with one token; the router loads it on demand."""
    models = llama_models()
    if not models:
        raise HTTPException(502, "the router publishes no models")
    ids = [m["id"] for m in models]
    target = model or ids[0]
    if target not in ids:
        raise HTTPException(404, f"the router does not serve {target}")
    if any(m["id"] == target and str(m.get("status", "")).lower().startswith("load") for m in models):
        return {"model": target, "already_loaded": True}
    started = time.time()
    r = llama_request("POST", "/v1/chat/completions", timeout=240,
                      json={"model": target, "messages": [{"role": "user", "content": "preload"}],
                            "max_tokens": 1, "temperature": 0})
    r.raise_for_status()
    global last_busy
    last_busy = time.time()
    state["last_busy"] = last_busy
    save_state()
    return {"model": target, "http": r.status_code, "seconds": round(time.time() - started, 1)}


@app.post("/api/llama/unload")
def llama_unload(_: str = Depends(require_auth)):
    try:
        unloaded = llama_unload_all()
    except HTTPException:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("llama unload: %s", exc)
        raise HTTPException(502, "the router did not answer") from None
    return {"unloaded": model_names([{"id": u["model"]} for u in unloaded])}


@app.post("/api/llama/load")
def llama_load_api(body: dict = Body(default=None), _: str = Depends(require_auth)):
    """Load the first served model, or the one named in the body."""
    try:
        return llama_load((body or {}).get("model"))
    except HTTPException:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("llama load: %s", exc)
        raise HTTPException(502, "the router did not load the model") from None


def require_same_origin(request: Request, actor: str = Depends(require_auth)) -> str:
    """A cookie GET that changes what the panel does is still a write.

    The log tail costs an SSH and a script can point an <img> at it; a bearer
    token is a script's own credential and stays exempt.
    """
    if actor != "token" and not same_origin(request):
        raise HTTPException(403, "cross-origin request rejected")
    return actor


@app.get("/api/llama/logs")
def llama_logs_api(request: Request, lines: int = 200,
                   _: str = Depends(require_same_origin)):
    """Tail of the llama.cpp service log, for debugging a load or a crash."""
    out = llama_log_tail(lines)
    return {
        "unit": LLAMA_LOG_UNIT,
        "host": AI_HOST,
        "ct": AI_CTID or None,
        "count": len(out),
        "lines": out,
    }


@app.post("/api/comfy/{action}")
def comfy_action(action: str, _: str = Depends(require_auth)):
    global llm_blocked
    with mode_gate(f"comfy {action}"):
        out = comfy(action)
        # A consumer the operator put back on the card must be movable again:
        # the priority lock only means "already tried, nothing moved".
        llm_blocked = False
    return out


@app.post("/api/immich/ml/{action}")
def immich_ml_action(action: str, _: str = Depends(require_auth)):
    global llm_blocked
    if action not in ("start", "stop", "restart"):
        raise HTTPException(400, "action must be start, stop or restart")
    with mode_gate(f"immich {action}"):
        out = immich_ml(action)
        llm_blocked = False
    return out


@app.post("/api/jellyfin/accel/{accel}")
def jellyfin_accel_action(accel: str, _: str = Depends(require_auth)):
    global llm_blocked
    with mode_gate(f"jellyfin {accel}"):
        out = jellyfin_set_accel(accel)
        llm_blocked = False
        # An accelerator the operator picked by hand is not a fallback.
        with STATE_LOCK:
            state["jellyfin_before_llm"] = None
            save_state()
    return out
