"""What the panel promises to a deployment that is not this one.

No GPU, no SSH: `app` runs with the required variables and every probe is
replaced by a stub, which is how a setup with two cards, none of the consumers,
or a card that answers `N/A` can be exercised.
"""

import asyncio
import base64
import json
import os
import re
import subprocess
import threading
import time
import types

import pytest
from conftest import load


class Proc:
    """What `subprocess.run` returns, which is what every probe checks."""

    def __init__(self, stdout="", returncode=0, stderr=""):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr


CARD = {
    "index": "0",
    "uuid": "GPU-aaaa-bbbb",
    "name": "Some Card",
    "driver": "1.0",
    "mem_used": "100",
    "mem_total": "16384",
    "util": "0",
    "temp": "40",
    "power_draw": "30",
    "power_limit": "200",
    "power_default": "250",
    "power_min": "100",
    "power_max": "300",
    "clk_sm": "1328",
    "clk_mem": "715",
    "pcie_gen": "3",
    "pcie_width": "16",
    "processes": [],
}


class Reply:
    """What `httpx` returns, as far as the router calls look at it."""

    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self.body = body or {}
        self.is_success = 200 <= status_code < 300

    def json(self):
        return self.body

    def raise_for_status(self):
        if not self.is_success:
            raise RuntimeError(f"HTTP {self.status_code}")


def card(**overrides):
    one = dict(CARD, **overrides)
    one["util_max"] = int(float(one["util"])) if one["util"] not in ("N/A", None) else 0
    one["busy"] = one["util_max"] > 0 or bool(one.get("processes"))
    one["power_limits"] = [one["power_limit"]]
    one["gpus"] = []  # stub_gpu() fills the list; a self-reference is not JSON
    return one


def stub_gpu(panel, *cards):
    """Point the panel at these cards; `/api/status` reads GPU 0 plus the list."""
    single = dict(cards[0])
    single["gpus"] = [dict(c) for c in cards]
    single["util_max"] = max(c["util_max"] for c in cards)
    single["busy"] = any(c["busy"] for c in cards)
    single["power_limits"] = [c["power_limit"] for c in cards]
    panel.gpu_status = lambda: dict(single)


# --- configuration -----------------------------------------------------------
def test_required_variables_name_themselves(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="GPU_HOST"):
        load(monkeypatch, tmp_path, GPU_HOST="")
    with pytest.raises(RuntimeError, match="PANEL_PASSWORD"):
        load(monkeypatch, tmp_path, PANEL_PASSWORD="")
    with pytest.raises(RuntimeError, match="LLAMA_URL"):
        load(monkeypatch, tmp_path, LLAMA_URL="")


def test_old_names_are_aliases(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, GPU_HOST="", PVE_HOST="root@old", FRONTEND_HOST="root@jf")
    assert panel.GPU_HOST == "root@old"
    assert panel.JELLYFIN_HOST == "root@jf"
    assert panel.JELLYFIN is False  # it also needs the config file


def test_ai_host_defaults_to_the_gpu_host(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)
    assert panel.AI_HOST == panel.GPU_HOST
    assert panel.AI_CTID == ""
    assert panel.ai_cmd("docker ps") == "docker ps"


def test_ai_ctid_wraps_the_command(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, AI_CTID="126")
    assert panel.ai_cmd("docker ps") == "pct exec 126 -- docker ps"


def test_bad_numbers_fail_loudly(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="GPU_EXPECTED must be a number"):
        load(monkeypatch, tmp_path, GPU_EXPECTED="two")


# --- a deployment with no consumers -----------------------------------------
def test_minimal_setup_reports_consumers_unconfigured(panel):
    stub_gpu(panel, card())
    status = panel.status("t")

    assert status["configured"] == {
        "immich": False,
        "jellyfin": False,
        "comfyui": False,
        "comfyui_api": False,
        "llama_logs": True,
        "llama_models_dir": False,
        "jellyfin_fallback": "vaapi",
        "jellyfin_accel_gpu": "nvenc",
        "jellyfin_accel_types": [
            {"value": v, "label": panel.JELLYFIN_ACCEL_LABELS[v]}
            for v in panel.JELLYFIN_ACCEL_TYPES
        ],
    }
    assert status["immich_ml"] == "unconfigured"
    assert status["jellyfin_accel"] == "unconfigured"
    assert status["comfyui"]["state"] == "unconfigured"
    assert status["immich_ffmpeg"] == {}
    assert status["inventory"]["count"] == 1
    assert status["inventory"]["expected"] == 0
    assert status["inventory"]["missing"] == 0


def test_modes_take_no_action_that_does_not_exist(panel):
    stub_gpu(panel, card())
    panel.llama_unload_all = lambda: [{"model": "big", "http": 200}]

    for mode in ("llm", "balanced"):
        assert panel.set_mode(mode, "t") == {}
    assert "nothing to move" in panel.state["last_action"]

    panel.set_mode("image", "t")
    assert panel.state["last_action"] == "mode Image: llama.cpp unloaded"


def test_the_consumer_routes_refuse_an_unknown_action(panel):
    for handler in (panel.comfy_action, panel.immich_ml_action):
        with pytest.raises(panel.HTTPException) as exc:
            handler("explode", "t")
        assert exc.value.status_code == 400

    with pytest.raises(panel.HTTPException) as exc:
        panel.jellyfin_accel_action("cuda", "t")
    assert exc.value.status_code == 400


def test_a_consumer_that_is_not_configured_is_skipped(panel):
    assert panel.comfy_action("start", "t") == {"action": "start", "skipped": "ComfyUI is not configured"}
    assert panel.immich_ml_action("start", "t") == {"action": "start", "skipped": "Immich is not configured"}
    assert panel.jellyfin_accel_action("nvenc", "t") == {"accel": "nvenc", "skipped": "Jellyfin is not configured"}


def test_the_power_list_cannot_be_longer_than_the_host(panel):
    stub_gpu(panel, card())

    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"cards": [{"index": 0, "watts": 150}] * 5}, "t")
    assert exc.value.status_code == 400

    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"cards": [{"index": 0, "watts": 150}, {"index": 0, "watts": 200}]}, "t")
    assert exc.value.status_code == 400


def test_a_second_release_does_not_store_the_fallback_as_the_old_device(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, JELLYFIN_HOST="root@jf.test", JELLYFIN_XML="/config.xml")
    monkeypatch.setattr(panel, "jellyfin_accel", lambda: panel.JELLYFIN_FALLBACK)
    monkeypatch.setattr(panel, "jellyfin_ensure_accel", lambda accel: {"accel": accel})

    panel.jellyfin_release_gpu()

    assert panel.state["jellyfin_before_llm"] is None


def test_a_loading_model_is_reported_as_in_use(panel):
    stub_gpu(panel, card())
    panel.llama_models = lambda: [{"id": "big", "status": "loading"}, {"id": "small", "status": "loaded"}]

    counts = panel.status("t")["llama_counts"]

    # Reported apart, and the page counts both as the card being in use.
    assert counts == {"total": 2, "loaded": 1, "loading": 1}


def test_a_failed_probe_answers_with_a_sentence_not_its_address(panel):
    stub_gpu(panel, card())

    def broken():
        raise RuntimeError("Client error '401 Unauthorized' for url 'http://llama.test:8080/v1/models'")

    panel.llama_models = broken

    status = panel.status("t")

    assert status["llama"] == {"error": "the router did not answer"}
    assert "llama.test" not in json.dumps(status["llama"])


def test_a_reset_restores_the_defaults_and_keeps_the_revoked_nonces(panel):
    panel.state["llama_idle_min"] = 7
    panel.state["gpus_known"] = {"uuid:GPU-1": "2026-11-26T00:00:00"}
    panel.state["revoked"] = {"n1": 4102444800}
    seq = panel.state["gpus_seq"]

    panel.reset_settings("t")

    assert panel.state["llama_idle_min"] == panel.DEFAULTS["llama_idle_min"]
    assert panel.state["gpus_known"] is None
    # A reset is not a logout: the revoked nonces survive it.
    assert panel.state["revoked"] == {"n1": 4102444800}
    assert panel.state["gpus_seq"] == seq + 1


def test_a_state_file_with_wrong_types_still_starts(monkeypatch, tmp_path):
    (tmp_path / "auto.json").write_text(json.dumps({
        "last_busy": "yesterday",
        "llama_idle_min": "sixty",
        "comfy_idle_min": "30",
        "enabled": "yes",
        "power_limits": [],
        "gpus_events": {},
        "revoked": {"old": "soon", "live": 4102444800},
    }))
    panel = load(monkeypatch, tmp_path)
    panel.load_state()

    assert panel.state["last_busy"] is None
    assert panel.state["llama_idle_min"] == panel.DEFAULTS["llama_idle_min"]
    assert panel.state["comfy_idle_min"] == 30
    assert panel.state["enabled"] is True
    assert panel.state["power_limits"] == {}
    assert panel.state["gpus_events"] == []
    assert panel.state["revoked"] == {"live": 4102444800}


def test_a_state_file_that_is_not_an_object_is_ignored(monkeypatch, tmp_path):
    (tmp_path / "auto.json").write_text("[1, 2, 3]")
    panel = load(monkeypatch, tmp_path)

    panel.load_state()

    assert panel.state["llama_idle_min"] == panel.DEFAULTS["llama_idle_min"]


def test_an_unload_the_router_refused_is_an_error(panel):
    panel.llama_loaded = lambda: [{"id": "big", "status": "loaded"}, {"id": "small", "status": "loaded"}]
    panel.llama_request = lambda *a, **kw: Reply(500)

    with pytest.raises(panel.HTTPException) as exc:
        panel.llama_unload_all()
    assert exc.value.status_code == 502


def test_a_model_still_loading_is_not_an_empty_card(panel):
    # Live case: status "loading" with 8 GB already allocated. Answering an
    # empty unload made the dashboard print "Models unloaded".
    panel.llama_loaded = lambda: [{"id": "big", "status": "loading"}]
    posted = []
    panel.llama_request = lambda *a, **kw: posted.append(a) or Reply(200)

    with pytest.raises(panel.HTTPException) as exc:
        panel.llama_unload_all()

    assert exc.value.status_code == 409
    assert posted == []  # nothing to POST: the router is still loading it


def test_media_mode_refuses_a_card_whose_model_is_still_loading(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    stub_gpu(panel, card())
    panel.llama_loaded = lambda: [{"id": "big", "status": "loading"}]
    started = []
    monkeypatch.setattr(panel, "immich_ml", lambda action: started.append(action) or {"ok": True})

    out = panel.set_mode("media", "t")

    assert started == []
    assert "still loading" in out["llama"]["error"]


def test_a_router_that_is_down_but_still_holds_the_card_blocks_the_mode(monkeypatch, tmp_path):
    # The child outlives the router: 8 GB on GPU 0 and no /v1/models answer.
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    stub_gpu(panel, card(processes=[{"pid": "42", "name": "llama-server", "mem_mib": 8216}]))
    panel.llama_loaded = lambda: (_ for _ in ()).throw(RuntimeError("connection refused"))
    started = []
    monkeypatch.setattr(panel, "immich_ml", lambda action: started.append(action) or {"ok": True})

    panel.set_mode("media", "t")

    assert started == []


def test_image_mode_does_not_start_comfyui_when_the_router_refuses(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui")
    stub_gpu(panel, card())
    panel.llama_loaded = lambda: [{"id": "big", "status": "loaded"}]
    panel.llama_request = lambda *a, **kw: Reply(404)
    started = []
    monkeypatch.setattr(panel, "comfy", lambda action: started.append(action) or {"action": action, "ok": True})

    out = panel.set_mode("image", "t")

    # The model is still resident: starting ComfyUI is the OOM this mode avoids.
    assert started == []
    assert out["llama"]["error"]
    assert panel.state["last_action"].startswith("mode Image: the router did not free the card")


def test_media_mode_starts_immich_when_the_router_is_down(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    stub_gpu(panel, card())
    panel.llama_loaded = lambda: (_ for _ in ()).throw(RuntimeError("connection refused"))
    started = []
    monkeypatch.setattr(panel, "immich_ml", lambda action: started.append(action) or {"action": action, "ok": True})

    panel.set_mode("media", "t")

    # Nothing answered to unload: the card is not provably taken, and refusing
    # would leave the operator unable to start the consumer from the panel.
    assert started == ["start"]


def test_media_mode_starts_immich_when_nothing_was_loaded(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    stub_gpu(panel, card())
    panel.llama_loaded = lambda: []
    started = []
    monkeypatch.setattr(panel, "immich_ml", lambda action: started.append(action) or {"action": action, "ok": True})

    panel.set_mode("media", "t")

    assert started == ["start"]


def test_a_manual_consumer_action_clears_the_llm_priority_lock(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui", IMMICH_HOST="root@immich.test")
    monkeypatch.setattr(panel, "llm_blocked", True)
    monkeypatch.setattr(panel, "comfy", lambda action: {"action": action, "ok": True})
    monkeypatch.setattr(panel, "immich_ml", lambda action: {"action": action, "ok": True})

    panel.comfy_action("start", "t")
    assert panel.llm_blocked is False

    monkeypatch.setattr(panel, "llm_blocked", True)
    panel.immich_ml_action("start", "t")
    assert panel.llm_blocked is False


def test_auto_switch_leaves_absent_consumers_alone(panel):
    stub_gpu(panel, card(util="90"))
    panel.llama_models = lambda: [{"id": "big", "status": "loading"}]
    calls = []
    panel.run = lambda cmd, timeout=30, **kw: calls.append(cmd) or Proc()

    panel.auto_tick()

    # A busy card with a model loading: nothing to stop, because nothing exists.
    assert calls == []
    assert panel.state["last_action"] is None


def test_a_comfy_only_stop_is_still_recorded(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui",
                 COMFY_URL="http://comfy.test:8188")
    stub_gpu(panel, card(util="90"))
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    # Already in LLM priority: this tick only has ComfyUI left to move.
    monkeypatch.setattr(panel, "llm_blocked", True)
    monkeypatch.setattr(panel, "comfy_state", lambda: "running")
    # A reachable API with an empty queue: the stop is safe.
    monkeypatch.setattr(panel, "comfy_queue_depth", lambda: 0)
    monkeypatch.setattr(panel, "comfy", lambda action: {"action": action, "ok": True})

    panel.auto_tick()

    assert panel.state["last_action"].startswith("LLM in use: ComfyUI stopped")


def test_a_just_started_comfyui_is_not_idle(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui")
    stub_gpu(panel, card(util="0"))
    panel.llama_models = lambda: []
    monkeypatch.setattr(panel, "comfy_state", lambda: "running")
    stopped = []
    monkeypatch.setattr(panel, "comfy_release", lambda why=None: stopped.append(why) or True)
    # The card has been quiet for an hour, but ComfyUI has just been started:
    # the idle timer counts from the start, not from the card's last busy second.
    panel.last_busy = time.time() - 3600

    panel.auto_tick()
    panel.auto_tick()

    assert stopped == []
    assert panel.CONSUMERS["comfyui"]["up"] is True


def test_a_comfyui_that_has_been_up_too_long_is_stopped(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui")
    stub_gpu(panel, card(util="0"))
    panel.llama_models = lambda: []
    monkeypatch.setattr(panel, "comfy_state", lambda: "running")
    stopped = []
    monkeypatch.setattr(panel, "comfy_release", lambda why=None: stopped.append(why) or True)
    panel.last_busy = time.time() - 3600
    panel.CONSUMERS["comfyui"].update({"up": True, "since": time.time() - 3600})

    panel.auto_tick()

    assert stopped and stopped[0].startswith("ComfyUI idle 60 min")


def test_a_just_started_immich_ml_is_not_idle(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    stub_gpu(panel, card(util="0"))
    panel.state["ml_idle_min"] = 5
    panel.llama_models = lambda: []
    monkeypatch.setattr(panel, "immich_ml_state", lambda: "running")
    monkeypatch.setattr(panel, "immich_ml_queue_active", lambda: 0)
    stopped = []
    monkeypatch.setattr(panel, "immich_ml", lambda action: stopped.append(action) or {})
    panel.last_busy = time.time() - 3600

    panel.auto_tick()
    panel.auto_tick()

    assert stopped == []


def test_a_router_that_does_not_answer_is_not_a_card_with_no_models(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui")
    stub_gpu(panel, card(util="0"))
    panel.llama_models = lambda: (_ for _ in ()).throw(RuntimeError("connection refused"))
    monkeypatch.setattr(panel, "comfy_state", lambda: "running")
    stopped = []
    monkeypatch.setattr(panel, "comfy_release", lambda why=None: stopped.append(why) or True)
    panel.state["comfy_idle_min"] = 1
    panel.last_busy = time.time() - 3600
    panel.CONSUMERS["comfyui"].update({"up": True, "since": time.time() - 3600})

    panel.auto_tick()

    # The idle ComfyUI would be stopped on a reading of "no models loaded":
    # one failed request to the router is not that reading.
    assert stopped == []
    assert panel.state["last_action"] is None


def test_a_consumer_that_would_not_move_is_retried(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    stub_gpu(panel, card(util="90"))
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    calls = []

    def stop(action):
        calls.append(action)
        if len(calls) == 1:
            raise panel.HTTPException(400, "docker did not stop it")
        return {"action": action, "ok": True}

    monkeypatch.setattr(panel, "immich_ml", stop)

    panel.auto_tick()
    assert panel.llm_blocked is False
    assert panel.state["last_action"] == "LLM in use: Immich ML still on the card, retrying"

    # Inside the retry window it is not tried again, so a consumer host that is
    # down is not SSH'd every tick.
    panel.auto_tick()
    assert calls == ["stop"]

    panel.last_llm_try = 0
    panel.auto_tick()
    assert calls == ["stop", "stop"]
    assert panel.llm_blocked is True


def test_an_idle_unload_waits_for_a_second_reading(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)
    stub_gpu(panel, card(util="0"))
    panel.state["llama_idle_min"] = 1
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    unloaded = []
    panel.llama_unload_all = lambda: unloaded.append(1) or [{"model": "big", "http": 200}]
    panel.last_busy = time.time() - 3600

    panel.auto_tick()
    assert unloaded == []  # one quiet reading is not an idle card

    panel.auto_tick()
    assert unloaded == [1]


def test_a_request_that_lands_while_the_tick_reads_is_not_idle(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)
    stub_gpu(panel, card(util="0"), card(util="0"))
    panel.state["llama_idle_min"] = 1
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    unloaded = []
    panel.llama_unload_all = lambda: unloaded.append(1) or [{"model": "big", "http": 200}]
    panel.last_busy = time.time() - 3600

    panel.auto_tick()
    # Somebody is using the card now: the second reading has to see it.
    stub_gpu(panel, card(util="55"), card(util="0"))
    panel.auto_tick()

    assert unloaded == []
# --- readings the card does not report --------------------------------------
def test_na_readings_do_not_crash_the_status(panel):
    stub_gpu(panel, card(util="N/A", power_min="N/A", power_max="N/A", power_limit="N/A"))
    status = panel.status("t")
    assert status["gpu"]["util_max"] == 0
    assert status["inventory"]["count"] == 1


def test_na_power_range_is_left_to_nvidia_smi(panel):
    stub_gpu(panel, card(power_min="N/A", power_max="N/A"))
    seen = []

    def fake_ssh(host, command, timeout=30):
        seen.append(command)
        return Proc()

    panel.ssh = fake_ssh
    out = panel.set_power({"watts": 150}, "t")
    assert (out["ok"], out["watts"]) == (True, 150)
    assert seen == ["nvidia-smi -i 0 -pl 150"]


def test_power_limit_is_bounded_by_the_card(panel):
    stub_gpu(panel, card(power_min="100", power_max="300"))
    panel.ssh = lambda host, command, timeout=30: Proc()

    for watts in (99, 301):
        with pytest.raises(panel.HTTPException) as exc:
            panel.set_power({"watts": watts}, "t")
        assert exc.value.status_code == 400
        assert exc.value.detail == "watts must be between 100 and 300"

    assert panel.set_power({"watts": 250}, "t")["ok"] is True


def test_the_dashboard_sends_the_index_as_a_number_and_it_is_accepted(panel):
    # The UI builds its payload from the status JSON, where the index can arrive
    # as a number. Keying the cards by string is what that costs otherwise.
    stub_gpu(panel, card(index="0"))
    panel.ssh = lambda host, command, timeout=30: Proc()

    out = panel.set_power({"cards": [{"index": 0, "watts": 150}]}, "t")

    assert out["ok"] is True


def test_reset_forgets_the_limits_it_was_asked_to_forget(panel):
    stub_gpu(panel, card(index="0"))
    panel.ssh = lambda host, command, timeout=30: Proc()

    panel.set_power({"cards": [{"index": "0", "watts": 150}]}, "t")
    assert panel.state["power_limits"]

    panel.reset_settings("t")

    assert panel.state["power_limits"] == {}


def test_setting_a_limit_does_not_poison_the_defaults(panel):
    # A shallow copy of DEFAULTS would put the value in the defaults themselves,
    # and the reset button would bring it back.
    stub_gpu(panel, card(index="0"))
    panel.ssh = lambda host, command, timeout=30: Proc()

    panel.set_power({"cards": [{"index": "0", "watts": 150}]}, "t")

    assert panel.DEFAULTS["power_limits"] == {}


def test_a_factory_limit_the_card_refuses_is_named_and_not_forgotten(panel):
    stub_gpu(panel, card(index="0", power_default="250.00", power_limit="175.00"),
             card(index="1", uuid="GPU-bbbb", power_default="250.00", power_limit="175.00"))
    def fake_ssh(host, command, timeout=30):
        if "-i 1" in command:
            return Proc(returncode=1, stderr="not supported")
        return Proc()
    panel.ssh = fake_ssh
    panel.state["power_limits"] = {"uuid:GPU-bbbb": 175}

    panel.power_factory("t")

    assert "GPU 0 = 250 W" in panel.state["last_action"]
    assert "refused: 1" in panel.state["last_action"]
    # The card that said no keeps what the operator asked for.
    assert panel.state["power_limits"] == {"uuid:GPU-bbbb": 175}


def test_a_corrupt_saved_limit_is_skipped_not_fatal(panel):
    stub_gpu(panel, card(index="0", power_limit="175.00"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"index:0": "lots", "index:1": 150}

    panel.restore_power_limits(attempts=1, delay=0)

    assert calls == []


def test_comfyui_is_not_stopped_when_its_queue_cannot_be_read(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui", COMFY_URL="http://comfy.test")
    monkeypatch.setattr(panel.httpx, "get", lambda *a, **k: (_ for _ in ()).throw(OSError("timeout")))
    calls = []
    monkeypatch.setattr(panel, "comfy", lambda action: calls.append(action) or {"ok": True})

    assert panel.comfy_queue_depth() is None
    assert panel.comfy_release() is False
    assert calls == []


def test_immich_is_not_stopped_when_the_queues_cannot_be_read(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    monkeypatch.setattr(panel, "ssh_script", lambda host, script, **kw: Proc(returncode=1, stderr="no route"))

    assert panel.immich_ml_queue_active() is None


def test_factory_puts_every_card_on_its_own_default(panel):
    stub_gpu(panel, card(index="0", power_default="250.00", power_limit="175.00"),
             card(index="1", uuid="GPU-bbbb", power_default="250.00", power_limit="150.00"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"0": 175, "1": 150}

    out = panel.power_factory("t")

    assert calls == ["nvidia-smi -i 0 -pl 250", "nvidia-smi -i 1 -pl 250"]
    assert out["ok"] is True
    # Forgotten, or the next start would put the old limits back.
    assert panel.state["power_limits"] == {}


def test_a_card_without_a_factory_limit_is_skipped(panel):
    stub_gpu(panel, card(index="0", power_default="250.00"),
             card(index="1", uuid="GPU-bbbb", power_default="N/A"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()

    out = panel.power_factory("t")

    assert calls == ["nvidia-smi -i 0 -pl 250"]
    assert out["skipped"] == ["1"]


def test_factory_refuses_when_no_card_reports_a_default(panel):
    stub_gpu(panel, card(index="0", power_default="N/A"))
    panel.ssh = lambda host, command, timeout=30: Proc()

    with pytest.raises(panel.HTTPException) as exc:
        panel.power_factory("t")
    assert exc.value.status_code == 400


def test_reset_returns_every_setting_to_its_default(panel):
    panel.state["llama_idle_min"] = 5
    panel.state["enabled"] = False
    panel.state["power_limits"] = {"0": 150}

    out = panel.reset_settings("t")

    assert out["llama_idle_min"] == panel.DEFAULTS["llama_idle_min"]
    assert out["enabled"] == panel.DEFAULTS["enabled"]
    assert panel.state["power_limits"] == {}


def test_reset_leaves_the_defaults_themselves_untouched(panel):
    panel.reset_settings("t")
    panel.state["power_limits"]["0"] = 150
    panel.state["gpus_names"]["0"] = "changed"

    # A shallow copy of DEFAULTS would let a later write poison the defaults.
    assert panel.DEFAULTS["power_limits"] == {}
    assert panel.DEFAULTS["gpus_names"] == {}


def test_an_older_state_keyed_by_index_still_applies(panel):
    # Files written before the uuid change carry the slot as the key.
    stub_gpu(panel, card(index="0", power_limit="175.00"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"0": 150}

    panel.restore_power_limits(attempts=1, delay=0)

    assert calls == ["nvidia-smi -i 0 -pl 150"]


def test_a_limit_follows_the_card_when_the_slots_are_renumbered(panel):
    # The saved key is the uuid: the same card now enumerates as index 1.
    stub_gpu(panel, card(index="1", uuid="GPU-aaaa", power_limit="175.00"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"uuid:GPU-aaaa": 150}

    panel.restore_power_limits(attempts=1, delay=0)

    assert calls == ["nvidia-smi -i 1 -pl 150"]


def test_a_tool_with_one_value_for_the_whole_machine_is_not_offered_per_card(panel):
    stub_gpu(panel, card(index="0", vendor="amd", setter="rocm-smi",
                         power_min="150", power_max="300", power_per_card=False))
    panel.ssh = lambda host, command, timeout=30: Proc()

    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"cards": [{"index": "0", "watts": 200}]}, "t")
    assert exc.value.status_code == 400
    assert "one limit for every card" in exc.value.detail
    # The single-slider path still works: it is one value anyway.
    assert panel.set_power({"watts": 200}, "t")["ok"] is True


def test_restoring_a_machine_wide_limit_runs_it_once(panel):
    stub_gpu(panel, card(index="0", vendor="amd", setter="rocm-smi", power_limit="250",
                         power_min="150", power_max="300", power_per_card=False),
             card(index="1", uuid="GPU-bbbb", vendor="amd", setter="rocm-smi", power_limit="250",
                  power_min="150", power_max="300", power_per_card=False))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"index:0": 200, "index:1": 200}

    panel.restore_power_limits(attempts=1, delay=0)

    assert calls == ["rocm-smi --setpoweroverdrive 200"]


def test_a_limit_that_was_applied_is_remembered(panel):
    stub_gpu(panel, card(index="0"), card(index="1", uuid="GPU-bbbb"))
    panel.ssh = lambda host, command, timeout=30: Proc()

    panel.set_power({"cards": [{"index": "1", "watts": 160}]}, "t")

    # Filed under the card, not the slot it happens to occupy.
    assert panel.state["power_limits"] == {"uuid:GPU-bbbb": 160}


def test_a_refused_limit_is_not_remembered(panel):
    stub_gpu(panel, card(index="0"))
    panel.ssh = lambda host, command, timeout=30: Proc(returncode=1, stderr="not supported")

    with pytest.raises(panel.HTTPException):
        panel.set_power({"cards": [{"index": "0", "watts": 160}]}, "t")

    assert panel.state["power_limits"] == {}


def test_the_saved_limits_are_reapplied_on_start(panel):
    # The card comes up with the boot configuration's value, not the panel's.
    stub_gpu(panel, card(index="0", power_limit="175.00"),
             card(index="1", uuid="GPU-bbbb", power_limit="175.00"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"0": 150, "1": 175}

    panel.restore_power_limits(attempts=1, delay=0)

    # Only the card whose value differs is written, and only with its own value.
    assert calls == ["nvidia-smi -i 0 -pl 150"]


def test_a_saved_limit_the_card_no_longer_takes_is_skipped(panel):
    stub_gpu(panel, card(index="0", power_min="160", power_max="250"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"0": 125, "7": 150}

    panel.restore_power_limits(attempts=1, delay=0)

    assert calls == []


def test_the_restore_waits_for_a_driver_that_is_not_up_yet(panel):
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 2:
            raise panel.HTTPException(503, "not ready")
        return {"gpus": [card(index="0", power_limit="175.00")]}

    panel.gpu_status = flaky
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"0": 150}

    panel.restore_power_limits(attempts=3, delay=0)

    assert len(attempts) == 2
    assert calls == ["nvidia-smi -i 0 -pl 150"]


def test_each_card_can_take_its_own_limit(panel):
    stub_gpu(panel, card(index="0", power_min="100", power_max="250"),
             card(index="1", uuid="GPU-bbbb", power_min="150", power_max="300"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()

    out = panel.set_power({"cards": [{"index": "0", "watts": 150},
                                     {"index": "1", "watts": 250}]}, "t")

    assert calls == ["nvidia-smi -i 0 -pl 150", "nvidia-smi -i 1 -pl 250"]
    assert out["ok"] is True
    assert [c["index"] for c in out["cards"]] == ["0", "1"]


def test_a_per_card_limit_is_bounded_by_that_card(panel):
    stub_gpu(panel, card(index="0", power_min="100", power_max="250"),
             card(index="1", uuid="GPU-bbbb", power_min="150", power_max="300"))
    panel.ssh = lambda host, command, timeout=30: Proc()

    # 120 W is inside card 0's range and below card 1's floor.
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"cards": [{"index": "1", "watts": 120}]}, "t")
    assert exc.value.status_code == 400
    assert exc.value.detail == "GPU 1: watts must be between 150 and 300"

    assert panel.set_power({"cards": [{"index": "0", "watts": 120}]}, "t")["ok"] is True


def test_an_unknown_card_is_an_error_not_a_silent_skip(panel):
    stub_gpu(panel, card(index="0"))
    panel.ssh = lambda host, command, timeout=30: Proc()

    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"cards": [{"index": "9", "watts": 150}]}, "t")
    assert exc.value.status_code == 400
    assert "no card" in exc.value.detail


def test_an_empty_card_list_is_refused(panel):
    stub_gpu(panel, card(index="0"))
    panel.ssh = lambda host, command, timeout=30: Proc()

    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"cards": []}, "t")
    assert exc.value.status_code == 400


def test_power_is_applied_to_every_card(panel):
    stub_gpu(panel, card(index="0"), card(index="1", uuid="GPU-bbbb"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()

    out = panel.set_power({"watts": 250}, "t")

    assert calls == ["nvidia-smi -i 0 -pl 250", "nvidia-smi -i 1 -pl 250"]
    assert out["ok"] is True
    assert [c["index"] for c in out["cards"]] == ["0", "1"]


def test_a_card_that_refuses_the_limit_is_reported(panel, caplog):
    # Two different cards: the second one tops out below what was asked.
    stub_gpu(panel, card(index="0"), card(index="1", uuid="GPU-bbbb", power_max="200"))

    def fake_ssh(host, command, timeout=30):
        if "-i 1" in command:
            return Proc(returncode=1, stderr="Setting power limit for GPU 0000:02:00.0 failed")
        return Proc()

    panel.ssh = fake_ssh
    out = panel.set_power({"watts": 250}, "t")

    assert out["ok"] is False
    assert (out["cards"][0]["index"], out["cards"][0]["ok"]) == ("0", True)
    # One sentence for the page; the driver's own words carry the card's
    # address, so they only go to the log.
    assert out["cards"][1]["error"] == "the driver refused the limit"
    assert "0000:02:00.0" in caplog.text
    assert "1 card(s) refused" in panel.state["last_action"]


def test_no_card_accepting_the_limit_is_a_502(panel):
    stub_gpu(panel, card())
    panel.ssh = lambda host, command, timeout=30: Proc(returncode=1, stderr="not supported")
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"watts": 200}, "t")
    assert exc.value.status_code == 502
    assert exc.value.detail == "no card accepted the limit"


def test_a_value_outside_every_range_is_refused_before_any_command(panel):
    stub_gpu(panel, card(index="0", power_max="200"), card(index="1", uuid="GPU-bbbb", power_max="200"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"watts": 250}, "t")
    assert exc.value.detail == "watts must be between 100 and 200"
    assert calls == []


def test_a_card_without_a_settable_range_still_reports(panel):
    stub_gpu(panel, card(power_min="N/A", power_max="N/A"))
    assert panel.as_number("N/A", None) is None
    assert panel.as_number(" 125.00 ") == 125.0
    assert panel.as_number(None, 7) == 7


# --- timeouts and dead hosts ------------------------------------------------
def test_unreachable_host_is_a_result_not_a_traceback(panel, monkeypatch):
    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired("ssh", 6)

    monkeypatch.setattr(subprocess, "run", boom)
    result = panel.run(["ssh", "root@nowhere", "true"], timeout=6)
    assert result.returncode == 124
    assert "timed out" in result.stderr

    def missing(*args, **kwargs):
        raise FileNotFoundError("ssh")

    monkeypatch.setattr(subprocess, "run", missing)
    assert panel.run(["ssh"]).returncode == 127


# --- talking to the router ---------------------------------------------------
def test_a_trailing_slash_in_the_router_url_is_harmless(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_URL="http://llama.test:8080/")
    seen = []

    class Response:
        status_code = 200

        def json(self):
            return {"data": []}

        def raise_for_status(self):
            return None

    monkeypatch.setattr(panel.httpx, "request", lambda method, url, **kw: seen.append(url) or Response())
    panel.llama_models()
    assert seen == ["http://llama.test:8080/v1/models"]


def test_router_auth_is_optional(panel, monkeypatch):
    seen = []

    class Response:
        status_code = 200

        def json(self):
            return {"data": [{"id": "m", "status": {"value": "loaded"}}]}

        def raise_for_status(self):
            return None

    def fake_request(method, url, **kwargs):
        seen.append((method, url, kwargs.get("headers") or {}))
        return Response()

    monkeypatch.setattr(panel.httpx, "request", fake_request)
    assert panel.llama_models()[0]["id"] == "m"
    assert seen[0][2] == {}  # no key configured, no header

    panel.LLAMA_HEADERS.clear()
    panel.LLAMA_HEADERS.update({"Authorization": "Bearer secret"})
    panel.llama_models()
    assert seen[1][2] == {"Authorization": "Bearer secret"}


def test_the_key_reaches_the_unload_call(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_API_KEY="secret")
    seen = []

    class Response:
        status_code = 200

        def json(self):
            return {"data": [{"id": "big", "status": {"value": "loaded"}}]}

        def raise_for_status(self):
            return None

    def fake_request(method, url, **kwargs):
        seen.append((method, url, kwargs.get("headers") or {}, kwargs.get("json")))
        return Response()

    monkeypatch.setattr(panel.httpx, "request", fake_request)
    assert panel.llama_unload_all() == [{"model": "big", "http": 200}]
    assert seen[-1] == ("POST", "http://llama.test:8080/models/unload",
                        {"Authorization": "Bearer secret"}, {"model": "big"})


def test_the_key_reaches_the_load_call(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_API_KEY="secret")
    seen = []

    class Response:
        status_code = 200

        def json(self):
            return {"data": [{"id": "big", "status": {"value": "unloaded"}}]}

        def raise_for_status(self):
            return None

    def fake_request(method, url, **kwargs):
        seen.append((method, url, kwargs.get("headers") or {}, kwargs.get("json"), kwargs.get("timeout")))
        return Response()

    monkeypatch.setattr(panel.httpx, "request", fake_request)
    out = panel.llama_load()
    assert out["model"] == "big" and out["http"] == 200 and out["seconds"] >= 0
    method, url, headers, body, timeout = seen[-1]
    assert (method, url) == ("POST", "http://llama.test:8080/v1/chat/completions")
    assert headers == {"Authorization": "Bearer secret"}
    assert body["model"] == "big" and body["max_tokens"] == 1
    assert timeout == 240


def test_a_loaded_model_is_not_loaded_twice(panel):
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    posted = []
    panel.llama_request = lambda *a, **kw: posted.append(a)
    assert panel.llama_load() == {"model": "big", "already_loaded": True}
    assert posted == []


def test_an_unknown_model_is_a_404(panel):
    panel.llama_models = lambda: [{"id": "big", "status": "unloaded"}]
    with pytest.raises(panel.HTTPException) as exc:
        panel.llama_load("small")
    assert exc.value.status_code == 404


def test_a_load_counts_as_activity(panel):
    panel.llama_models = lambda: [{"id": "big", "status": "unloaded"}]
    panel.llama_request = lambda *a, **kw: Reply(200)
    before = panel.last_busy
    panel.llama_load()
    assert panel.last_busy >= before
    assert panel.state["last_busy"] == panel.last_busy


def test_a_router_that_is_down_is_a_502_on_load(panel):
    def boom(*a, **kw):
        raise panel.httpx.ConnectError("down")

    panel.llama_load = boom
    with pytest.raises(panel.HTTPException) as exc:
        panel.llama_load_api(None, "t")
    assert exc.value.status_code == 502
    assert "router" in exc.value.detail


def test_a_router_that_is_down_is_a_502_on_unload(panel):
    def boom(*a, **kw):
        raise panel.httpx.ConnectError("down")

    panel.llama_unload_all = boom
    with pytest.raises(panel.HTTPException) as exc:
        panel.llama_unload("t")
    assert exc.value.status_code == 502


def test_set_auto_applies_nothing_when_a_value_is_rejected(panel):
    before = dict(panel.state)
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_auto({"enabled": False, "llama_idle_min": 30, "ml_idle_min": 5000}, "t")
    assert exc.value.status_code == 400
    assert panel.state["enabled"] == before["enabled"]
    assert panel.state["llama_idle_min"] == before["llama_idle_min"]


def test_set_auto_rejects_a_string_flag(panel):
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_auto({"enabled": "false"}, "t")
    assert exc.value.status_code == 400


def test_an_invisible_card_gets_no_power_command(panel):
    assert panel.power_command({"driver_visible": False, "vendor": "nvidia", "index": "0"}, 150) is None
    assert panel.power_command({"driver_visible": True, "vendor": "nvidia", "index": "0"}, 150) == (
        "nvidia-smi -i 0 -pl 150")


def test_jellyfin_starts_the_container_after_the_edit(panel, monkeypatch):
    seen = []
    monkeypatch.setattr(panel, "JELLYFIN", True)
    monkeypatch.setattr(panel, "JELLYFIN_CONTAINER", "jellyfin")
    monkeypatch.setattr(panel, "ssh_script", lambda host, script, timeout=60: seen.append(script) or Proc())
    panel.jellyfin_set_accel("nvenc")
    assert seen and seen[0].rstrip().endswith("docker start jellyfin >/dev/null")
    assert seen[0].count("docker start jellyfin") == 2  # the EXIT trap and the explicit one


def test_a_proxy_error_is_not_a_running_comfyui(panel, monkeypatch):
    monkeypatch.setattr(panel, "COMFY", True)
    monkeypatch.setattr(panel, "COMFY_API", True)
    monkeypatch.setattr(panel, "COMFY_URL", "http://comfy.test")
    monkeypatch.setattr(panel.httpx, "get", lambda *a, **kw: Reply(502))
    monkeypatch.setattr(panel, "ssh", lambda *a, **kw: Proc("exited"))
    # The API answered, but not with ComfyUI: the container is the fallback.
    assert panel.comfy_state(force=True) == "exited"


def test_comfy_stats_with_a_server_error_is_an_error(panel, monkeypatch):
    monkeypatch.setattr(panel, "COMFY_API", True)
    monkeypatch.setattr(panel, "comfy_state", lambda force=False: "running")
    monkeypatch.setattr(panel.httpx, "get", lambda *a, **kw: Reply(500))
    assert "error" in panel.comfy_stats()


def test_factory_limits_forget_every_card_of_a_machine_wide_setter(panel, monkeypatch):
    cards = [{"index": "0", "uuid": "A", "vendor": "amd", "setter": "rocm-smi",
              "power_per_card": False, "power_default": "200", "power_min": "100", "power_max": "250"},
             {"index": "1", "uuid": "B", "vendor": "amd", "setter": "rocm-smi",
              "power_per_card": False, "power_default": "200", "power_min": "100", "power_max": "250"}]
    monkeypatch.setattr(panel, "gpu_status", lambda: {"gpus": cards})
    monkeypatch.setattr(panel, "_apply_power", lambda planned: [
        {"index": "0", "key": panel.limit_key(cards[0]), "ok": True}])
    panel.state["power_limits"] = {panel.limit_key(cards[0]): 200, panel.limit_key(cards[1]): 200}
    panel._power_factory()
    assert panel.limit_key(cards[0]) not in panel.state["power_limits"]
    assert panel.limit_key(cards[1]) not in panel.state["power_limits"]


def test_a_consumer_reading_is_reused_within_its_ttl(panel):
    calls = []
    panel.cached_read("reading", 60, lambda: calls.append(1) or {"a": 1})
    panel.cached_read("reading", 60, lambda: calls.append(1) or {"a": 1})
    assert len(calls) == 1


def test_a_cached_reading_is_a_copy(panel):
    value = panel.cached_read("reading", 60, lambda: {"a": 1})
    value["a"] = 2
    assert panel.cached_read("reading", 60, lambda: {"a": 1}) == {"a": 1}


def test_an_action_forgets_its_cached_reading(panel, monkeypatch):
    monkeypatch.setattr(panel, "IMMICH", True)
    monkeypatch.setattr(panel, "IMMICH_ML_CONTAINER", "immich")
    monkeypatch.setattr(panel, "ssh", lambda *a, **kw: Proc("running"))
    panel.cached_read("immich_ml", 60, lambda: "running")
    panel.immich_ml("start")
    assert "immich_ml" not in panel.READ_CACHE


def test_comfy_stats_asks_for_the_api_once(panel, monkeypatch):
    monkeypatch.setattr(panel, "COMFY_API", True)
    monkeypatch.setattr(panel, "COMFY_URL", "http://comfy.test")
    seen = []

    def fake_get(url, **kw):
        seen.append(url)
        return Reply(200, {"devices": [{"name": "gpu", "vram_free": 0, "vram_total": 0}],
                           "queue_running": [], "queue_pending": [1]})

    monkeypatch.setattr(panel.httpx, "get", fake_get)
    out = panel.comfy_stats()
    assert out["state"] == "running" and out["queue"] == 1
    assert len([url for url in seen if url.endswith("/system_stats")]) == 1


def test_a_machine_with_nvidia_amd_and_intel_cards(panel):
    sections = {
        "tools": {"nvidia-smi": True, "amd-smi": True, "rocm-smi": False, "lspci": True},
        "sysfs": [
            {"bdf": "0000:01:00.0", "drm": "card0", "vendor": "0x10de", "driver": "nvidia",
             "name": "Tesla P100-PCIE-16GB"},
            {"bdf": "0000:03:00.0", "drm": "card1", "vendor": "0x1002", "driver": "amdgpu",
             "name": "Radeon RX 7900 XTX", "unique_id": "AMD-1", "busy": "0", "vram_used": "0",
             "vram_total": "25753026560", "cap": "300000000", "cap_min": "150000000",
             "cap_max": "350000000"},
            {"bdf": "0000:00:02.0", "drm": "card2", "vendor": "0x8086", "driver": "i915",
             "name": "Intel UHD Graphics 770"},
        ],
        "nvinfo": [{"uuid": "GPU-aaa", "bdf": "0000:01:00.0"}],
        "gpu": ["0, GPU-aaa, Tesla P100-PCIE-16GB, 580.1, 0, 16384, 0, 40, 30.0, 250.0, 250.0, 125.0, 250.0, 1328, 715, 3, 16"],
        "procs": [],
        "rc": {"gpu": "0", "procs": "0"},
    }
    cards, errors = panel.build_cards(sections)
    assert errors == []
    assert [c["vendor"] for c in cards] == ["nvidia", "amd", "intel"]
    assert [c["index"] for c in cards] == ["0", "1", "2"]
    assert cards[1]["setter"] == "amd-smi" and cards[1]["uuid"] == "AMD-1"
    assert cards[2]["setter"] is None and cards[2]["power_settable"] is False


def test_the_advanced_power_control_names_the_vendor_when_indices_collide(panel):
    stub_gpu(panel,
             card(index="0", uuid="GPU-a", vendor="nvidia"),
             card(index="0", uuid="AMD-b", vendor="amd", setter="amd-smi",
                  power_min="100", power_max="300"))
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    out = panel.set_power({"cards": [{"index": 0, "vendor": "amd", "watts": 200}]}, "t")
    assert calls == ["amd-smi set -g 0 --power-cap 200"]
    assert out["ok"] is True
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"cards": [{"index": 0, "watts": 200}]}, "t")
    assert exc.value.status_code == 400 and "ambiguous" in exc.value.detail


def test_a_corrupt_state_element_is_dropped(panel):
    clean = panel.clean_state({
        "gpus_events": ["boom"],
        "gpus_known": [{"a": 1}],
        "gpus_down": {"k": "x"},
        "gpus_blind": [1],
        "power_limits": {"0": "not a number"},
    })
    assert clean["gpus_events"] == []
    assert clean["gpus_known"] == []
    assert clean["gpus_down"] == {}
    assert clean["gpus_blind"] == []
    assert clean["power_limits"] == {}


def test_a_corrupt_state_element_does_not_break_the_inventory(panel):
    panel.state["gpus_down"] = {"GPU-x": 5}
    assert panel.inventory_view([])["state"] in ("empty", "ok", "missing", "unexpected", "unknown")


def test_an_unusable_event_is_dropped_instead_of_500ing_the_dashboard(panel):
    # The file is documented as hand-editable: one event without a key or with
    # `ts` as a word used to raise inside inventory_view on every poll.
    clean = panel.clean_state({"gpus_events": [
        {"kind": "removed", "ts": "soon"},
        {"kind": "removed", "key": 7, "ts": 1},
        {"kind": "removed", "key": "GPU-1", "ts": 2},
    ]})
    assert [event["key"] for event in clean["gpus_events"]] == ["GPU-1"]

    panel.state["gpus_events"] = [{"kind": "removed", "ts": "soon"}, {"kind": "blind"}]
    assert panel.inventory_view([])["flapping"] == []


def test_a_hand_edited_since_ts_is_dropped_not_subtracted(panel):
    clean = panel.clean_state({"gpus_down": {
        "GPU-1": {"key": "GPU-1", "since": "yesterday", "since_ts": "yesterday"},
        "GPU-2": {"key": "GPU-2", "since": "now", "since_ts": "12.5"},
    }})
    assert "since_ts" not in clean["gpus_down"]["GPU-1"]
    assert clean["gpus_down"]["GPU-2"]["since_ts"] == 12.5
    # The absence still renders, with the timestamp it could not read as zero.
    panel.state["gpus_down"] = clean["gpus_down"]
    absent = panel.inventory_view([])["absent"]
    assert {item["key"] for item in absent} == {"GPU-1", "GPU-2"}


def test_the_previous_state_is_kept_as_a_backup_and_used_to_recover(panel, tmp_path, monkeypatch):
    target = tmp_path / "auto.json"
    monkeypatch.setattr(panel, "STATE_PATH", str(target))
    panel.state["llama_idle_min"] = 77
    panel.save_state()
    panel.state["llama_idle_min"] = 88
    panel.save_state()  # the backup now holds 77
    assert (tmp_path / "auto.json.bak").exists()

    target.write_text("{not json")
    panel.state["llama_idle_min"] = 5
    panel.load_state()

    assert panel.state["llama_idle_min"] == 77
    assert list(tmp_path.glob("auto.json.corrupt-*")), "the broken file is kept"


def test_a_failed_save_is_visible_and_recovers(panel, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(panel, "STATE_PATH", str(tmp_path / "auto.json"))
    real_replace = panel.os.replace

    def fail(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(panel.os, "replace", fail)
    with caplog.at_level("WARNING"):
        panel.save_state()
        panel.save_state()  # the warning is not repeated on every tick
    assert panel.STATE_WRITABLE is False
    assert panel.STATE_SAVE_FAILURES == 2
    assert sum("could not save" in record.getMessage() for record in caplog.records) == 1

    monkeypatch.setattr(panel.os, "replace", real_replace)
    panel.save_state()
    assert panel.STATE_WRITABLE is True


def test_a_manual_accelerator_is_not_restored_as_a_fallback(panel):
    panel.state["jellyfin_before_llm"] = "amf"
    panel.jellyfin_set_accel = lambda accel: {"accel": accel}
    panel.jellyfin_accel_action("vaapi", "t")
    assert panel.state["jellyfin_before_llm"] is None


def test_two_different_readings_are_not_serialized(panel):
    started = []
    release = threading.Event()

    def slow(name):
        started.append(name)
        release.wait(2)
        return name

    first = threading.Thread(target=lambda: panel.cached_read("a", 60, lambda: slow("a")))
    first.start()
    for _ in range(100):
        if "a" in started:
            break
        time.sleep(0.01)
    second = threading.Thread(target=lambda: panel.cached_read("b", 60, lambda: slow("b")))
    second.start()
    for _ in range(100):
        if "b" in started:
            break
        time.sleep(0.01)
    # With one global lock "b" would wait for "a" to finish.
    assert "b" in started
    release.set()
    first.join(2)
    second.join(2)


def test_the_state_file_is_not_world_readable(panel, tmp_path, monkeypatch):
    target = tmp_path / "auto.json"
    monkeypatch.setattr(panel, "STATE_PATH", str(target))
    panel.save_state()
    assert oct(target.stat().st_mode & 0o777) == "0o600"


def test_a_session_for_another_user_is_rejected(panel):
    body = panel._b64e(json.dumps({"u": "other", "exp": time.time() + 60, "n": "x"}).encode())
    sig = panel._b64e(panel.hmac.new(panel.SESSION_KEY, body.encode(), panel.hashlib.sha256).digest())
    request = type("R", (), {"cookies": {panel.SESSION_COOKIE: body + "." + sig}})()
    assert panel.session_payload(request) == {}


def test_login_failures_are_not_recorded_when_the_limit_is_off(panel, monkeypatch):
    monkeypatch.setattr(panel, "LOGIN_MAX_FAILURES", 0)
    panel.LOGIN_FAILURES.clear()
    panel.login_failed("1.2.3.4")
    assert panel.LOGIN_FAILURES == {}


def test_a_release_without_the_api_leaves_comfyui_alone(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui")
    monkeypatch.setattr(panel, "comfy_state", lambda: "running")
    calls = []
    monkeypatch.setattr(panel, "comfy", lambda action: calls.append(action) or {"ok": True})
    # No COMFY_URL: the queue is unknown, and stopping on unknown kills prompts.
    assert panel.comfy_release("idle") is False
    assert calls == []


def test_comfy_stats_does_not_probe_a_stopped_container(panel, monkeypatch):
    monkeypatch.setattr(panel, "COMFY_API", True)
    monkeypatch.setattr(panel, "COMFY_URL", "http://comfy.test")
    panel.COMFY_STATE.update({"at": time.time(), "value": "exited", "ttl": 15})
    calls = []
    monkeypatch.setattr(panel.httpx, "get", lambda *a, **kw: calls.append(a))
    assert panel.comfy_stats() == {"state": "exited"}
    assert calls == []


# --- the models folder ------------------------------------------------------
def test_the_folder_lists_its_models(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models", AI_CTID="126")
    seen = []

    def fake_ssh(host, command, timeout=30):
        seen.append((host, command))
        return Proc(
            "Qwen3-8B.gguf\t4096\t1700000002.5\n"
            "mmproj-Qwen3-8B-f16.gguf\t931145984\t1700000001\n"
            "spark-4b.gguf\t2048\t1700000000\n"
        )

    panel.ssh = fake_ssh
    models = panel.models_on_disk()

    # Sorted by id, the projector dropped, the fraction in %T@ gone.
    assert models == [
        {"id": "Qwen3-8B", "size": 4096, "mtime": 1700000002},
        {"id": "spark-4b", "size": 2048, "mtime": 1700000000},
    ]
    # One round trip, inside the CT if there is one, and `-L`: a model that is a
    # symlink into the pool must report the size of the file it points at.
    assert len(seen) == 1
    command = seen[0][1]
    assert command.startswith("pct exec 126 -- find -L /mnt/models")
    # Two levels: Unsloth keeps each quant in its own folder, and .cache is
    # pruned so a download cache never reaches the listing.
    assert "-maxdepth 2" in command and "-name .cache" in command
    assert "-type f -name '*.gguf'" in command


def test_a_missing_folder_is_an_error_in_the_answer(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/nope")
    stub_gpu(panel, card())

    def fake_ssh(host, command, timeout=30):
        if "find -L" in command:
            return Proc(returncode=1, stderr="find: '/mnt/nope': No such file or directory")
        return Proc()

    panel.ssh = fake_ssh
    # Non-zero with nothing on stdout is the one failure that is still an error:
    # with rows, the listing wins (see test_a_failing_find_still_returns_what_it_printed).
    with pytest.raises(RuntimeError, match="models folder"):
        panel.models_on_disk()

    status = panel.status("t")
    # What SSH said about the folder stays in the log: the page gets a sentence.
    assert status["disk_models"] == {"error": "could not read the models folder"}


def test_the_folder_and_the_router_are_crossed(panel):
    disk = [
        {"id": "Alpha", "size": 10, "mtime": 1},
        {"id": "beta", "size": 20, "mtime": 2},
        {"id": "gamma", "size": 30, "mtime": 3},
    ]
    view = panel.disk_models_view(disk, [
        {"id": "alpha", "status": "loaded"},
        {"id": "BETA", "status": "loading"},
    ])

    assert [(m["id"], m["served"], m["loaded"]) for m in view] == [
        ("Alpha", True, True),
        ("beta", True, True),
        ("gamma", False, False),
    ]
    # A router that did not answer costs the marks, never the listing.
    assert [(m["served"], m["loaded"]) for m in panel.disk_models_view(disk, [])] == [(False, False)] * 3


def test_the_public_filter_is_a_display_filter_not_a_detection_one(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_PUBLIC_MODELS="qwen")
    disk = [{"id": "Qwen3-8B", "size": 1, "mtime": 1}, {"id": "Secret-70B", "size": 2, "mtime": 2}]

    # Detection keeps the row and marks it: the caller decides what to render,
    # and the counts can say "one more, not named here".
    view = panel.disk_models_view(disk, [])
    assert [(m["id"], m.get("hidden", False)) for m in view] == [
        ("Qwen3-8B", False), ("Secret-70B", True)]
    # The same predicate, so a file and a router id are hidden alike.
    assert panel.listed_models([{"id": "Secret-70B"}, {"id": "QWEN3-8B"}]) == [{"id": "QWEN3-8B"}]


def test_the_models_folder_is_off_until_it_is_configured(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)
    stub_gpu(panel, card())
    status = panel.status("t")

    assert status["configured"]["llama_models_dir"] is False
    assert status["disk_models"] == []

    configured = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    stub_gpu(configured, card())
    configured.ssh = lambda host, command, timeout=30: Proc("big.gguf\t2048\t1700000000\n")
    status = configured.status("t")

    assert status["configured"]["llama_models_dir"] is True
    assert status["disk_models"] == [
        {"id": "big", "size": 2048, "mtime": 1700000000, "served": False, "loaded": False}
    ]


def test_a_failing_find_still_returns_what_it_printed(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    # A subdirectory the panel cannot read: `find` warns on stderr, exits
    # non-zero, and the models beside it are still a listing.
    panel.ssh = lambda host, command, timeout=30: Proc(
        "ok.gguf\t1024\t1700000000\n",
        returncode=1,
        stderr="find: '/mnt/models/locked': Permission denied",
    )

    assert panel.models_on_disk() == [{"id": "ok", "size": 1024, "mtime": 1700000000}]


def test_a_line_that_does_not_parse_does_not_take_the_listing(monkeypatch, tmp_path, caplog):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    panel.ssh = lambda host, command, timeout=30: Proc(
        "good.gguf\t1024\t1700000000\n"
        "four-fields.gguf\t1024\t1700000000\textra\n"
        "bad-size.gguf\tsize\t1700000000\n"
        "MMPROJ-Alpha-f16.gguf\t512\t1700000000\n"
    )

    assert [m["id"] for m in panel.models_on_disk()] == ["good"]
    # Skipped, not silently: the line is named in the log.
    assert "four-fields.gguf" in caplog.text
    assert "bad-size.gguf" in caplog.text


def test_a_router_id_with_a_path_or_an_extension_still_crosses(panel):
    disk = [{"id": "x", "size": 1, "mtime": 1}]

    for router_id in ("/mnt/models/x.gguf", "x.gguf", "X.GGUF", "x"):
        view = panel.disk_models_view(disk, [{"id": router_id, "status": "loaded"}])
        assert [(m["served"], m["loaded"]) for m in view] == [(True, True)], router_id
    # The same normalisation on the folder's side, in case a name arrives dressed.
    dressed = [{"id": "X.gguf", "size": 1, "mtime": 1}]
    assert panel.disk_models_view(dressed, [{"id": "x", "status": "loading"}])[0]["served"] is True


def test_the_folder_survives_a_router_that_raises(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    stub_gpu(panel, card())

    def dead_router():
        raise RuntimeError("router down")

    panel.llama_models = dead_router
    panel.ssh = lambda host, command, timeout=30: Proc("big.gguf\t2048\t1700000000\n")
    status = panel.status("t")

    # The reason is a log line; the page gets one sentence.
    assert status["llama"] == {"error": "the router did not answer"}
    # A listing with no marks, not an error: the folder did answer.
    assert status["disk_models"] == [
        {"id": "big", "size": 2048, "mtime": 1700000000, "served": False, "loaded": False}
    ]


def test_a_path_with_spaces_reaches_find_quoted(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/my models", AI_CTID="126")
    seen = []

    def fake_ssh(host, command, timeout=30):
        seen.append(command)
        return Proc()

    panel.ssh = fake_ssh

    assert panel.models_on_disk() == []
    assert seen[0].startswith("pct exec 126 -- find -L '/mnt/my models' ")


# --- inventory --------------------------------------------------------------
def test_inventory_tracks_the_card_set(panel, tmp_path):
    a = {"uuid": "GPU-aaaa-1111", "name": "Card A", "index": "0"}
    b = {"uuid": "GPU-bbbb-2222", "name": "Card B", "index": "1"}

    panel.track_gpus([a, b])
    assert panel.state["gpus_known"] == [a["uuid"], b["uuid"]]
    assert panel.state["gpus_last_change"] is None  # first look is the baseline

    panel.track_gpus([b, a])
    assert panel.state["gpus_last_change"] is None  # order is not a change

    panel.track_gpus([a])
    change = panel.state["gpus_last_change"]
    assert [(card["uuid"], card["name"], card["key"]) for card in change["removed"]] == [
        (b["uuid"], "Card B", b["uuid"])
    ]
    assert "1 GPU lost: Card B (bbbb)" in panel.state["last_action"]
    # The card is remembered as missing, with the moment it went.
    assert panel.state["gpus_down"][b["uuid"]]["since"]
    assert panel.inventory_view([a])["state"] == "partial"

    panel.track_gpus([a, b])
    assert [(card["uuid"], card["name"]) for card in panel.state["gpus_last_change"]["added"]] == [
        (b["uuid"], "Card B")
    ]
    assert "1 new GPU: Card B (bbbb)" in panel.state["last_action"]
    assert panel.state["gpus_down"] == {}

    view = panel.inventory_view([a, b])
    assert (view["count"], view["expected"], view["missing"]) == (2, 0, 0)
    assert view["state"] == "ok"
    assert json.loads((tmp_path / "auto.json").read_text())["gpus_known"] == [a["uuid"], b["uuid"]]


def test_expected_count_is_what_makes_a_gap_visible(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, GPU_EXPECTED="2")
    view = panel.inventory_view([{"uuid": "GPU-a", "index": "0", "name": "Card"}])
    assert (view["count"], view["expected"], view["missing"]) == (1, 2, 1)


# --- auth -------------------------------------------------------------------
def request(**kwargs):
    """The smallest thing that behaves like a Starlette Request for auth."""
    defaults = {"cookies": {}, "headers": {}, "method": "GET", "url": "http://panel.test/"}
    return types.SimpleNamespace(**{**defaults, **kwargs})


def test_session_roundtrip(panel):
    cookie = panel.make_session("admin")
    assert panel.session_payload(request(cookies={panel.SESSION_COOKIE: cookie}))["u"] == "admin"

    body, _, signature = cookie.partition(".")
    tampered = body + "." + ("A" if signature[0] != "A" else "B") + signature[1:]
    assert panel.session_payload(request(cookies={panel.SESSION_COOKIE: tampered})) == {}
    assert panel.session_payload(request()) == {}


def test_expired_and_revoked_sessions_are_refused(panel):
    cookie = panel.make_session("admin")
    nonce = panel.session_payload(request(cookies={panel.SESSION_COOKIE: cookie}))["n"]

    panel.state["revoked"] = {nonce: 9999999999}
    assert panel.session_payload(request(cookies={panel.SESSION_COOKIE: cookie})) == {}

    panel.state["revoked"] = {}
    panel.SESSION_TTL = -1
    assert panel.session_payload(request(cookies={panel.SESSION_COOKIE: panel.make_session("admin")})) == {}


def test_logout_revokes_the_nonce(panel, tmp_path):
    cookie = panel.make_session("admin")
    panel.logout(request(cookies={panel.SESSION_COOKIE: cookie}))
    stored = json.loads((tmp_path / "auto.json").read_text())
    assert len(stored["revoked"]) == 1
    assert panel.session_payload(request(cookies={panel.SESSION_COOKIE: cookie})) == {}


def test_a_logout_keeps_the_nonces_it_did_not_write(panel, tmp_path):
    # Two browsers, two sessions: logging one out must not resurrect the other,
    # and the write goes under the same lock every other writer takes.
    first = panel.make_session("admin")
    second = panel.make_session("admin")
    panel.logout(request(cookies={panel.SESSION_COOKIE: first}))
    panel.logout(request(cookies={panel.SESSION_COOKIE: second}))

    stored = json.loads((tmp_path / "auto.json").read_text())
    assert len(stored["revoked"]) == 2
    assert panel.session_payload(request(cookies={panel.SESSION_COOKIE: first})) == {}
    assert panel.session_payload(request(cookies={panel.SESSION_COOKIE: second})) == {}


def test_bearer_token_and_csrf_guard(panel):
    token = request(headers={"authorization": "Bearer token"})
    assert panel.require_auth(token) == "token"
    with pytest.raises(panel.HTTPException) as exc:
        panel.require_auth(request(headers={"authorization": "Bearer nope"}))
    assert exc.value.status_code == 401

    cookie = panel.make_session("admin")
    with pytest.raises(panel.HTTPException) as exc:
        panel.require_auth(
            request(
                method="POST",
                cookies={panel.SESSION_COOKIE: cookie},
                headers={"origin": "http://evil.test", "host": "panel.test"},
            )
        )
    assert exc.value.status_code == 403

    same_origin = request(
        method="POST",
        cookies={panel.SESSION_COOKIE: cookie},
        headers={"origin": "http://panel.test", "host": "panel.test"},
    )
    assert panel.require_auth(same_origin) == "admin"


def test_non_ascii_password_is_refused_not_crashed(panel):
    with pytest.raises(panel.HTTPException) as exc:
        panel.login(request(), {"user": "admin", "password": "contraseña"})
    assert exc.value.status_code == 401


# --- state on disk ----------------------------------------------------------
def test_state_is_written_atomically(panel, tmp_path):
    panel.record_action("something happened")
    stored = json.loads((tmp_path / "auto.json").read_text())
    assert stored["last_action"] == "something happened"
    assert not (tmp_path / "auto.json.tmp").exists()


def test_a_broken_state_file_is_ignored(panel, tmp_path):
    (tmp_path / "auto.json").write_text("{ this is not json")
    panel.load_state()
    assert panel.state["llama_idle_min"] == 60
    # And the panel keeps working: the next save replaces the broken file.
    panel.record_action("recovered")
    assert json.loads((tmp_path / "auto.json").read_text())["last_action"] == "recovered"


def test_state_path_without_a_directory(panel, tmp_path, monkeypatch):
    panel.STATE_PATH = "auto.json"
    monkeypatch.chdir(tmp_path)
    panel.record_action("relative")
    assert json.loads((tmp_path / "auto.json").read_text())["last_action"] == "relative"


def test_a_state_file_that_cannot_be_written_stops_the_panel(panel, tmp_path, monkeypatch):
    # `save_state()` only logs, so a read-only mount would leave a panel that
    # serves but forgets: the revoked nonces would die with the process and a
    # cookie from a closed session would be accepted again.
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    monkeypatch.setattr(panel, "STATE_PATH", str(blocker / "auto.json"))

    async def enter():
        async with panel.lifespan(panel.app):
            pass

    with pytest.raises(RuntimeError, match="state file cannot be written"):
        asyncio.run(enter())


def test_the_startup_check_leaves_no_file_behind(panel, tmp_path):
    panel.check_state_writable()
    assert not (tmp_path / "auto.json.probe").exists()
    assert not (tmp_path / "auto.json").exists()  # it checks, it does not write the state


def test_a_reset_moves_the_card_snapshot_counter(panel):
    # The reset is a write of gpus_known too, so a caller that took its
    # snapshot before it cannot go on to record a change over the fresh state.
    a = {"uuid": "GPU-aaaa-1111", "name": "Card A", "index": "0"}
    panel.track_gpus([a])
    before = panel.state["gpus_seq"]
    panel.reset_settings("t")
    assert panel.state["gpus_known"] is None
    assert panel.state["gpus_seq"] > before


def test_a_state_file_that_only_opens_read_only_stops_the_panel(panel, tmp_path, monkeypatch):
    # `-v ./auto.json:/state/auto.json:ro`: the directory takes the probe file
    # and every later `os.replace()` fails, so the file is asked as well.
    (tmp_path / "auto.json").write_text("{}")
    real_open = panel.os.open

    def read_only_file(path, flags, *args, **kwargs):
        if str(path) == panel.STATE_PATH and flags & panel.os.O_WRONLY:
            raise PermissionError(13, "Read-only file system")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(panel.os, "open", read_only_file)

    with pytest.raises(RuntimeError, match="state file cannot be written"):
        panel.check_state_writable()


# --- validation -------------------------------------------------------------
def test_auto_settings_are_validated(panel):
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_auto({"llama_idle_min": 5000}, "t")
    assert exc.value.status_code == 400

    # `int()` on a string that is not a number used to be a 500.
    for value in ("soon", None, [30]):
        with pytest.raises(panel.HTTPException) as exc:
            panel.set_auto({"comfy_idle_min": value}, "t")
        assert exc.value.status_code == 400

    assert panel.set_auto({"llama_idle_min": 30, "enabled": False}, "t")["llama_idle_min"] == 30


def test_llama_logs_are_capped(panel):
    seen = {}

    def fake_ssh(host, command, timeout=30):
        seen["command"] = command
        return Proc("line\n")

    panel.ssh = fake_ssh
    panel.llama_logs(10**6)
    assert "-n 2000" in seen["command"]
    with pytest.raises(panel.HTTPException):
        panel.llama_logs("many")


# --- the probe: two views of the same machine -------------------------------
PROBE_TOOLS = {"nvidia-smi": True}


def probe(sysfs=(), nvinfo=(), gpu_lines=(), proc_lines=(), tools=None, gpu_rc="0", procs_rc="0"):
    """What the probe script prints, section by section."""
    tools = PROBE_TOOLS if tools is None else tools
    lines = ["@@tools", "tool" + "".join(f"\t{name}={int(ok)}" for name, ok in tools.items())]
    lines.append("@@sysfs")
    lines += ["card" + "".join(f"\t{key}={value}" for key, value in card.items()) for card in sysfs]
    lines.append("@@nvinfo")
    lines += ["nv" + "".join(f"\t{key}={value}" for key, value in info.items()) for info in nvinfo]
    lines.append("@@gpu")
    lines += list(gpu_lines)
    lines += ["@@gpu_rc", gpu_rc, "@@procs"]
    lines += list(proc_lines)
    lines += ["@@procs_rc", procs_rc, "@@end"]
    return "\n".join(lines)


def stub_probe(panel, **kwargs):
    panel.ssh_script = lambda host, script, timeout=60: Proc(probe(**kwargs))


def nvidia_row(index="0", uuid="GPU-1111-2222", name="Tesla P100", **overrides):
    values = {
        "index": index, "uuid": uuid, "name": name, "driver": "580.1",
        "mem_used": "100", "mem_total": "16384", "util": "0", "temp": "40",
        "power_draw": "30", "power_limit": "175.00", "power_default": "250",
        "power_min": "100", "power_max": "250", "clk_sm": "1328", "clk_mem": "715",
        "pcie_gen": "3", "pcie_width": "16",
    }
    values.update(overrides)
    return ",".join(values[key] for key in values)


def test_the_probe_script_formats_nothing_it_does_not_mean(panel):
    # `%` in the script would collide with the CSV substitution, so the fields
    # are a token and not a format string.
    assert "@@end" in panel.PROBE_SCRIPT
    assert "@FIELDS@" in panel.PROBE_SCRIPT
    assert "%s" not in panel.PROBE_SCRIPT.split("@@tools")[1].split("@@end")[0].replace("printf '%s\\n'", "")


def test_a_card_the_driver_lost_is_not_a_refused_probe(panel):
    # On the bus, missing from nvidia-smi: the driver gave up on it. That is an
    # event with an identity, not a 502 with a nvidia-smi error in it.
    stub_probe(
        panel,
        sysfs=[{"bdf": "0000:01:00.0", "drm": "card0", "vendor": "0x10de", "driver": "nvidia",
                "name": "Tesla P100 PCIe 16GB"}],
        nvinfo=[{"uuid": "GPU-1111-2222", "bdf": "0000:01:00.0"}],
        gpu_lines=[],
    )
    gpu = panel.gpu_status()

    card = gpu["gpus"][0]
    assert (card["bus_visible"], card["driver_visible"]) == (True, False)
    assert panel.card_key(card) == "GPU-1111-2222"  # the bus entry keeps its UUID
    assert gpu["util_max"] == 0


def test_a_probe_that_timed_out_is_not_a_card_the_driver_lost(panel):
    # The probe kills a wedged nvidia-smi after 10 s and only the bus view comes
    # back. Reading that as "the driver gave up on it" recorded a card loss and
    # a flapping card for what was one slow process.
    stub_probe(
        panel,
        sysfs=[{"bdf": "0000:01:00.0", "drm": "card0", "vendor": "0x10de", "driver": "nvidia",
                "name": "Tesla P100 PCIe 16GB"}],
        nvinfo=[{"uuid": "GPU-1111-2222", "bdf": "0000:01:00.0"}],
        gpu_lines=[],
        gpu_rc="124",
    )
    probe = panel.probe_cards()

    card = probe["cards"][0]
    assert card["driver_visible"] is None
    assert any("did not answer in 10 s" in error for error in probe["errors"])
    # The reason is what a monitor alarms on: "wedged" is not "the host is off".
    assert probe["reason"] == "wedged"


def test_the_probe_reason_names_the_three_different_failures(panel):
    panel.ssh_script = lambda host, script, timeout=60: Proc(returncode=255)
    assert panel.probe_cards()["reason"] == "ssh"

    stub_probe(panel)  # the host answers, with no card
    assert panel.probe_cards()["reason"] == "empty"

    stub_probe(panel, gpu_lines=[nvidia_row()])
    assert panel.probe_cards()["reason"] == "ok"


def test_a_wedged_probe_does_not_call_a_blind_card_visible(panel):
    # `driver_visible is None` is "unknown", not "back": the previous state is
    # kept, no recovery event is written and the flapping count does not move.
    board = [{"uuid": "GPU-1111-2222", "name": "Tesla P100", "pci": "0000:01:00.0",
              "index": "0", "driver_visible": False}]
    panel.track_gpus(board)  # baseline: already blind
    assert panel.state["gpus_blind"] == ["GPU-1111-2222"]
    actions, events = panel.state["last_action"], list(panel.state["gpus_events"])

    panel.track_gpus([{**board[0], "driver_visible": None}])  # wedged nvidia-smi

    assert panel.state["gpus_blind"] == ["GPU-1111-2222"]
    assert panel.state["gpus_events"] == events
    assert panel.state["last_action"] == actions


def test_a_machine_whose_cards_all_went_is_an_event_not_a_502(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, GPU_EXPECTED="2")
    board = [
        {"uuid": "GPU-aaaa-1111", "name": "Card A", "pci": "0000:01:00.0", "index": "0"},
        {"uuid": "GPU-bbbb-2222", "name": "Card B", "pci": "0000:02:00.0", "index": "1"},
    ]
    panel.track_gpus(board)  # baseline
    stub_probe(panel)  # the host answers, with no card at all

    status = panel.status("t")

    assert status["gpus"] == []
    assert status["gpu"]["name"] == "no cards"
    assert (status["inventory"]["count"], status["inventory"]["state"]) == (0, "empty")
    assert {card["key"] for card in status["inventory"]["absent"]} == {"GPU-aaaa-1111", "GPU-bbbb-2222"}
    assert panel.state["gpus_last_change"]["removed"]
    absent = status["inventory"]["absent"]
    assert all(card["seconds"] >= 0 for card in absent)
    assert all(card["name"] for card in absent)


def test_an_amd_card_is_read_from_sysfs(panel):
    stub_probe(
        panel,
        tools={"amd-smi": True},
        sysfs=[{
            "bdf": "0000:03:00.0", "drm": "card0", "vendor": "0x1002", "driver": "amdgpu",
            "name": "Radeon RX 7900 XTX", "vram_used": str(2048 * 2**20), "vram_total": str(24576 * 2**20),
            "busy": "42", "temp": "55000", "power": "120000000", "cap": "250000000",
            "cap_min": "150000000", "cap_max": "300000000", "clk": "2500000000",
            "clk_mem": "1000000000", "link_speed": "16.0 GT/s PCIe", "link_width": "16",
            "aer_fatal": "0", "aer_nonfatal": "1", "aer_correctable": "0",
        }],
    )
    card = panel.gpu_status()["gpus"][0]

    assert (card["vendor"], card["driver"], card["name"]) == ("amd", "amdgpu", "Radeon RX 7900 XTX")
    assert (card["mem_used"], card["mem_total"], card["util"], card["temp"]) == ("2048", "24576", "42", "55")
    assert (card["power_draw"], card["power_limit"]) == ("120", "250.00")
    assert (card["clk_sm"], card["clk_mem"]) == ("2500", "1000")
    assert (card["pcie_gen"], card["pcie_width"]) == ("4", "16")
    assert card["aer"]["nonfatal"] == "1"
    assert (card["setter"], card["power_settable"]) == ("amd-smi", True)
    assert panel.card_key(card) == "0000:03:00.0"


def test_the_amd_power_limit_goes_through_amd_smi(panel):
    card = dict(CARD, vendor="amd", pci="0000:03:00.0", setter="amd-smi", power_min="150", power_max="300")
    card.update({"util_max": 0, "power_limits": ["250.00"], "gpus": [card]})
    panel.gpu_status = lambda: dict(card, gpus=[dict(card)])
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()

    assert panel.set_power({"watts": 250}, "t")["ok"] is True
    # amd-smi takes a BDF, not the DRM card number: `-g 1` is another device.
    assert calls == ["amd-smi set -g 0000:03:00.0 --power-cap 250"]


def test_an_amd_card_without_a_pci_address_falls_back_to_its_index(panel):
    card = {"vendor": "amd", "index": "1", "pci": "", "setter": "amd-smi"}
    assert panel.power_command(card, 200) == "amd-smi set -g 1 --power-cap 200"


def test_an_intel_card_has_no_power_control(panel):
    stub_probe(
        panel,
        sysfs=[{"bdf": "0000:00:02.0", "drm": "card0", "vendor": "0x8086", "driver": "i915",
                "name": "Xeon E3-1200 v2 Graphics", "link_width": "1"}],
    )
    card = panel.gpu_status()["gpus"][0]

    assert (card["vendor"], card["driver"], card["power_settable"]) == ("intel", "i915", False)
    assert card["mem_total"] == "N/A"
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"watts": 100}, "t")
    assert exc.value.status_code == 400
    assert "no card" in exc.value.detail


def test_an_intel_card_that_exposes_its_range_is_settable_through_hwmon(panel):
    # An Arc reports power1_cap* like any other modern driver, so the panel must
    # not restrict the power control to the vendors it happens to know.
    stub_probe(
        panel,
        sysfs=[{"bdf": "0000:03:00.0", "drm": "card1", "vendor": "0x8086", "driver": "xe",
                "name": "Arc A770", "cap": "190000000", "cap_default": "225000000",
                "cap_min": "100000000", "cap_max": "228000000"}],
    )
    card = panel.gpu_status()["gpus"][0]

    assert (card["setter"], card["power_settable"], card["power_per_card"]) == ("sysfs", True, True)
    # The default comes from hwmon, which is what makes Factory work off NVIDIA.
    assert card["power_default"] == "225.00"
    assert panel.power_command(card, 150) == (
        "for f in /sys/class/drm/card1/device/hwmon/hwmon*/power1_cap; "
        'do echo 150000000 > "$f" || exit 1; done')


def test_amd_without_its_tools_still_gets_a_power_limit_through_hwmon(panel):
    stub_probe(
        panel,
        tools={"amd-smi": False, "rocm-smi": False},
        sysfs=[{"bdf": "0000:03:00.0", "drm": "card0", "vendor": "0x1002", "driver": "amdgpu",
                "name": "Radeon RX 7900 XTX", "cap_min": "150000000", "cap_max": "300000000"}],
    )
    card = panel.gpu_status()["gpus"][0]

    assert card["setter"] == "sysfs"
    # One command per card is possible: each card has its own hwmon node.
    assert card["power_per_card"] is True


@pytest.mark.parametrize("accel", ["none", "amf", "qsv", "nvenc", "v4l2m2m", "vaapi",
                                   "videotoolbox", "rkmpp"])
def test_jellyfin_takes_every_acceleration_it_accepts(monkeypatch, tmp_path, accel):
    # The panel used to accept three of Jellyfin's eight values: a host with an
    # AMD or an Intel card could not put Jellyfin on its own encoder.
    panel = load(monkeypatch, tmp_path, JELLYFIN_HOST="root@jf.test", JELLYFIN_XML="/config/encoding.xml")
    monkeypatch.setattr(panel, "ssh_script", lambda host, script, **kw: Proc())

    assert panel.jellyfin_set_accel(accel)["accel"] == accel


def test_an_acceleration_jellyfin_does_not_have_names_the_ones_it_does(panel):
    with pytest.raises(panel.HTTPException) as exc:
        panel.jellyfin_set_accel("cuda")
    assert exc.value.status_code == 400
    assert "amf" in exc.value.detail and "qsv" in exc.value.detail


def test_a_typo_in_the_configured_accelerator_stops_the_panel(monkeypatch, tmp_path):
    # Silently falling back to vaapi hid the typo and moved Jellyfin elsewhere.
    with pytest.raises(RuntimeError, match="JELLYFIN_ACCEL_GPU"):
        load(monkeypatch, tmp_path, JELLYFIN_ACCEL_GPU="nvnec")


def test_the_card_goes_back_to_the_configured_accelerator(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, JELLYFIN_HOST="root@jf.test", JELLYFIN_XML="/config/encoding.xml", JELLYFIN_ACCEL_GPU="amf")
    called = []
    monkeypatch.setattr(panel, "jellyfin_accel", lambda: "vaapi")
    monkeypatch.setattr(panel, "jellyfin_set_accel",
                        lambda a: called.append(a) or {"accel": a})

    panel.jellyfin_reclaim_gpu()

    assert called == ["amf"]


def test_an_accelerator_the_panel_did_not_write_is_reported_as_a_failure(monkeypatch, tmp_path):
    # sed exits 0 when the tag is missing: the panel must not claim it worked.
    panel = load(monkeypatch, tmp_path, JELLYFIN_HOST="root@jf.test", JELLYFIN_XML="/config/encoding.xml")
    monkeypatch.setattr(panel, "ssh_script",
                        lambda host, script, **kw: Proc(returncode=1, stderr="no match"))

    with pytest.raises(panel.HTTPException) as exc:
        panel.jellyfin_set_accel("qsv")
    assert exc.value.status_code == 502


def test_a_card_that_went_blind_is_its_own_event(panel):
    board = [{"uuid": "GPU-1111-2222", "name": "Tesla P100", "pci": "0000:01:00.0",
              "index": "0", "driver_visible": True}]
    panel.track_gpus(board)
    panel.track_gpus([{**board[0], "driver_visible": False}])

    kinds = [event["kind"] for event in panel.state["gpus_events"]]
    assert kinds == ["blind"]
    assert "not in the driver" in panel.state["last_action"]
    assert panel.state["gpus_down"] == {}  # it is still there

    panel.track_gpus(board)
    assert [event["kind"] for event in panel.state["gpus_events"]] == ["blind", "visible"]
    # A recovery is a change like any other: the action line names it instead
    # of ending in ": ".
    assert "GPU visible again" in panel.state["last_action"]


def test_a_change_carries_the_kernel_lines_that_explain_it(panel):
    board = [{"uuid": "GPU-1111-2222", "name": "Tesla P100", "pci": "0000:01:00.0", "index": "0"}]
    panel.track_gpus(board)
    panel.ssh = lambda host, command, timeout=30: Proc("NVRM: Xid 79, GPU has fallen off the bus\n")

    panel.track_gpus([])

    event = panel.state["gpus_events"][-1]
    assert event["kind"] == "removed"
    assert event["evidence"] == ["NVRM: Xid 79, GPU has fallen off the bus"]


def test_a_dropped_card_that_keeps_crossing_the_bus_is_named_once(panel):
    board = [{"uuid": "GPU-1111-2222", "name": "Tesla P100", "pci": "0000:01:00.0", "index": "0"}]
    panel.track_gpus(board)
    panel.ssh = lambda host, command, timeout=30: Proc()

    for _ in range(3):
        panel.track_gpus([])
        panel.track_gpus(board)

    # It is back, so nothing is missing; the flapping is what the history says.
    view = panel.inventory_view(board)
    assert view["absent"] == []
    assert view["flapping"] == [{"key": "GPU-1111-2222", "name": "Tesla P100", "lost": 3}]
    # The history is bounded, however often a card flaps.
    assert len(panel.state["gpus_events"]) <= panel.GPU_EVENTS_MAX


def test_expected_ids_name_the_cards_that_should_be_there(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, GPU_EXPECTED_IDS="0000:01:00.0,0000:02:00.0")
    board = [{"uuid": "0000:01:00.0", "name": "Card A", "pci": "0000:01:00.0", "index": "0", "vendor": "amd"}]
    gone = {"uuid": "0000:02:00.0", "name": "Card B", "pci": "0000:02:00.0", "index": "1", "vendor": "amd"}
    panel.track_gpus(board + [gone])  # baseline
    panel.track_gpus(board)  # the second card went
    view = panel.inventory_view(board)

    assert [card["key"] for card in view["absent"]] == ["0000:02:00.0"]
    assert view["absent"][0]["wanted"] is True
    assert view["missing"] == 1


# --- actions that used to be claimed ----------------------------------------
def test_a_router_that_is_down_is_not_a_claimed_unload(panel):
    def boom():
        raise RuntimeError("router down")

    panel.llama_unload_all = boom

    out = panel.set_mode("media", "t")

    assert "error" in out["llama"]
    assert "unloaded" not in panel.state["last_action"]


def test_the_action_line_names_the_consumer_that_did_not_follow(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    stub_gpu(panel, card())
    panel.llama_loaded = lambda: []

    def boom(action):
        raise panel.HTTPException(502, "docker did not start it")

    monkeypatch.setattr(panel, "immich_ml", boom)

    panel.set_mode("media", "t")

    # "nothing to move" was the record of a mode that tried and failed.
    assert panel.state["last_action"] == "mode Media: nothing to move (immich_ml did not follow)"


def test_an_unknown_mode_stops_nothing(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui")
    calls = []
    panel.comfy_state = lambda: "running"
    panel.comfy = lambda action: calls.append(action) or {"ok": True}

    with pytest.raises(panel.HTTPException) as exc:
        panel.set_mode("nonsense", "t")

    assert (exc.value.status_code, calls) == (400, [])


def test_guessing_the_password_stops(panel):
    for _ in range(5):
        with pytest.raises(panel.HTTPException) as exc:
            panel.login(request(), {"user": "admin", "password": "nope"})
        assert exc.value.status_code == 401

    with pytest.raises(panel.HTTPException) as exc:
        panel.login(request(), {"user": "admin", "password": "nope"})
    assert exc.value.status_code == 429


def test_the_login_limit_follows_the_proxy(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, TRUSTED_PROXIES="192.168.10.104")
    proxy = types.SimpleNamespace(host="192.168.10.104")
    for _ in range(5):
        with pytest.raises(panel.HTTPException):
            panel.login(request(client=proxy, headers={"x-forwarded-for": "203.0.113.9"}),
                        {"user": "admin", "password": "nope"})

    # Another client through the same proxy is not paying for those five.
    with pytest.raises(panel.HTTPException) as exc:
        panel.login(request(client=proxy, headers={"x-forwarded-for": "203.0.113.10"}),
                    {"user": "admin", "password": "nope"})
    assert exc.value.status_code == 401

    # The address that did guess is the one that waits.
    with pytest.raises(panel.HTTPException) as exc:
        panel.login(request(client=proxy, headers={"x-forwarded-for": "203.0.113.9"}),
                    {"user": "admin", "password": "nope"})
    assert exc.value.status_code == 429


def test_a_direct_client_cannot_write_its_own_login_bucket(monkeypatch, tmp_path):
    # The panel is reachable on the LAN as well as through the proxy: there the
    # header is the caller's own text, and a fresh address per guess would make
    # the limit unreachable.
    panel = load(monkeypatch, tmp_path, TRUSTED_PROXIES="192.168.10.104")
    peer = types.SimpleNamespace(host="192.168.10.95")
    for n in range(5):
        with pytest.raises(panel.HTTPException):
            panel.login(request(client=peer, headers={"x-forwarded-for": f"10.9.9.{n}"}),
                        {"user": "admin", "password": "nope"})

    with pytest.raises(panel.HTTPException) as exc:
        panel.login(request(client=peer, headers={"x-forwarded-for": "10.9.9.99"}),
                    {"user": "admin", "password": "nope"})
    assert exc.value.status_code == 429


def test_a_reading_the_vendor_does_not_report_is_not_a_number(panel):
    assert panel._tidy("55000", 1000) == "55"
    assert panel._tidy("") == "N/A"
    assert panel._pcie_gen("16.0 GT/s PCIe") == "4"
    assert panel._pcie_gen("N/A") == "N/A"


def test_the_drivers_rows_learn_their_pci_address(panel):
    # /proc/driver/nvidia is what ties a UUID to the bus; without it the bus
    # entries looked like a second pair of cards.
    board = [
        {"bdf": "0000:01:00.0", "drm": "card0", "vendor": "0x10de", "driver": "nvidia",
         "aer_fatal": "0", "aer_nonfatal": "0", "aer_correctable": "0"},
        {"bdf": "0000:02:00.0", "drm": "card1", "vendor": "0x10de", "driver": "nvidia"},
    ]
    stub_probe(
        panel,
        gpu_lines=[nvidia_row(uuid="GPU-1111-2222"), nvidia_row(index="1", uuid="GPU-3333-4444")],
        sysfs=board,
        nvinfo=[{"uuid": "GPU-1111-2222", "bdf": "0000:01:00.0"},
                {"uuid": "GPU-3333-4444", "bdf": "0000:02:00.0"}],
    )
    cards = panel.gpu_status()["gpus"]

    assert len(cards) == 2  # no duplicate for the bus view
    assert [card["pci"] for card in cards] == ["0000:01:00.0", "0000:02:00.0"]
    assert all(card["driver_visible"] and card["bus_visible"] for card in cards)
    assert cards[0]["aer"] == {"fatal": "0", "nonfatal": "0", "correctable": "0"}
    assert cards[1]["aer"] is None


def test_a_stray_line_does_not_break_the_records(panel):
    text = probe(sysfs=[{"bdf": "0000:01:00.0", "vendor": "0x1002", "driver": "amdgpu", "busy": "5"}])
    text = text.replace("@@nvinfo", "garbage from a multi-line file\n@@nvinfo")
    panel.ssh_script = lambda *args, **kwargs: Proc(text)

    card = panel.gpu_status()["gpus"][0]
    assert (card["pci"], card["util"]) == ("0000:01:00.0", "5")


def test_the_inventory_carries_the_probe_answer(panel):
    # It used to be reduced twice and the nvidia-smi answer was lost on the way.
    stub_probe(panel)
    status = panel.status("t")
    assert status["inventory"]["probe"]["nvidia_smi"] == "0"
    assert status["inventory"]["probe"]["host_ok"] is True


def test_a_stopped_comfyui_is_not_asked_twice_in_a_row(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui", COMFY_URL="http://comfy.test")

    def no_api(*args, **kwargs):
        raise RuntimeError("ComfyUI is stopped")

    monkeypatch.setattr(panel.httpx, "get", no_api)
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc("created\n")

    assert panel.comfy_state() == "created"
    assert panel.comfy_state() == "created"  # remembered, not asked again
    assert len(calls) == 1
    assert panel.comfy_state(force=True) == "created"
    assert len(calls) == 2


def test_a_comfyui_that_does_not_exist_is_not_looked_for_every_15_s(monkeypatch, tmp_path):
    # The live case: COMFY_CONTAINER names a container that is not there, and
    # every look is a `pct exec` of over a second on the path of the poll.
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui", COMFY_URL="http://comfy.test")

    def no_api(*args, **kwargs):
        raise RuntimeError("ComfyUI is stopped")

    monkeypatch.setattr(panel.httpx, "get", no_api)
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc("")

    assert panel.comfy_state() == "unknown"
    assert panel.COMFY_STATE["ttl"] == panel.COMFY_UNKNOWN_TTL
    assert panel.comfy_state() == "unknown"
    assert len(calls) == 1


# --- the boot-time restore --------------------------------------------------
def test_the_restore_waits_for_the_cards_to_appear(panel):
    # The 250 W bug: the driver is still loading, the probe answers with no
    # cards, and the restore used to read that as "nothing to do" and return.
    seen = []

    def gpu_status():
        seen.append(1)
        return {"gpus": [] if len(seen) == 1 else [card(index="0", power_limit="250.00")]}

    panel.gpu_status = gpu_status
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"index:0": 175}

    panel.restore_power_limits(attempts=3, delay=0)

    assert calls == ["nvidia-smi -i 0 -pl 175"]
    assert panel.state["last_action"] == "power limits restored: GPU 0 = 175 W"


def test_a_saved_key_that_matches_no_card_yet_is_retried(panel):
    # A uuid the driver has not published yet is a card that is late, not a
    # saved limit to drop: keying by index alone lost it for good.
    seen = []

    def gpu_status():
        seen.append(1)
        late = [card(index="7", uuid="GPU-late", power_limit="250.00")]
        return {"gpus": late if len(seen) > 1 else [card(index="0", power_limit="250.00")]}

    panel.gpu_status = gpu_status
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel.state["power_limits"] = {"uuid:GPU-late": 175}

    panel.restore_power_limits(attempts=3, delay=0)

    assert calls == ["nvidia-smi -i 7 -pl 175"]


def test_a_limit_that_never_lands_is_named_not_forgotten(panel):
    stub_gpu(panel, card(index="0", power_limit="250.00"))
    panel.ssh = lambda host, command, timeout=30: Proc(returncode=1, stderr="not supported")
    panel.state["power_limits"] = {"index:0": 175}

    panel.restore_power_limits(attempts=2, delay=0)

    # The last word is the count that did not make it, not silence.
    assert panel.state["last_action"] == "power limits: 1 card(s) not applied"


def test_a_saved_key_with_no_card_at_all_is_named(panel):
    stub_gpu(panel, card(index="0", power_limit="175.00"))
    panel.ssh = lambda host, command, timeout=30: Proc()
    panel.state["power_limits"] = {"index:9": 150}

    panel.restore_power_limits(attempts=2, delay=0)

    assert panel.state["last_action"] == "power limits: 1 card(s) not applied"


def test_the_restore_does_not_hold_the_power_lock_while_it_waits(panel, monkeypatch):
    # POST /api/power blocks on POWER_LOCK: a host that takes two minutes to
    # boot must not be part of that wait.
    sleeps = []
    monkeypatch.setattr(panel.time, "sleep", lambda seconds: sleeps.append(panel.POWER_LOCK.locked()))
    seen = []

    def gpu_status():
        seen.append(1)
        if len(seen) == 1:
            raise panel.HTTPException(503, "not ready")
        return {"gpus": [card(index="0", power_limit="250.00")]}

    panel.gpu_status = gpu_status
    panel.ssh = lambda host, command, timeout=30: Proc()
    panel.state["power_limits"] = {"index:0": 150}

    panel.restore_power_limits(attempts=2, delay=10)

    assert sleeps == [False]


# --- /api/health ------------------------------------------------------------
def test_health_is_the_last_card_probe(panel):
    # Nothing probed yet: the old /api/session answered 200 here, when the panel
    # could not see the machine at all.
    assert panel.health().status_code == 503

    stub_probe(panel, gpu_lines=[nvidia_row()])
    panel.gpu_status()

    response = panel.health()
    body = json.loads(response.body)
    assert response.status_code == 200
    assert (body["ok"], body["probe_ok"], body["cards"]) == (True, True, 1)
    # No age: the seconds since the last probe move with the dashboard being
    # open, and that is the operator's business, not a stranger's.
    assert set(body) == {"ok", "probe_ok", "reason", "cards", "expected", "router_ok"}


def test_health_is_503_when_the_probe_could_not_reach_the_host(panel):
    panel.ssh_script = lambda host, script, timeout=60: Proc(returncode=255, stderr="ssh: connect: timed out")
    panel.probe_cards()

    assert panel.health().status_code == 503


def test_health_goes_503_when_the_last_probe_is_stale(panel, monkeypatch):
    stub_probe(panel, gpu_lines=[nvidia_row()])
    panel.gpu_status()
    monkeypatch.setitem(panel.PROBE_STATE, "at", time.time() - panel.HEALTH_PROBE_MAX_AGE - 1)

    assert panel.health().status_code == 503


def test_the_schema_is_not_served(panel):
    paths = {getattr(route, "path", "") for route in panel.app.routes}
    assert not paths & {"/docs", "/redoc", "/openapi.json"}
    assert (panel.app.docs_url, panel.app.redoc_url, panel.app.openapi_url) == (None, None, None)


# --- the card held by something that would not move -------------------------
def test_a_comfyui_that_would_not_stop_is_not_a_free_card(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, COMFY_CONTAINER="comfyui")
    stub_gpu(panel, card(util="90"))
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    monkeypatch.setattr(panel, "comfy_state", lambda: "running")
    monkeypatch.setattr(panel, "comfy_release", lambda why=None: False)

    panel.auto_tick()

    # `llm_blocked` is "the card is llama.cpp's alone": a ComfyUI that is still
    # up is not that, and the next tick has to try again instead of recording a
    # card that was never freed.
    assert panel.llm_blocked is False
    assert panel.state["last_action"] == "LLM in use: ComfyUI still on the card, retrying"


# --- the inventory, the lock, and the one SSH it makes ----------------------
def test_the_card_evidence_is_gathered_outside_the_state_lock(panel):
    # `save_state()` waits on STATE_LOCK, and with it /api/logout, /api/power
    # and /api/auto: a card that is flapping must not block them for the 20 s
    # the evidence SSH is allowed to take.
    acquired = []

    def evidence():
        def try_lock():
            got = panel.STATE_LOCK.acquire(timeout=0.2)
            acquired.append(got)
            if got:
                panel.STATE_LOCK.release()

        thread = threading.Thread(target=try_lock)
        thread.start()
        thread.join()
        return []

    panel.gpu_evidence = evidence
    board = [{"uuid": "GPU-aaaa-1111", "name": "Card A", "index": "0"}]
    panel.track_gpus(board)  # the baseline
    panel.track_gpus([])  # a change: the evidence runs with the lock free

    assert acquired == [True]


def test_a_change_that_two_callers_see_is_recorded_once(panel):
    # The evidence runs outside the lock, so the other caller can record the
    # change while this one is still waiting on its SSH: the second look has to
    # find nothing left to write instead of a duplicate event.
    board = [{"uuid": "GPU-aaaa-1111", "name": "Card A", "index": "0"}]
    panel.track_gpus(board)  # the baseline
    calls = []

    def evidence():
        if not calls:
            calls.append("first")
            panel.track_gpus([])  # the 20-second tick, in the middle of the SSH
        return []

    panel.gpu_evidence = evidence
    panel.track_gpus([])

    assert [event["kind"] for event in panel.state["gpus_events"]] == ["removed"]


def test_a_snapshot_from_before_the_ssh_cannot_undo_a_newer_one(panel):
    # A sees the board empty and leaves for its 20 s of kernel lines; B records
    # the same card back plus a new one meanwhile. Writing A's view afterwards
    # would call both lost, then new on the next poll, and feed the flapping
    # count with events that never happened.
    a = {"uuid": "GPU-aaaa-1111", "name": "Card A", "index": "0"}
    b = {"uuid": "GPU-bbbb-2222", "name": "Card B", "index": "1"}
    panel.track_gpus([a])  # the baseline
    calls = []

    def evidence():
        if not calls:
            calls.append("first")
            panel.track_gpus([a, b])  # the other caller, in the middle of the SSH
        return []

    panel.gpu_evidence = evidence
    panel.track_gpus([])

    assert [event["kind"] for event in panel.state["gpus_events"]] == ["added"]
    assert panel.state["gpus_known"] == [a["uuid"], b["uuid"]]
    assert panel.state["gpus_down"] == {}
    assert "lost" not in (panel.state["last_action"] or "")


def test_the_evidence_ssh_does_not_pile_up(panel):
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc("NVRM: Xid 79\n")

    # Someone else's `journalctl` is still running: this caller gives up instead
    # of queueing a second one behind it on a host whose card is falling off.
    assert panel.EVIDENCE_GATE.acquire(False)
    try:
        assert panel.gpu_evidence() is None
        assert calls == []
    finally:
        panel.EVIDENCE_GATE.release()

    # Free again, and the lines are still asked for.
    assert panel.gpu_evidence() == ["NVRM: Xid 79"]
    assert len(calls) == 1


def test_a_change_the_other_caller_is_recording_is_not_written_twice(panel):
    board = [{"uuid": "GPU-1111-2222", "name": "Tesla P100", "pci": "0000:01:00.0", "index": "0"}]
    panel.track_gpus(board)
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc("NVRM: Xid 79\n")

    assert panel.EVIDENCE_GATE.acquire(False)
    try:
        # The other caller is already asking for the kernel lines: writing the
        # event here would replace theirs with an empty one, and the `Xid` that
        # explains the loss is what gets dropped.
        panel.track_gpus([])
    finally:
        panel.EVIDENCE_GATE.release()

    assert calls == []
    assert panel.state["gpus_events"] == []

    # The caller that holds the gate writes it, with the lines.
    panel.track_gpus([])
    event = panel.state["gpus_events"][-1]
    assert (event["kind"], event["evidence"]) == ("removed", ["NVRM: Xid 79"])


# --- Jellyfin left stopped ------------------------------------------------
def test_the_jellyfin_trap_covers_a_killed_remote_shell(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, JELLYFIN_HOST="root@jf.test", JELLYFIN_XML="/config/encoding.xml")
    seen = []

    def fake_script(host, script, **kwargs):
        seen.append(script)
        return Proc()

    monkeypatch.setattr(panel, "ssh_script", fake_script)
    panel.jellyfin_set_accel("qsv")

    # `set -e` plus a killed SSH: EXIT alone does not run for the second case.
    assert "trap 'docker start jellyfin >/dev/null 2>&1 || true' EXIT INT TERM HUP" in seen[0]


def test_a_jellyfin_container_left_stopped_is_started(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, JELLYFIN_HOST="root@jf.test", JELLYFIN_XML="/config/encoding.xml")
    calls = []

    def fake_ssh(host, command, timeout=30):
        calls.append(command)
        return Proc("exited\n" if "docker inspect" in command else "")

    panel.ssh = fake_ssh
    monkeypatch.setattr(panel, "jellyfin_accel", lambda: "nvenc")

    assert panel.jellyfin_ensure_accel("nvenc") == {"accel": "nvenc", "already": True, "started": True}
    assert calls[-1] == "docker start jellyfin"


def test_a_jellyfin_that_is_already_up_is_left_alone(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, JELLYFIN_HOST="root@jf.test", JELLYFIN_XML="/config/encoding.xml")
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc("running\n")
    monkeypatch.setattr(panel, "jellyfin_accel", lambda: "nvenc")

    assert panel.jellyfin_ensure_accel("nvenc") == {"accel": "nvenc", "already": True}
    assert len(calls) == 1 and "docker inspect" in calls[0]


# --- what the page is told when SSH fails -----------------------------------
def test_a_failed_ssh_keeps_its_reason_out_of_the_response(panel, caplog):
    panel.ssh = lambda host, command, timeout=30: Proc(
        returncode=255, stderr="/root/.ssh/id_ed25519: Permission denied (publickey)")

    with pytest.raises(panel.HTTPException) as exc:
        panel.llama_logs(50)

    assert exc.value.status_code == 502
    assert exc.value.detail == "could not read the llama.cpp log"
    # The detail is not lost: it is in the log, where it is not a public answer.
    assert "/root/.ssh" in caplog.text


def test_a_probe_that_failed_keeps_its_reason_out_of_the_response(panel, caplog):
    panel.ssh_script = lambda host, script, timeout=60: Proc(
        returncode=255, stderr="Permission denied (publickey)")

    with pytest.raises(panel.HTTPException) as exc:
        panel.gpu_status()

    assert exc.value.status_code == 502
    assert exc.value.detail == "could not read the cards on the GPU host"
    assert "Permission denied" not in exc.value.detail
    assert "Permission denied" in caplog.text


def test_a_probe_that_keeps_failing_warns_once(panel, caplog):
    # The dashboard asks every 5 s: a host that is off must cost one line, not
    # twelve a minute and one more with every tab left open.
    panel.probe_cards = lambda: {"host_ok": False, "errors": ["ssh: connect: timed out"]}
    for _ in range(3):
        with pytest.raises(panel.HTTPException):
            panel.gpu_status()
    assert caplog.messages.count("card probe failed: ssh: connect: timed out") == 1

    # A failure after a good probe is news again.
    panel.probe_cards = lambda: {"host_ok": True, "cards": []}
    panel.gpu_status()
    panel.probe_cards = lambda: {"host_ok": False, "errors": ["ssh: connect: timed out"]}
    with pytest.raises(panel.HTTPException):
        panel.gpu_status()
    assert len([m for m in caplog.messages if m.startswith("card probe failed")]) == 2


# --- the models folder is a cached reading ---------------------------------
def test_the_models_folder_is_read_once_per_window(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc("a.gguf\t1\t1\n")

    assert panel.models_on_disk() == [{"id": "a", "size": 1, "mtime": 1}]
    assert panel.models_on_disk() == [{"id": "a", "size": 1, "mtime": 1}]
    assert len(calls) == 1  # /api/status polls every five seconds
    assert panel.models_on_disk(force=True) == [{"id": "a", "size": 1, "mtime": 1}]
    assert len(calls) == 2


def test_a_folder_that_failed_is_remembered_briefly(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    answers = [Proc(returncode=1, stderr="find: '/mnt/models': No such file or directory"),
               Proc("a.gguf\t1\t1\n")]
    calls = []

    def ssh(host, command, timeout=30):
        calls.append(command)
        return answers.pop(0)

    panel.ssh = ssh

    with pytest.raises(RuntimeError):
        panel.models_on_disk()
    # The same 8 s `find` is not paid again on the next poll: a broken mount
    # used to answer every request eight seconds late.
    with pytest.raises(RuntimeError):
        panel.models_on_disk()
    assert len(calls) == 1

    # Half a minute later the folder is read again, and it is there.
    panel.DISK_STATE["at"] -= panel.DISK_FAIL_TTL + 1
    assert panel.models_on_disk() == [{"id": "a", "size": 1, "mtime": 1}]
    assert len(calls) == 2


# --- a reset is not a logout ------------------------------------------------
def test_a_reset_does_not_hand_a_revoked_session_back(panel):
    panel.state["revoked"] = {"nonce": 9999999999}
    panel.state["llama_idle_min"] = 5

    panel.reset_settings("t")

    assert panel.state["llama_idle_min"] == 60
    assert panel.state["revoked"] == {"nonce": 9999999999}


def test_health_says_when_the_router_is_not_answering(panel):
    panel.PROBE_STATE.update({"at": time.time(), "ok": True, "cards": 2})

    def down(*args, **kwargs):
        raise RuntimeError("connection refused")

    panel.llama_request = down
    with pytest.raises(RuntimeError):
        panel.llama_models()
    body = json.loads(panel.health().body)
    assert (body["ok"], body["router_ok"], body["cards"]) == (True, False, 2)

    panel.llama_request = lambda *a, **kw: Reply(200, {"data": [{"id": "m", "status": {"value": "loaded"}}]})
    panel.llama_models()
    assert json.loads(panel.health().body)["router_ok"] is True


def test_the_slow_readings_are_refreshed_off_the_request_path(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models", COMFY_CONTAINER="comfyui")
    calls = []

    def disk(force=False):
        calls.append(("disk", force))
        raise RuntimeError("the folder is gone")

    monkeypatch.setattr(panel, "models_on_disk", disk)
    monkeypatch.setattr(panel, "comfy_state", lambda force=False: calls.append(("comfy", force)) or "running")

    panel.refresh_slow_readings()

    # Both are asked for, and a folder that fails does not stop the next tick.
    # The disk read is not forced: its TTL keeps one SSH per window.
    assert calls == [("disk", False), ("comfy", False)]


# --- what the panel says about itself ---------------------------------------
def fake_request(headers=None):
    """A request with just the headers has_bearer reads."""
    return type("R", (), {"headers": headers or {}})()


def test_the_auto_tick_heartbeat_and_error_are_in_the_status(panel):
    panel.AUTO_TICK.update({"at": 123.0, "error": "TimeoutError: the tick hung", "failures": 2})

    snap = panel.auto_snapshot()

    assert (snap["last_tick_at"], snap["last_tick_error"], snap["tick_failures"]) == (
        123.0, "TimeoutError: the tick hung", 2)
    assert snap["last_tick_age"] is not None


def test_a_failing_consumer_probe_warns_once_and_recovers(panel, caplog):
    # A failing consumer used to log once per 5 s poll: the 30 MB container log
    # rotated in days and took the action history with it.
    stub_probe(panel, gpu_lines=[nvidia_row()])

    def down():
        raise RuntimeError("immich host is down")

    panel.immich_ml_state = down
    with caplog.at_level("WARNING"):
        first = panel.status("t")
        panel.status("t")

    assert first["immich_ml"] == {"error": "Immich ML did not answer"}
    assert sum("immich_ml probe failed" in record.getMessage() for record in caplog.records) == 1

    panel.immich_ml_state = lambda: "running"
    panel.forget_reading("immich_ml")
    with caplog.at_level("INFO"):
        recovered = panel.status("t")
    assert recovered["immich_ml"] == "running"
    assert any("immich_ml probe answers again" in record.getMessage() for record in caplog.records)


def test_metrics_needs_the_bearer_token(panel):
    with pytest.raises(panel.HTTPException) as exc:
        panel.metrics(fake_request())
    assert exc.value.status_code == 401

    response = panel.metrics(fake_request({"authorization": "Bearer token"}))
    assert response.status_code == 200
    assert response.media_type == "text/plain; version=0.0.4; charset=utf-8"


def test_metrics_renders_from_the_last_answer_without_probing(panel):
    stub_probe(panel, gpu_lines=[nvidia_row()])
    panel.gpu_status()
    panel.status("t")

    def no_probe(*args, **kwargs):
        raise AssertionError("the scrape path probed the host")

    panel.ssh = no_probe
    panel.ssh_script = no_probe
    body = panel.metrics_text()

    assert 'gpu_panel_probe_up{reason="ok"} 1' in body
    assert 'gpu_panel_gpu_utilization_ratio{gpu="GPU-1111-2222",vendor="nvidia",index="0"} 0' in body
    assert "gpu_panel_state_writable 1" in body
    assert "gpu_panel_consumer_up" in body
    assert body.endswith("\n")


def test_metrics_drops_the_card_series_after_a_failed_probe(panel):
    stub_probe(panel, gpu_lines=[nvidia_row()])
    panel.gpu_status()
    panel.status("t")

    panel.ssh_script = lambda host, script, timeout=60: Proc(returncode=255)
    with pytest.raises(panel.HTTPException):
        panel.status("t")

    body = panel.metrics_text()
    assert 'gpu_panel_probe_up{reason="ssh"} 0' in body
    assert "gpu_panel_gpu_utilization_ratio{" not in body


def test_a_partial_queue_read_is_unknown_not_idle(monkeypatch, tmp_path):
    # Two numbers per queue: with one line missing, the sum was an undercount
    # and a zero there stopped Immich ML while its job was still running.
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="immich.test")
    panel.ssh_script = lambda host, script, timeout=60: Proc("0 0\n0 0\n0\n")

    assert panel.immich_ml_queue_active() is None

    panel.ssh_script = lambda host, script, timeout=60: Proc("0 1\n2 0\n0 0\n")
    assert panel.immich_ml_queue_active() == 3


def test_power_limits_left_pending_are_saved_and_retried(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)
    panel.state["power_limits"] = {"GPU-a": 175}
    panel.state["power_limits_unapplied"] = {"GPU-a": 175}
    panel.state["gpus_known"] = ["GPU-a", "GPU-b"]
    panel.POWER_RESTORE["running"] = False

    started = []
    monkeypatch.setattr(panel, "restore_power_limits",
                        lambda **kwargs: started.append(kwargs))

    class Immediate:
        def __init__(self, target=None, kwargs=None, **rest):
            self.target, self.kwargs = target, kwargs or {}

        def start(self):
            self.target(**self.kwargs)

    monkeypatch.setattr(panel.threading, "Thread", Immediate)
    panel.retry_power_limits({"gpus": [{"uuid": "GPU-a"}, {"uuid": "GPU-b"}]})

    assert started == [{"attempts": 1, "delay": 0}]
    assert panel.POWER_RESTORE["running"] is True

    started.clear()
    panel.retry_power_limits({"gpus": [{"uuid": "GPU-a"}]})
    assert started == []


def test_the_unapplied_power_limits_are_remembered_on_disk(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "STATE_PATH", str(tmp_path / "auto.json"))
    panel.state["power_limits"] = {"GPU-a": 175, "GPU-b": 150}

    panel._mark_power_pending(["GPU-b"])

    assert panel.state["power_limits_unapplied"] == {"GPU-b": 150}
    saved = json.loads((tmp_path / "auto.json").read_text())
    assert saved["power_limits_unapplied"] == {"GPU-b": 150}
    assert panel.auto_snapshot()["power_limits_unapplied"] == {"GPU-b": 150}


# --- the probe's own contract -----------------------------------------------
def test_the_probe_script_formats_nothing_the_parser_cannot_read(panel):
    fields = panel.GPU_FIELDS.split(",")
    assert len(fields) == len(panel.GPU_KEYS)
    assert len(set(fields)) == len(fields)
    # Every section the parser reads is a marker the script actually prints.
    markers = set(re.findall(r'echo "(@@\w+)"', panel.PROBE_SCRIPT))
    assert {"@@tools", "@@sysfs", "@@nvinfo", "@@gpu", "@@gpu_rc",
            "@@procs", "@@procs_rc", "@@end"} <= markers


def test_the_probe_script_is_valid_shell(panel):
    script = panel.PROBE_SCRIPT.replace("@FIELDS@", panel.GPU_FIELDS)
    result = subprocess.run(["sh", "-n"], input=script, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_the_real_ssh_transport_sends_the_probe(monkeypatch, tmp_path):
    # Every other test stubs ssh_script: a change to the argv or to the base64
    # pipe would break every card on the host with a green suite.
    panel = load(monkeypatch, tmp_path)
    argv = tmp_path / "argv.txt"
    stdin = tmp_path / "stdin.txt"
    fixture = tmp_path / "probe.txt"
    fixture.write_text(probe(
        tools={"nvidia-smi": True},
        sysfs=[{"bdf": "0000:01:00.0", "drm": "card0", "vendor": "0x10de",
                "driver": "nvidia", "name": "Tesla P100"}],
        nvinfo=[{"uuid": "GPU-1111-2222", "bdf": "0000:01:00.0"}],
        gpu_lines=[nvidia_row()],
    ))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "ssh"
    fake.write_text(f"""#!/bin/sh
printf '%s\\n' "$@" > {argv}
cat > {stdin}
cat {fixture}
""")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    cards = panel.probe_cards()["cards"]

    sent = argv.read_text().splitlines()
    assert "--BatchMode=yes" in " ".join(sent) or "BatchMode=yes" in sent
    assert panel.GPU_HOST in sent
    assert sent[-1] == "base64 -d | sh"
    decoded = base64.b64decode(stdin.read_text()).decode()
    assert decoded == panel.PROBE_SCRIPT.replace("@FIELDS@", panel.GPU_FIELDS)
    assert [card["uuid"] for card in cards] == ["GPU-1111-2222"]


def test_util_max_aggregates_across_cards_through_the_parser(panel):
    stub_probe(panel, gpu_lines=[nvidia_row(index="0", uuid="GPU-1", util="0"),
                                 nvidia_row(index="1", uuid="GPU-2", util="55")])
    assert panel.gpu_status()["util_max"] == 55

    stub_probe(panel, gpu_lines=[nvidia_row(index="0", uuid="GPU-1", util="N/A"),
                                 nvidia_row(index="1", uuid="GPU-2", util="0")])
    assert panel.gpu_status()["util_max"] == 0


def test_a_partial_mode_move_keeps_what_did_move(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test",
                 JELLYFIN_HOST="root@jf.test", JELLYFIN_XML="/etc/jellyfin/encoding.xml")
    stub_gpu(panel, card(util="90"))
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    monkeypatch.setattr(panel, "immich_ml", lambda action: {"action": action, "ok": True})
    monkeypatch.setattr(panel, "jellyfin_release_gpu",
                        lambda: (_ for _ in ()).throw(panel.HTTPException(502, "no")))

    panel.auto_tick()

    # The card is not free, but Immich ML really was stopped: the line says both.
    assert panel.state["last_action"] == (
        "LLM in use: Jellyfin still on the card, retrying (moved: Immich ML stopped)")


def test_comfy_release_is_inert_without_an_api(panel):
    # No API means the queue is unknown; stopping would kill a prompt.
    assert panel.COMFY_API is False
    assert panel.comfy_release("idle") is False


# --- mode change vs tick ----------------------------------------------------
def test_set_mode_holds_the_lock_the_tick_respects(panel, monkeypatch):
    seen = []
    monkeypatch.setattr(panel, "_set_mode",
                        lambda mode: seen.append(panel.MODE_LOCK.locked()) or {})
    panel.set_mode("llm", "t")
    assert seen == [True]


def test_a_tick_leaves_the_consumers_alone_while_a_mode_change_runs(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test", COMFY_CONTAINER="comfyui")
    stub_gpu(panel, card(util="90"))
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    calls = []
    panel.immich_ml = lambda action: calls.append(action) or {"ok": True}
    panel.comfy_release = lambda why=None: calls.append("comfy") or True

    panel.MODE_LOCK.acquire()  # what set_mode does for the whole transition
    try:
        panel.auto_tick()
        # The inventory is an observation and still happens; the consumers wait.
        assert panel.state["gpus_known"]
        assert calls == []
        assert panel.state["last_action"] is None
    finally:
        panel.MODE_LOCK.release()

    panel.auto_tick()
    assert "stop" in calls


def test_the_reading_is_forgotten_after_the_action_not_only_before(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    panel.READ_CACHE["immich_ml"] = (time.monotonic(), "running")

    def fake_ssh(host, command, timeout=30):
        # A poll that ran during the SSH re-cached the state being replaced.
        panel.READ_CACHE["immich_ml"] = (time.monotonic(), "running")
        return Proc()

    panel.ssh = fake_ssh

    assert panel.immich_ml("stop")["ok"] is True
    assert "immich_ml" not in panel.READ_CACHE


def test_jellyfin_forgets_its_accelerator_after_the_restart(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, JELLYFIN_HOST="root@jf.test",
                 JELLYFIN_XML="/etc/jellyfin/encoding.xml")

    def fake_script(host, script, timeout=60):
        panel.READ_CACHE["jellyfin_accel"] = (time.monotonic(), "vaapi")
        return Proc()

    panel.ssh_script = fake_script

    assert panel.jellyfin_set_accel("nvenc")["accel"] == "nvenc"
    assert "jellyfin_accel" not in panel.READ_CACHE


def test_a_process_on_a_card_with_unknown_util_is_busy(panel):
    # MIG and some APUs never report a utilization percentage; a process holding
    # VRAM is the proof that the card is in use.
    stub_probe(panel, gpu_lines=[nvidia_row(util="N/A")],
               proc_lines=["GPU-1111-2222, 4242, python3, 1024"])

    gpu = panel.gpu_status()

    assert gpu["util_max"] == 0
    assert gpu["busy"] is True
    assert panel.card_is_busy() is True

    stub_probe(panel, gpu_lines=[nvidia_row(util="N/A")])
    assert panel.gpu_status()["busy"] is False


def test_an_unknown_util_with_a_process_does_not_count_as_idle(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)
    stub_gpu(panel, card(util="N/A", processes=[{"pid": "1", "name": "python", "mem_mib": 10}]))
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    panel.last_busy = time.time() - 7200
    unloaded = []
    monkeypatch.setattr(panel, "llama_unload_all", lambda: unloaded.append(1) or [])

    panel.auto_tick()
    panel.auto_tick()

    assert unloaded == []


# --- audit ring -------------------------------------------------------------
def test_actions_are_kept_in_a_bounded_ring(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "STATE_PATH", str(tmp_path / "auto.json"))
    for n in range(panel.ACTION_HISTORY + 5):
        panel.record_action(f"action {n}")

    history = panel.state["actions"]
    assert len(history) == panel.ACTION_HISTORY
    assert history[-1]["text"] == f"action {panel.ACTION_HISTORY + 4}"
    assert history[0]["text"] == "action 5"
    assert panel.state["last_action"] == f"action {panel.ACTION_HISTORY + 4}"
    saved = json.loads((tmp_path / "auto.json").read_text())
    assert saved["actions"] == history


def test_the_action_ring_survives_a_reload(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "STATE_PATH", str(tmp_path / "auto.json"))
    panel.record_action("power limits restored: GPU 0 = 175 W")
    panel.state["actions"] = []

    panel.load_state()

    assert panel.state["actions"][-1]["text"] == "power limits restored: GPU 0 = 175 W"
    assert panel.auto_snapshot()["recent_actions"][-1]["text"] == "power limits restored: GPU 0 = 175 W"


def test_a_hand_edited_action_is_dropped(panel):
    clean = panel.clean_state({"actions": [
        "not an action",
        {"text": "no moment"},
        {"at": "x", "ts": "soon", "text": "bad ts"},
        {"at": "2026-12-03 07:00:00", "ts": 1.0, "text": "kept"},
    ]})
    assert [entry["text"] for entry in clean["actions"]] == ["kept"]


def test_a_comma_in_a_card_name_does_not_drop_the_card(panel):
    row = nvidia_row(name="Tesla P100, 16GB")
    stub_probe(panel, gpu_lines=[row])

    card = panel.gpu_status()["gpus"][0]

    assert card["name"] == "Tesla P100, 16GB"
    # The fields after the name are still where they belong.
    assert (card["power_limit"], card["pcie_width"]) == ("175.00", "16")


def test_a_comma_in_a_process_name_does_not_drop_the_process(panel):
    stub_probe(panel, gpu_lines=[nvidia_row()],
               proc_lines=["GPU-1111-2222, 4242, python,worker, 1024"])

    proc = panel.gpu_status()["gpus"][0]["processes"][0]

    assert (proc["pid"], proc["name"], proc["mem_mib"]) == ("4242", "python,worker", 1024)


# --- the Unsloth Qwen4 layout ------------------------------------------------
QWEN = "Qwen4-35B-A3B-UD-IQ4_XS"
QWEN_WEIGHTS = 22011707392
QWEN_ENGRAM = 12348030976
QWEN_MMPROJ = 931145888


def find_line(path, size, mtime=1700000000, ident="0:1"):
    return f"{path}\t{size}\t{mtime}\t{ident}"


def qwen_tree(root="/var/lib/llama/models/qwen4"):
    return [
        find_line(f"{root}/{QWEN}-00001-of-00002.gguf", QWEN_WEIGHTS, 1793230206, "8:10"),
        find_line(f"{root}/engram-IQ4_NL.gguf", QWEN_ENGRAM, 1793230000, "8:11"),
        find_line(f"{root}/mmproj-F16.gguf", QWEN_MMPROJ, 1793230000, "8:12"),
        find_line(f"{root}/.cache/huggingface/x.gguf", 1, 1793230000, "8:13"),
    ]


def test_the_qwen4_folder_is_one_complete_model(monkeypatch, tmp_path):
    # Weights (part 1) + engram + vision projector. The engram is the file that
    # would have been part 2 in a normal split: the quant is complete, and the
    # engram is not a model of its own.
    panel = load(monkeypatch, tmp_path,
                 LLAMA_MODELS_DIR="/mnt/data/models,/var/lib/llama/models/qwen4")
    panel.ssh = lambda host, command, timeout=30: Proc("\n".join(qwen_tree()) + "\n")

    models = panel.models_on_disk()

    # The second root is the quant folder itself, so its id has no prefix.
    assert [m["id"] for m in models] == [QWEN]
    row = models[0]
    assert row["size"] == QWEN_WEIGHTS
    assert row["parts"] == {"have": [1], "of": 2, "complete": True}
    assert (row["engram"], row["engram_size"]) == (True, QWEN_ENGRAM)
    assert (row["vision"], row["mmproj_size"]) == (True, QWEN_MMPROJ)
    assert row["path"].endswith("-00001-of-00002.gguf")


def test_the_shard_suffix_crosses_to_the_preset_name(panel):
    assert panel.model_key(f"qwen4/{QWEN}-00001-of-00002.gguf") == QWEN.lower()
    assert panel.model_key(f"{QWEN}-00002-of-00002") == QWEN.lower()
    assert panel.model_key("../qwen4/" + QWEN) == QWEN.lower()


def test_two_roots_send_one_find_with_both_paths(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path,
                 LLAMA_MODELS_DIR="/mnt/data/models, /var/lib/llama/models/qwen4")
    seen = []
    panel.ssh = lambda host, command, timeout=30: seen.append(command) or Proc()

    panel.models_on_disk()

    assert len(seen) == 1
    assert "/mnt/data/models" in seen[0]
    assert "/var/lib/llama/models/qwen4" in seen[0]


def test_a_symlink_and_its_target_are_listed_once(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path,
                 LLAMA_MODELS_DIR="/mnt/data/models,/var/lib/llama/models")
    lines = [
        find_line("/mnt/data/models/Swift.gguf", 2048, ident="9:1"),
        find_line("/var/lib/llama/models/Swift.gguf", 2048, ident="9:1"),
        find_line("/var/lib/llama/models/qwen4/engram-IQ4_NL.gguf", 10, ident="9:2"),
    ]
    panel.ssh = lambda host, command, timeout=30: Proc("\n".join(lines) + "\n")

    assert [m["id"] for m in panel.models_on_disk()] == ["Swift"]


def test_a_real_split_is_complete_and_a_lone_part_is_not(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    pair = [
        find_line("/mnt/models/q/x-00001-of-00002.gguf", 10, ident="1:1"),
        find_line("/mnt/models/q/x-00002-of-00002.gguf", 10, ident="1:2"),
    ]
    panel.ssh = lambda host, command, timeout=30: Proc("\n".join(pair) + "\n")
    assert panel.models_on_disk()[0]["parts"] == {"have": [1, 2], "of": 2, "complete": True}

    panel.DISK_STATE["at"] = 0
    panel.ssh = lambda host, command, timeout=30: Proc(pair[0] + "\n")
    assert panel.models_on_disk()[0]["parts"] == {"have": [1], "of": 2, "complete": False}


def test_a_failed_root_keeps_the_rows_the_other_printed(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path,
                 LLAMA_MODELS_DIR="/mnt/data/models,/var/lib/llama/models/qwen4")
    panel.ssh = lambda host, command, timeout=30: Proc(
        find_line("/mnt/data/models/Swift.gguf", 2048) + "\n",
        returncode=1, stderr="find: '/var/lib/llama/models/qwen4': Permission denied")

    assert [m["id"] for m in panel.models_on_disk()] == ["Swift"]
    assert panel.DISK_STATE["partial"] is True


def test_a_timeout_keeps_the_rows_it_printed(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")

    def fake_run(cmd, timeout=30, **kwargs):
        return panel.subprocess.CompletedProcess(
            cmd, 124, find_line("/mnt/models/big.gguf", 10) + "\n", "timed out after 8s")

    monkeypatch.setattr(panel.subprocess, "run", fake_run)

    assert [m["id"] for m in panel.models_on_disk()] == ["big"]
    assert panel.DISK_STATE["partial"] is True


def test_the_public_filter_hides_the_row_but_counts_it(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models",
                 LLAMA_PUBLIC_MODELS=QWEN)
    stub_gpu(panel, card())
    panel.llama_models = lambda: [{"id": QWEN, "status": "loaded"},
                                  {"id": "Secret-70B", "status": "unloaded"}]
    panel.ssh = lambda host, command, timeout=30: Proc(
        find_line(f"/mnt/models/{QWEN}-00001-of-00002.gguf", 10) + "\n"
        + find_line("/mnt/models/Secret-70B.gguf", 10, ident="2:2") + "\n")

    status = panel.status("t")

    assert [m["id"] for m in status["disk_models"]] == [QWEN]
    assert status["disk_counts"]["hidden"] == 1
    assert [m["id"] for m in status["llama"]] == [QWEN]
    assert status["llama_counts"]["hidden"] == 1
    assert status["models_dir"] == "/mnt/models"


def test_a_top_level_symlink_does_not_win_over_the_real_shard(monkeypatch, tmp_path):
    # The operator symlinked the weights into the scanned folder; the real file
    # is in the quant folder. The row must keep the shard name so `parts` and
    # the engram attachment still exist, not lose them to the convenience link.
    panel = load(monkeypatch, tmp_path,
                 LLAMA_MODELS_DIR="/mnt/data/models,/var/lib/llama/models/qwen4")
    lines = [
        find_line(f"/mnt/data/models/{QWEN}.gguf", QWEN_WEIGHTS, ident="8:10"),
        find_line(f"/var/lib/llama/models/qwen4/{QWEN}-00001-of-00002.gguf", QWEN_WEIGHTS,
                  ident="8:10"),
        find_line("/var/lib/llama/models/qwen4/engram-IQ4_NL.gguf", QWEN_ENGRAM, ident="8:11"),
    ]
    panel.ssh = lambda host, command, timeout=30: Proc("\n".join(lines) + "\n")

    row = panel.models_on_disk()[0]

    assert row["id"] == QWEN
    assert row["parts"] == {"have": [1], "of": 2, "complete": True}
    assert row["engram"] is True


def test_two_projectors_in_one_folder_do_not_add_up(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    lines = [
        find_line("/mnt/models/Swift.gguf", 10, ident="1:1"),
        find_line("/mnt/models/mmproj-Q8_0.gguf", 100, ident="1:2"),
        find_line("/mnt/models/mmproj-F16.gguf", 200, ident="1:3"),
    ]
    panel.ssh = lambda host, command, timeout=30: Proc("\n".join(lines) + "\n")

    row = panel.models_on_disk()[0]

    assert row["vision"] is True
    assert "mmproj_size" not in row  # ambiguous, not 300


# --- the bytes a timeout hands back -----------------------------------------
def test_a_timed_out_command_is_text_not_bytes(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)

    def fake_run(cmd, timeout=30, **kwargs):
        raise panel.subprocess.TimeoutExpired(cmd, timeout, output=b"@@tools\n",
                                              stderr=b"timed out after 8s")

    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    done = panel.run(["ssh"], timeout=1)

    # TimeoutExpired carries bytes even under text=True; every caller compares
    # these with strings.
    assert (done.returncode, done.stdout, done.stderr) == (
        124, "@@tools\n", "timed out after 8s")


def test_a_wedged_card_host_is_a_probe_failure_not_a_crash(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)

    def fake_run(cmd, timeout=30, **kwargs):
        raise panel.subprocess.TimeoutExpired(cmd, timeout, output=b"", stderr=b"hang")

    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    probe = panel.probe_cards()

    assert probe["host_ok"] is False and probe["reason"] == "ssh"
    assert probe["errors"] and isinstance(probe["errors"][0], str)


def test_an_unserialisable_state_is_visible_and_failed(tmp_path, monkeypatch):
    panel = load(monkeypatch, tmp_path)
    monkeypatch.setattr(panel, "STATE_PATH", str(tmp_path / "auto.json"))
    panel.state["bad"] = {1, 2}  # a set is not JSON

    panel.save_state()

    assert panel.STATE_WRITABLE is False
    assert panel.STATE_SAVE_FAILURES == 1


def test_the_state_backup_holds_no_more_than_the_live_file(tmp_path, monkeypatch):
    panel = load(monkeypatch, tmp_path)
    target = tmp_path / "auto.json"
    monkeypatch.setattr(panel, "STATE_PATH", str(target))

    panel.save_state()
    panel.save_state()
    backup = tmp_path / "auto.json.bak"

    assert oct(backup.stat().st_mode & 0o777) == "0o600"


def test_an_inode_of_zero_is_not_an_identity(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    lines = [find_line(f"/mnt/models/{name}.gguf", 10, ident="0:0") for name in ("a", "b", "c")]
    panel.ssh = lambda host, command, timeout=30: Proc("\n".join(lines) + "\n")

    assert sorted(m["id"] for m in panel.models_on_disk()) == ["a", "b", "c"]


def test_a_row_outside_every_root_is_not_a_model(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    panel.ssh = lambda host, command, timeout=30: Proc(
        find_line("/elsewhere/x.gguf", 10) + "\n")

    assert panel.models_on_disk() == []


def test_a_record_cut_by_the_deadline_is_dropped(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    panel.ssh = lambda host, command, timeout=30: Proc(
        find_line("/mnt/models/big.gguf", 10) + "\n/mnt/models/q/Swif",
        returncode=124, stderr="timed out")

    assert [m["id"] for m in panel.models_on_disk()] == ["big"]


def test_a_model_named_engram_is_a_model(monkeypatch, tmp_path):
    # Only the `engram-<quant>` component is folded; a model whose name
    # contains "Engram" is not swallowed.
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/mnt/models")
    panel.ssh = lambda host, command, timeout=30: Proc(
        find_line("/mnt/models/engram/Qwen3-Engram-8B.gguf", 10) + "\n")

    assert [m["id"] for m in panel.models_on_disk()] == ["engram/Qwen3-Engram-8B"]


def test_metrics_are_not_blind_without_a_dashboard(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)
    stub_gpu(panel, card(util="55"))
    panel.PROBE_STATE.update({"ok": True, "cards": 1, "reason": "ok"})

    panel.observe_cards()
    body = panel.metrics_text()

    assert "gpu_panel_gpu_utilization_ratio{" in body
    assert "gpu_panel_auto_enabled 1" in body


# --- one consumer transition at a time --------------------------------------
def test_a_manual_action_does_not_wait_forever_for_the_tick(panel, monkeypatch):
    monkeypatch.setattr(panel, "MODE_LOCK_TIMEOUT", 0.1)
    monkeypatch.setattr(panel, "comfy", lambda action: {"action": action, "ok": True})
    panel.MODE_LOCK.acquire()
    try:
        with pytest.raises(panel.HTTPException) as exc:
            panel.comfy_action("start", "t")
        assert exc.value.status_code == 503
    finally:
        panel.MODE_LOCK.release()

    assert panel.comfy_action("start", "t")["ok"] is True


def test_set_mode_answers_busy_instead_of_queueing(panel, monkeypatch):
    monkeypatch.setattr(panel, "MODE_LOCK_TIMEOUT", 0.1)
    panel.MODE_LOCK.acquire()
    try:
        with pytest.raises(panel.HTTPException) as exc:
            panel.set_mode("llm", "t")
        assert exc.value.status_code == 503
    finally:
        panel.MODE_LOCK.release()


def test_the_gate_releases_after_a_failed_transition(panel):
    with pytest.raises(RuntimeError):
        with panel.mode_gate():
            raise RuntimeError("boom")

    assert panel.MODE_STATE["busy"] is False
    assert panel.MODE_LOCK.acquire(blocking=False) is True
    panel.MODE_LOCK.release()


def test_the_status_says_a_transition_is_running(panel):
    panel.MODE_STATE.update({"busy": True, "since": 1.0})
    try:
        assert panel.auto_snapshot()["mode_busy"] is True
    finally:
        panel.MODE_STATE.update({"busy": False, "since": 0.0})


# --- who the proxy is, and what it may claim --------------------------------
def test_a_cidr_proxy_is_trusted_from_the_bridge(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, TRUSTED_PROXIES="172.19.0.0/16")
    peer = types.SimpleNamespace(host="172.19.0.1")
    req = request(client=peer, headers={"x-forwarded-for": "203.0.113.9, 172.19.0.1"})

    assert panel.client_key(req) == "203.0.113.9"


def test_a_malformed_forwarded_hop_falls_back_to_the_peer(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, TRUSTED_PROXIES="172.19.0.0/16")
    peer = types.SimpleNamespace(host="172.19.0.1")

    assert panel.client_key(request(client=peer, headers={"x-forwarded-for": "not-an-ip"})) \
        == "172.19.0.1"


def test_an_untrusted_peer_cannot_claim_https(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)
    peer = types.SimpleNamespace(host="192.168.10.95")
    req = request(client=peer, headers={"x-forwarded-proto": "https"})

    assert panel.is_https(req) is False


def test_a_trusted_peer_can_claim_https_and_the_first_value_wins(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, TRUSTED_PROXIES="192.168.10.4")
    peer = types.SimpleNamespace(host="192.168.10.4")
    req = request(client=peer, headers={"x-forwarded-proto": "https, http"})

    assert panel.is_https(req) is True


def test_a_proxy_secret_is_the_trust_anchor_from_the_bridge(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, PROXY_SECRET="s3cret")
    peer = types.SimpleNamespace(host="172.19.0.1")
    req = request(client=peer, headers={"x-panel-proxy-token": "s3cret",
                                        "x-forwarded-proto": "https"})

    assert panel.is_trusted_proxy(req) is True
    assert panel.is_https(req) is True
    assert panel.is_trusted_proxy(request(client=peer)) is False


# --- the power retry does not storm ----------------------------------------
def test_two_ticks_do_not_start_two_restores(panel, monkeypatch):
    panel.state["power_limits_unapplied"] = {"uuid:x": 175}
    panel.state["power_limits"] = {"uuid:x": 175}
    started = []
    monkeypatch.setattr(panel, "_start_restore", lambda **kwargs: started.append(kwargs) or True)

    panel.retry_power_limits({"gpus": [{"uuid": "GPU-a"}]})
    panel.POWER_RETRY["next"] = 0.0
    panel.POWER_RESTORE["running"] = True
    panel.retry_power_limits({"gpus": [{"uuid": "GPU-a"}]})

    assert len(started) == 1


def test_a_stale_power_key_stops_after_the_backoff(panel, monkeypatch):
    panel.state["power_limits_unapplied"] = {"uuid:gone": 175}
    panel.state["power_limits"] = {"uuid:gone": 175}
    started = []
    monkeypatch.setattr(panel, "_start_restore", lambda **kwargs: started.append(kwargs) or True)

    for _ in range(panel.POWER_GIVE_UP + 3):
        panel.POWER_RETRY["next"] = 0.0
        panel.POWER_RESTORE["running"] = False
        panel.retry_power_limits({"gpus": [{"uuid": "GPU-a"}]})

    assert len(started) == panel.POWER_GIVE_UP


def test_the_restore_uses_the_cards_the_tick_supplied(panel, monkeypatch):
    calls = []
    monkeypatch.setattr(panel, "gpu_status", lambda: calls.append(1) or {"gpus": []})

    panel._restore_power_limits([], 0, 1, cards=[{"uuid": "GPU-a", "index": "0"}])

    assert calls == []


def test_a_repeated_power_failure_is_one_action_line(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "STATE_PATH", str(tmp_path / "auto.json"))
    panel._record_power_once("power limits: 1 card(s) not applied")
    panel._record_power_once("power limits: 1 card(s) not applied")

    assert len(panel.state["actions"]) == 1


def test_the_tick_publishes_busy_while_it_runs(panel, monkeypatch):
    seen = {}
    monkeypatch.setattr(panel, "_auto_tick", lambda: seen.update(dict(panel.MODE_STATE)))

    panel.auto_tick()

    assert seen["busy"] is True and seen["operation"] == "auto tick"
    assert panel.MODE_STATE["busy"] is False


def test_status_reports_the_transition_holder(panel):
    stub_gpu(panel, card())
    panel.llama_models = lambda: []
    panel.MODE_STATE.update({"busy": True, "since": time.time() - 5,
                             "operation": "mode llm", "mode": "llm"})
    try:
        busy = panel.status("t")["busy"]
    finally:
        panel.MODE_STATE.update({"busy": False, "since": 0.0,
                                 "operation": None, "mode": None})

    assert busy["operation"] == "mode llm"
    assert busy["mode"] == "llm"
    assert busy["seconds"] >= 0
    assert busy["power_restore"] is False


def test_a_second_transition_is_told_who_holds_the_lock(panel, monkeypatch):
    monkeypatch.setattr(panel, "MODE_LOCK_TIMEOUT", 0.05)
    panel.MODE_STATE.update({"busy": True, "since": time.time(), "operation": "mode llm"})
    panel.MODE_LOCK.acquire()
    try:
        with pytest.raises(panel.HTTPException) as exc:
            panel.set_mode("media", "t")
    finally:
        panel.MODE_LOCK.release()
        panel.MODE_STATE.update({"busy": False, "since": 0.0, "operation": None})

    assert exc.value.status_code == 503
    assert "mode llm is already running" in exc.value.detail
    assert exc.value.headers["Retry-After"] == "5"


# --- the log tail is cached, redacted and not a cross-site lever ------------
def test_the_log_tail_is_cached_for_five_seconds(panel, monkeypatch):
    calls = []
    monkeypatch.setattr(panel, "llama_logs", lambda lines=200: calls.append(lines) or ["a"])

    first = panel.llama_log_tail(50)
    second = panel.llama_log_tail(50)
    assert first == second == ["a"]
    assert len(calls) == 1

    panel.llama_log_tail(100)  # another size is another tail
    assert len(calls) == 2


def test_a_hidden_model_is_redacted_from_the_tail(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_PUBLIC_MODELS="qwen4")

    out = panel.redact_log([
        "/var/lib/llama/models/Secret-70B.gguf loaded",
        "/var/lib/llama/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS.gguf loaded",
    ])

    assert out[0] == "[hidden model] loaded"
    assert "Qwen4-35B-A3B-UD-IQ4_XS.gguf" in out[1]
    # A component is not a model: its path stays readable for debugging.
    kept = panel.redact_log(["/x/mmproj-F16.gguf and /x/engram-IQ4_NL.gguf"])
    assert kept == ["/x/mmproj-F16.gguf and /x/engram-IQ4_NL.gguf"]


def test_cross_site_log_gets_are_not_the_scripts_credential(panel):
    cross = request(headers={"sec-fetch-site": "cross-site"})
    with pytest.raises(panel.HTTPException) as exc:
        panel.require_same_origin(cross, "admin")
    assert exc.value.status_code == 403
    # A bearer token is the script's own credential: it stays exempt.
    assert panel.require_same_origin(cross, "token") == "token"
    assert panel.require_same_origin(request(headers={"sec-fetch-site": "same-origin"}),
                                     "admin") == "admin"


# --- one model, several names ----------------------------------------------
def test_the_family_key_ignores_the_quant_tag(panel):
    assert panel.family_key("Qwen4-35B-A3B-UD-IQ4_XS") == "qwen4-35b-a3b"
    assert panel.family_key("Qwen4-35B-A3B-IQ4_XS") == "qwen4-35b-a3b"
    assert panel.family_key("Qwen4-35B-A3B-Uncensored-IQ4_XS") == "qwen4-35b-a3b-uncensored"


def test_a_ud_tagged_file_matches_its_public_preset(panel):
    disk = [{"id": "qwen4/Qwen4-35B-A3B-UD-IQ4_XS", "size": 1, "mtime": 1}]

    row = panel.disk_models_view(disk, [{"id": "Qwen4-35B-A3B-IQ4_XS", "status": "loaded"}])[0]

    assert (row["served"], row["loaded"], row["matched"]) == (True, True, "family")


def test_a_hardlink_alias_is_a_key(panel):
    disk = [{"id": "a/Swift", "size": 1, "mtime": 1, "aliases": ["b/Swift-copy.gguf"]}]

    row = panel.disk_models_view(disk, [{"id": "Swift-copy", "status": "loaded"}])[0]

    assert (row["served"], row["loaded"]) == (True, True)


def test_a_folder_named_preset_marks_the_file(panel):
    disk = [{"id": "qwen4/Qwen4-35B-A3B-UD-IQ4_XS", "size": 1, "mtime": 1}]

    row = panel.disk_models_view(disk, [{"id": "qwen4", "status": "unloaded"}])[0]

    assert row["served"] is True


def test_the_public_filter_ignores_the_folder_prefix(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_PUBLIC_MODELS="qwen4")

    assert panel.public_model({"id": "qwen4/Secret-70B"}) is False
    assert panel.public_model({"id": "qwen4/Qwen4-35B-A3B-UD-IQ4_XS"}) is True


def test_two_roots_with_the_same_relative_id_are_two_rows(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, LLAMA_MODELS_DIR="/r1,/r2")
    lines = [find_line("/r1/a.gguf", 10, ident="1:1"),
             find_line("/r2/a.gguf", 20, ident="1:2")]
    panel.ssh = lambda host, command, timeout=30: Proc("\n".join(lines) + "\n")

    rows = panel.models_on_disk()

    assert [(row["id"], row["root"]) for row in rows] == [("a", "/r1"), ("a", "/r2")]


def test_two_tabs_do_not_fetch_the_same_tail_twice(panel, monkeypatch):
    calls = []
    release = threading.Event()

    def slow(lines=200):
        calls.append(lines)
        release.wait(2)
        return ["line"]

    monkeypatch.setattr(panel, "llama_logs", slow)
    started = threading.Thread(target=lambda: panel.llama_log_tail(40))
    started.start()
    for _ in range(100):
        if calls:
            break
        time.sleep(0.01)
    second = threading.Thread(target=lambda: panel.llama_log_tail(40))
    second.start()
    release.set()
    started.join(2)
    second.join(2)

    assert calls == [40]


def test_the_leftmost_forwarded_hop_is_never_the_client(monkeypatch, tmp_path):
    # An append-style proxy adds the address it saw at the end; a client that
    # writes its own XFF must not get a fresh throttle bucket per guess.
    panel = load(monkeypatch, tmp_path, TRUSTED_PROXIES="172.19.0.0/16")
    peer = types.SimpleNamespace(host="172.19.0.1")
    req = request(client=peer,
                  headers={"x-forwarded-for": "10.9.9.9, 203.0.113.9, 172.19.0.1"})

    assert panel.client_key(req) == "203.0.113.9"


# --- regression tests from the 2026-12 audit --------------------------------
def test_a_non_finite_idle_timestamp_is_dropped(monkeypatch, tmp_path):
    (tmp_path / "auto.json").write_text(json.dumps({"last_busy": "inf"}))
    panel = load(monkeypatch, tmp_path)

    panel.load_state()

    assert panel.state["last_busy"] is None
    assert isinstance(panel.auto_snapshot()["idle_seconds"], int)


def test_a_non_finite_reading_is_not_a_number(panel):
    assert panel._tidy("nan") == "N/A"
    assert panel._tidy("inf") == "N/A"
    assert panel.as_number("nan", None) is None
    assert panel.as_number("inf", 7) == 7


def test_a_login_check_from_a_new_address_does_not_create_a_bucket(panel):
    panel.LOGIN_FAILURES.clear()
    for n in range(100):
        assert panel.login_throttled(f"2001:db8::{n}") is False

    assert panel.LOGIN_FAILURES == {}


def test_the_login_failure_map_is_bounded(panel, monkeypatch):
    panel.LOGIN_FAILURES.clear()
    monkeypatch.setattr(panel, "LOGIN_MAX_KEYS", 16)
    for n in range(100):
        panel.login_failed(f"2001:db8::{n}")

    assert len(panel.LOGIN_FAILURES) <= 16


def test_an_expired_login_bucket_is_forgotten(panel, monkeypatch):
    panel.LOGIN_FAILURES.clear()
    monkeypatch.setattr(panel, "LOGIN_WINDOW", 10)
    panel.LOGIN_FAILURES["old"] = [time.time() - 11]

    assert panel.login_throttled("old") is False
    assert "old" not in panel.LOGIN_FAILURES


def test_a_router_answer_that_is_not_json_is_a_502(panel):
    class NotJson(Reply):
        def json(self):
            raise ValueError("not json")

    panel.llama_request = lambda *a, **kw: NotJson(200)

    with pytest.raises(panel.HTTPException) as exc:
        panel.llama_load_api({}, "t")
    assert exc.value.status_code == 502

    with pytest.raises(panel.HTTPException) as exc:
        panel.llama_unload("t")
    assert exc.value.status_code == 502


def test_an_eight_digit_pci_address_matches_the_four_digit_bus(panel):
    stub_probe(
        panel,
        gpu_lines=[nvidia_row(uuid="GPU-1111-2222")],
        sysfs=[{"bdf": "0000:01:00.0", "drm": "card0", "vendor": "0x10de", "driver": "nvidia"}],
        nvinfo=[{"uuid": "GPU-1111-2222", "bdf": "00000000:01:00.0"}],
    )
    cards = panel.gpu_status()["gpus"]

    assert len(cards) == 1
    assert (cards[0]["pci"], cards[0]["bus_visible"]) == ("0000:01:00.0", True)


def test_a_headless_bus_is_not_a_card_off_the_bus(panel):
    stub_probe(
        panel,
        gpu_lines=[nvidia_row(uuid="GPU-1111-2222")],
        sysfs=[],
        nvinfo=[{"uuid": "GPU-1111-2222", "bdf": "0000:01:00.0"}],
    )
    card = panel.gpu_status()["gpus"][0]

    assert card["bus_visible"] is None


def test_a_nvidia_smi_that_fails_for_another_reason_is_not_a_blind_card(panel):
    stub_probe(
        panel,
        sysfs=[{"bdf": "0000:01:00.0", "drm": "card0", "vendor": "0x10de", "driver": "nvidia",
                "name": "Tesla P100 PCIe 16GB"}],
        nvinfo=[{"uuid": "GPU-1111-2222", "bdf": "0000:01:00.0"}],
        gpu_lines=[],
        gpu_rc="9",
    )
    probe = panel.probe_cards()

    assert probe["cards"][0]["driver_visible"] is None
    assert any("exited 9" in error for error in probe["errors"])


def test_a_host_without_nvidia_smi_is_not_a_driver_failure(panel):
    stub_probe(
        panel,
        tools={"nvidia-smi": False},
        sysfs=[{"bdf": "0000:03:00.0", "drm": "card0", "vendor": "0x1002", "driver": "amdgpu",
                "name": "Radeon RX 7900 XTX"}],
        gpu_rc="127",
    )
    probe = panel.probe_cards()

    assert probe["errors"] == []
    assert probe["cards"][0]["driver_visible"] is True


def test_a_legacy_index_limit_is_filed_under_the_card(panel):
    cards = [card(index="0", power_limit="175.00")]
    panel.state["power_limits"] = {"0": 150}
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()

    left = panel._restore_power_limits(["0"], 0, 1, cards)

    assert calls == ["nvidia-smi -i 0 -pl 150"]
    assert left == []
    assert panel.state["power_limits"] == {"uuid:GPU-aaaa-bbbb": 150}


def test_a_migrated_limit_follows_the_card_to_another_slot(panel):
    first = card(index="0", power_limit="175.00")
    panel.state["power_limits"] = {"0": 150}
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()
    panel._restore_power_limits(["0"], 0, 1, [first])

    # The same card now enumerates second, and another card took slot 0.
    cards = [card(index="0", uuid="GPU-bbbb", power_limit="200"),
             card(index="1", power_limit="200")]
    panel._restore_power_limits(["uuid:GPU-aaaa-bbbb"], 0, 2, cards)

    assert calls == ["nvidia-smi -i 0 -pl 150", "nvidia-smi -i 1 -pl 150"]


def test_a_shared_limit_runs_when_another_card_is_not_at_the_saved_value(panel):
    amd = dict(vendor="amd", setter="rocm-smi", power_per_card=False,
               power_min="150", power_max="300")
    cards = [card(index="0", uuid="GPU-aaaa", power_limit="200", **amd),
             card(index="1", uuid="GPU-bbbb", power_limit="250", **amd)]
    panel.state["power_limits"] = {"uuid:GPU-aaaa": 200, "uuid:GPU-bbbb": 200}
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()

    left = panel._restore_power_limits(list(panel.state["power_limits"]), 0, 1, cards)

    assert calls == ["rocm-smi --setpoweroverdrive 200"]
    assert left == []


def test_a_shared_factory_failure_keeps_its_saved_limits(panel, monkeypatch):
    nvidia = {"index": "0", "uuid": "GPU-a", "vendor": "nvidia", "setter": "nvidia-smi",
              "power_per_card": True, "power_default": "250", "power_min": "100", "power_max": "250"}
    amd = {"index": "1", "uuid": "GPU-b", "vendor": "amd", "setter": "rocm-smi",
           "power_per_card": False, "power_default": "200", "power_min": "100", "power_max": "250"}
    monkeypatch.setattr(panel, "gpu_status", lambda: {"gpus": [nvidia, amd]})
    monkeypatch.setattr(panel, "_apply_power", lambda planned: [
        {"index": "0", "key": panel.limit_key(nvidia), "ok": True},
        {"index": "1", "key": panel.limit_key(amd), "ok": False},
    ])
    panel.state["power_limits"] = {panel.limit_key(nvidia): 150, panel.limit_key(amd): 180}

    panel._power_factory()

    assert panel.limit_key(nvidia) not in panel.state["power_limits"]
    assert panel.limit_key(amd) in panel.state["power_limits"]


def test_a_load_that_lands_during_the_tick_is_not_unloaded(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path)
    stub_gpu(panel, card(util="0"))
    panel.state["llama_idle_min"] = 1
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    panel.last_busy = time.time() - 3600
    panel.idle_hits = 1

    def loaded_while_reading():
        panel.last_busy = time.time()
        return False

    panel.card_is_busy = loaded_while_reading
    panel.llama_unload_all = lambda: pytest.fail("unloaded a model loaded during the tick")

    panel.auto_tick()


def test_a_consumer_that_restarts_behind_the_panel_is_moved_again(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    stub_gpu(panel, card(util="90"))
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    monkeypatch.setattr(panel, "llm_blocked", True)
    calls = []
    monkeypatch.setattr(panel, "immich_ml_state", lambda: "running")
    monkeypatch.setattr(panel, "immich_ml", lambda action: calls.append(action) or {"ok": True})

    panel.auto_tick()

    assert calls == ["stop"]


def test_a_half_read_immich_queue_is_not_an_idle_one(monkeypatch, tmp_path):
    panel = load(monkeypatch, tmp_path, IMMICH_HOST="root@immich.test")
    monkeypatch.setattr(panel, "ssh_script", lambda host, script, **kw: Proc(
        "0 0\n0 0\n(error) NOAUTH Authentication required. 0 0\n"))

    assert panel.immich_ml_queue_active() is None


def test_a_jellyfin_path_with_spaces_is_quoted(panel, monkeypatch):
    monkeypatch.setattr(panel, "JELLYFIN", True)
    monkeypatch.setattr(panel, "JELLYFIN_XML", "/config dir/encoding.xml")
    seen = []

    def fake_ssh(host, command, timeout=30):
        seen.append(command)
        return Proc("vaapi\n")

    monkeypatch.setattr(panel, "ssh", fake_ssh)
    panel.jellyfin_accel()

    assert "'/config dir/encoding.xml'" in seen[0]


def test_a_non_finite_saved_power_limit_is_dropped(panel):
    # `int(float("inf"))` raised OverflowError, which the type-only handler
    # missed; one hand-edited value took `/api/status` down.
    clean = panel.clean_state({"power_limits": {"uuid:GPU-1": "inf", "uuid:GPU-2": 150}})
    assert clean["power_limits"] == {"uuid:GPU-2": 150}


def test_a_non_finite_integer_state_value_is_dropped(panel):
    clean = panel.clean_state({
        "llama_idle_min": "inf",
        "gpus_seq": "1e400",
        "revoked": {"nonce": "inf"},
    })
    assert "llama_idle_min" not in clean
    assert "gpus_seq" not in clean
    assert clean["revoked"] == {}


def test_an_overflowing_timer_is_refused(panel):
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_auto({"llama_idle_min": float("inf")})
    assert exc.value.status_code == 400


def test_an_overflowing_power_value_is_refused(panel):
    stub_gpu(panel, card())
    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"watts": float("inf")})
    assert exc.value.status_code == 400

    with pytest.raises(panel.HTTPException) as exc:
        panel.set_power({"cards": [{"index": "0", "watts": float("inf")}]})
    assert exc.value.status_code == 400


def test_a_malformed_card_identity_is_a_400(panel):
    stub_gpu(panel, card())
    for entry in (
        {"index": 0, "uuid": {"x": 1}, "watts": 150},
        {"index": 0, "vendor": ["nvidia"], "watts": 150},
        {"index": {"x": 1}, "watts": 150},
    ):
        with pytest.raises(panel.HTTPException) as exc:
            panel.set_power({"cards": [entry]})
        assert exc.value.status_code == 400


def test_a_loaded_llama_process_does_not_hold_the_idle_clock(monkeypatch, tmp_path):
    # The router child keeps the VRAM between requests. Treating its process as
    # activity made the auto-unload unreachable whenever a model was loaded.
    panel = load(monkeypatch, tmp_path)
    stub_probe(
        panel,
        gpu_lines=[nvidia_row(util="0")],
        proc_lines=["GPU-1111-2222, 4242, llama-server, 15000"],
    )
    panel.state["llama_idle_min"] = 1
    panel.llama_models = lambda: [{"id": "big", "status": "loaded"}]
    panel.last_busy = time.time() - 3600
    unloaded = []
    monkeypatch.setattr(panel, "llama_unload_all", lambda: unloaded.append(1) or [])

    panel.auto_tick()
    panel.auto_tick()

    assert unloaded == [1]


def test_a_failed_process_query_is_not_an_idle_card(panel):
    stub_probe(panel, gpu_lines=[nvidia_row(util="0")], procs_rc="6")

    gpu = panel.gpu_status()

    assert gpu["busy"] is True
    assert panel.llama_holding_card() is True


def test_a_throttled_login_waits_too(panel, monkeypatch):
    slept = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(panel.asyncio, "sleep", fake_sleep)
    panel.LOGIN_FAILURES["unknown"] = [time.time()] * panel.LOGIN_MAX_FAILURES
    req = types.SimpleNamespace(client=None, headers={}, method="POST")

    with pytest.raises(panel.HTTPException) as exc:
        asyncio.run(panel.login_endpoint(req, {"user": "admin", "password": "nope"}))

    assert exc.value.status_code == 429
    assert slept == [panel.LOGIN_DELAY]


def test_a_corrupt_lost_counter_does_not_break_tracking(panel):
    panel.state["gpus_known"] = ["GPU-1"]
    panel.state["gpus_names"] = {"GPU-1": {"name": "GPU"}}
    panel.state["gpus_down"] = {"GPU-1": {"lost": "x", "since_ts": "soon"}}
    panel.GPU_EVIDENCE = False

    panel.track_gpus([])

    assert panel.state["gpus_down"]["GPU-1"]["lost"] == 1


def test_a_legacy_index_does_not_choose_between_two_vendors(panel):
    nvidia = card(index="0", uuid="GPU-a", power_limit="175.00")
    amd = card(index="0", uuid="0000:03:00.0", vendor="amd", power_limit="175.00",
               pci="0000:03:00.0")
    panel.state["power_limits"] = {"0": 150}
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()

    left = panel._restore_power_limits(["0"], 0, 1, [nvidia, amd])

    assert calls == []
    assert left == ["0"]


def test_a_bdf_uuid_limit_falls_back_to_the_pci_card(panel):
    amd = card(index="0", uuid=None, pci="0000:03:00.0", vendor="amd",
               power_limit="175.00", setter="amd-smi")
    panel.state["power_limits"] = {"uuid:0000:03:00.0": 150}
    calls = []
    panel.ssh = lambda host, command, timeout=30: calls.append(command) or Proc()

    left = panel._restore_power_limits(["uuid:0000:03:00.0"], 0, 1, [amd])

    assert calls == ["amd-smi set -g 0000:03:00.0 --power-cap 150"]
    assert left == []
    assert panel.state["power_limits"] == {"pci:0000:03:00.0": 150}


def test_a_limit_the_card_cannot_take_stays_pending(panel):
    stub_gpu(panel, card(index="0", power_min="160", power_max="250"))
    panel.state["power_limits"] = {"0": 125}

    left = panel._restore_power_limits(["0"], 0, 1, [card(index="0", power_min="160", power_max="250")])

    assert left == ["0"]


def test_the_power_retry_gets_one_more_chance_after_a_long_outage(panel, monkeypatch):
    panel.state["power_limits_unapplied"] = {"uuid:x": 175}
    panel.state["power_limits"] = {"uuid:x": 175}
    started = []
    monkeypatch.setattr(panel, "_start_restore", lambda **kwargs: started.append(kwargs) or True)
    panel.POWER_RETRY.update({"tries": panel.POWER_GIVE_UP, "next": 0.0,
                              "last": time.time() - 1801, "seq": panel.state.get("gpus_seq")})

    panel.retry_power_limits({"gpus": [{"uuid": "GPU-a"}]})

    assert len(started) == 1


def test_a_card_change_resets_the_power_retry(panel, monkeypatch):
    panel.state["power_limits_unapplied"] = {"uuid:x": 175}
    panel.state["power_limits"] = {"uuid:x": 175}
    panel.POWER_RETRY.update({"tries": panel.POWER_GIVE_UP, "next": 0.0,
                              "last": time.time(), "seq": panel.state.get("gpus_seq")})
    started = []
    monkeypatch.setattr(panel, "_start_restore", lambda **kwargs: started.append(kwargs) or True)
    panel.state["gpus_seq"] = int(panel.state.get("gpus_seq") or 0) + 1

    panel.retry_power_limits({"gpus": [{"uuid": "GPU-a"}]})

    assert len(started) == 1


def test_a_non_object_state_recovers_the_backup(panel, tmp_path, monkeypatch):
    target = tmp_path / "auto.json"
    monkeypatch.setattr(panel, "STATE_PATH", str(target))
    panel.state["revoked"] = {"nonce": 4102444800}
    panel.save_state()
    panel.save_state()  # the second save writes the backup

    target.write_text("[]")
    panel.state["revoked"] = {}
    panel.load_state()

    assert panel.state["revoked"] == {"nonce": 4102444800}
    assert list(tmp_path.glob("auto.json.corrupt-*"))


def test_comfy_stats_does_not_echo_its_url(panel, monkeypatch):
    monkeypatch.setattr(panel, "COMFY_API", True)
    monkeypatch.setattr(panel, "COMFY_URL", "http://comfy.test")
    monkeypatch.setattr(panel, "comfy_state", lambda: "running")
    monkeypatch.setattr(panel.httpx, "get", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("http://comfy.test/system_stats refused")))

    out = panel.comfy_stats()

    assert out["error"] == "ComfyUI's API did not answer"
    assert "comfy.test" not in json.dumps(out)
