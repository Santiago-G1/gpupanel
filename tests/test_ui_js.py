"""The dashboard's own decisions, run in node against a stub page.

`index.html` is one self-contained script, so a behaviour the tests only match
by regex is a behaviour nobody checked. These run it: the DOM is replaced by an
element that accepts anything, and the functions the page derives its state
from are called with the shapes `/api/status` really sends.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / "static"

# Every element answers and accepts anything: what the page does with the DOM is
# not what these tests look at.
STUBS = """
function el() {
  const target = function () {};
  return new Proxy(target, {
    get(t, k) {
      if (k === Symbol.toPrimitive) return () => '';
      if (!(k in t)) t[k] = el();
      return t[k];
    },
    set(t, k, v) { t[k] = v; return true; },
    apply() { return el(); },
  });
}
const ctx = {
  document: {
    body: el(),
    visibilityState: "visible",
    getElementById: () => el(),
    querySelector: () => el(),
    querySelectorAll: () => [],
    addEventListener: () => {},
    createElement: () => el(),
    activeElement: null,
  },
  location: {href: 'http://panel.test/', pathname: '/', origin: 'http://panel.test'},
  fetch: () => { ctx.__fetches += 1; return Promise.reject(new Error('offline')); },
  __fetches: 0,
  window: {addEventListener: () => {}},
  localStorage: {getItem: () => null, setItem: () => {}},
  setInterval: () => 0, clearInterval: () => {}, setTimeout: () => 0, clearTimeout: () => {},
  encodeURIComponent, console,
};
ctx.globalThis = ctx;
"""

BASE = {
    "llama_counts": {"total": 0, "loaded": 0, "loading": 0},
    "llama": [],
    "comfyui": {"state": "exited"},
}


def run(tmp_path, body):
    """Run `body` with the page's script loaded, and return its JSON answer."""
    html = (STATIC / "index.html").read_text()
    script = "\n".join(re.findall(r"<script>(.*?)</script>", html, re.S))
    (tmp_path / "index.js").write_text(script)
    # The body runs in the page's own context: its `const` and `function`
    # declarations are script-scoped, not properties of the global object.
    (tmp_path / "run.js").write_text(
        "const fs = require('fs'), vm = require('vm');\n"
        "const src = fs.readFileSync(process.argv[2], 'utf8');\n"
        f"{STUBS}"
        "vm.createContext(ctx);\n"
        f"const out = vm.runInContext(src + '\\n' + {json.dumps('(async () => { ' + body + ' })()')}, ctx);\n"
        "Promise.resolve(out)\n"
        "  .then((value) => console.log(JSON.stringify(value)))\n"
        "  .catch((err) => { console.error(err); process.exit(1); });\n"
    )
    result = subprocess.run(
        ["node", str(tmp_path / "run.js"), str(tmp_path / "index.js")],
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


pytestmark = pytest.mark.skipif(shutil.which("node") is None and not os.environ.get("CI"),
                               reason="node is not installed outside CI")


def status(configured, **state):
    return {**BASE, "configured": configured, **state}


def modes(tmp_path, cases):
    """`deriveMode` for each (state, expected) pair, as a list of (got, want)."""
    payload = json.dumps([state for state, _ in cases])
    got = run(tmp_path, f"return {payload}.map((s) => deriveMode(s));")
    return list(zip(got, [want for _, want in cases], strict=True))


def test_a_router_that_answered_with_an_error_is_not_an_idle_one(tmp_path):
    body = """
    const status = {
      gpu: {}, gpus: [], auto: {}, inventory: {}, configured: {},
      immich_ml: 'unconfigured', jellyfin_accel: 'unconfigured',
      comfyui: {state: 'unconfigured'},
      llama: {error: 'the router did not answer'},
      llama_counts: {error: 'the router did not answer'},
      disk_models: [{id: 'big', size: 1024, mtime: 1, served: false, loaded: false}],
    };
    const box = {innerHTML: '', dataset: {}, style: {}, textContent: '', disabled: false,
      classList: {toggle() {}, add() {}, remove() {}}, setAttribute() {}, addEventListener() {}};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200,
      headers: {get: () => 'application/json'}, json: () => Promise.resolve(status)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)

    # The folder rows are still there, and the router's failure is not hidden
    # behind them.
    assert "big" in shown
    assert "router: the router did not answer" in shown


def test_the_accelerator_buttons_are_not_rebuilt_for_the_same_reading(tmp_path):
    body = """
    const cfg = {jellyfin_accel_types: [{value: 'nvenc', label: 'NVENC'},
      {value: 'vaapi', label: 'VAAPI'}], jellyfin_fallback: 'vaapi'};
    const box = {innerHTML: '', dataset: {}, style: {}, textContent: '', disabled: false,
      classList: {toggle() {}, add() {}, remove() {}}, setAttribute() {}, addEventListener() {}};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'jf' ? box : original(id));
    renderJellyfinAccel({configured: cfg, jellyfin_accel: 'nvenc'});
    const first = box.innerHTML;
    box.innerHTML = '';
    renderJellyfinAccel({configured: cfg, jellyfin_accel: 'nvenc'});
    const second = box.innerHTML;
    renderJellyfinAccel({configured: cfg, jellyfin_accel: 'vaapi'});
    return [first.includes('data-accel="nvenc"'), second, box.innerHTML.includes('on')];
    """
    assert run(tmp_path, body) == [True, "", True]


def test_a_poll_does_not_overlap_the_one_in_flight(tmp_path):
    body = """
    await refresh();
    const before = __fetches;
    const first = refresh();
    const second = refresh();
    return [__fetches - before, first === second];
    """
    # Two callers, one request: the second reads the answer the first is already
    # waiting for instead of asking again and painting it afterwards.
    assert run(tmp_path, body) == [1, True]


def test_a_reading_is_escaped_before_it_reaches_the_markup(tmp_path):
    body = "return [readingHtml('<b>70</b>', 'W'), readingHtml('N/A', 'W'), readingHtml(70, 'W')];"

    assert run(tmp_path, body) == ["&lt;b&gt;70&lt;/b&gt; W", "—", "70 W"]


def test_a_deployment_with_only_immich_is_not_a_jellyfin_fallback(tmp_path):
    only_immich = {"immich": True, "jellyfin": False, "jellyfin_fallback": "vaapi"}
    cases = [
        (status(only_immich, immich_ml="running", jellyfin_accel="unconfigured"), "media"),
        (status(only_immich, immich_ml="running", jellyfin_accel="unconfigured",
                llama_counts={"total": 1, "loaded": 1, "loading": 0}), "balanced"),
        (status(only_immich, immich_ml="exited", jellyfin_accel="unconfigured"), "idle"),
    ]

    assert modes(tmp_path, cases) == [(want, want) for _, want in cases]


def test_a_deployment_with_only_jellyfin_names_the_card_state(tmp_path):
    only_jellyfin = {"immich": False, "jellyfin": True, "jellyfin_fallback": "vaapi"}
    cases = [
        (status(only_jellyfin, immich_ml="unconfigured", jellyfin_accel="nvenc"), "media"),
        (status(only_jellyfin, immich_ml="unconfigured", jellyfin_accel="vaapi"), "idle"),
        # A model that is still loading already holds the VRAM.
        (status(only_jellyfin, immich_ml="unconfigured", jellyfin_accel="vaapi",
                llama_counts={"total": 1, "loaded": 0, "loading": 1}), "llm"),
    ]

    assert modes(tmp_path, cases) == [(want, want) for _, want in cases]


def test_media_is_not_the_mode_while_a_model_is_on_the_card(tmp_path):
    # The live reading: Immich ML running, Jellyfin on nvenc, and a 27B loaded.
    both = {"immich": True, "jellyfin": True, "jellyfin_fallback": "vaapi"}
    loaded = {"total": 4, "loaded": 1, "loading": 0}
    cases = [
        (status(both, immich_ml="running", jellyfin_accel="nvenc", llama_counts=loaded), "balanced"),
        (status(both, immich_ml="running", jellyfin_accel="vaapi", llama_counts=loaded), "balanced"),
        # Nothing on the card: media owns it, wherever Jellyfin transcodes.
        (status(both, immich_ml="running", jellyfin_accel="nvenc",
                llama_counts={"total": 4, "loaded": 0, "loading": 0}), "media"),
        (status(both, immich_ml="running", jellyfin_accel="vaapi",
                llama_counts={"total": 4, "loaded": 0, "loading": 0}), "igpu"),
    ]

    assert modes(tmp_path, cases) == [(want, want) for _, want in cases]


def test_a_card_that_reports_no_utilization_is_not_idle(tmp_path):
    body = """
    const box = {innerHTML: '', dataset: {}, style: {}, textContent: '', disabled: false,
      classList: {toggle() {}, add() {}, remove() {}}, setAttribute() {}, addEventListener() {}};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'gpu-cards' ? box : original(id));
    const card = (util) => ({
      index: '0', uuid: 'GPU-1', name: 'Tesla P100', driver: '580', mem_used: '1',
      mem_total: '16384', util, temp: '40', power_draw: '30', power_limit: '175',
      power_default: '250', power_min: '100', power_max: '250', clk_sm: '1328',
      clk_mem: '715', pcie_gen: '3', pcie_width: '16', vendor: 'nvidia',
      bus_visible: true, driver_visible: true, processes: [],
    });
    const answer = (util) => ({
      gpu: card(util), gpus: [card(util)], auto: {}, inventory: {}, configured: {},
      immich_ml: 'unconfigured', jellyfin_accel: 'unconfigured',
      comfyui: {state: 'unconfigured'}, llama: [], llama_counts: {},
    });
    let payload = answer('N/A');
    fetch = () => Promise.resolve({ok: true, status: 200,
      headers: {get: () => 'application/json'}, json: () => Promise.resolve(payload)});
    await refresh(true);
    const unknown = box.innerHTML;
    payload = answer('0');
    await refresh(true);
    return [unknown.includes('util unknown'), unknown.includes('>idle<'), box.innerHTML.includes('>idle<')];
    """
    assert run(tmp_path, body) == [True, False, True]


def test_a_superseded_poll_does_not_paint_its_failure_over_a_newer_answer(tmp_path):
    body = """
    let pending = [];
    fetch = () => new Promise((resolve, reject) => pending.push({resolve, reject}));
    const ok = {gpu: {}, gpus: [], auto: {}, inventory: {}, configured: {},
      immich_ml: 'unconfigured', jellyfin_accel: 'unconfigured',
      comfyui: {state: 'unconfigured'}, llama: [], llama_counts: {}, marker: 'new'};
    const response = () => ({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(ok)});
    const stale = [];
    document.body.classList.add = (...a) => stale.push(a.join(','));
    document.body.classList.remove = () => {};
    const first = fetchAndPaint();
    const second = fetchAndPaint();
    pending[1].resolve(response());
    await second;
    // The older request times out after the newer one already answered.
    pending[0].reject(new Error('timed out'));
    await first;
    return stale;
    """
    # No stale marker for an answer that lost the race: it is not the account
    # of the panel's last read any more.
    assert run(tmp_path, body) == []


def test_a_request_carries_a_deadline(tmp_path):
    body = """
    globalThis.AbortSignal = {timeout: (ms) => ({timeout: ms})};
    let seen = null;
    fetch = (path, opts) => { seen = opts.signal; return Promise.resolve({ok: true, status: 200,
      headers: {get: () => 'application/json'}, json: () => Promise.resolve({})}); };
    await api('/api/status');
    return seen.timeout;
    """
    assert run(tmp_path, body) == 45000


def test_a_router_that_did_not_answer_is_unknown_not_idle(tmp_path):
    body = """
    const s = {llama: {error: 'the router did not answer'},
      llama_counts: {error: 'the router did not answer'}, configured: {},
      comfyui: {state: 'unconfigured'}};
    return [llamaCounts(s).unknown, deriveMode(s)];
    """
    assert run(tmp_path, body) == [True, "mixed"]


def test_the_panel_says_when_its_own_state_is_not_saved(tmp_path):
    body = """
    const box = {textContent: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'panel-health' ? box : original(id));
    const s = {gpu: {}, gpus: [], auto: {last_tick_error: 'TimeoutError: slow'}, inventory: {},
      configured: {}, immich_ml: 'unconfigured', jellyfin_accel: 'unconfigured',
      comfyui: {state: 'unconfigured'}, llama: [], llama_counts: {}, state_writable: false};
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.textContent;
    """
    shown = run(tmp_path, body)
    assert "settings are not being saved" in shown
    assert "the auto tick failed: TimeoutError: slow" in shown


def test_the_recent_actions_are_shown_newest_first(tmp_path):
    body = """
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'actions' ? box : original(id));
    const s = {gpu: {}, gpus: [], inventory: {}, configured: {},
      immich_ml: 'unconfigured', jellyfin_accel: 'unconfigured',
      comfyui: {state: 'unconfigured'}, llama: [], llama_counts: {},
      auto: {recent_actions: [
        {at: '2026-12-03 06:00:00', ts: 1, text: 'older'},
        {at: '2026-12-03 07:00:00', ts: 2, text: 'newer'},
      ]}};
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)
    assert shown.index("newer") < shown.index("older")
    assert "2026-12-03 07:00:00" in shown


BASE_STATUS = """
  const s = {
    gpu: {}, gpus: [], auto: {}, inventory: {}, configured: {llama_models_dir: true},
    immich_ml: 'unconfigured', jellyfin_accel: 'unconfigured',
    comfyui: {state: 'unconfigured'},
    llama: [], llama_counts: {}, disk_models: [], disk_counts: {},
    models_dir: '/mnt/data/models',
  };
"""


def test_the_folder_and_the_router_are_one_list(tmp_path):
    body = BASE_STATUS + """
    s.llama = [{id: 'Qwen4-35B-A3B-UD-IQ4_XS', status: 'loaded'},
               {id: 'Swift-1.5-Qwen3.8-27B-Uncensored-Q4_1-BF16', status: 'unloaded'}];
    s.llama_counts = {total: 2, loaded: 1, loading: 0};
    s.disk_models = [
      {id: 'Swift-1.5-Qwen3.8-27B-Uncensored-Q4_1-BF16', size: 17440167616, mtime: 1,
       served: false, loaded: false},
      {id: 'Qwen4-35B-A3B-UD-IQ4_XS', size: 20516282464, mtime: 2, served: true, loaded: true,
       engram: true, engram_size: 11520258240, vision: true, mmproj_size: 899283200,
       parts: {have: [1], of: 2, complete: true}},
    ];
    s.disk_counts = {total: 2, hidden: 0, served: 2, partial: false};
    s.models_dir = '/mnt/data/models,/var/lib/llama/models/qwen4';
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)

    # A model in both sources is one row, marked with the router's state.
    assert shown.count("Qwen4-35B-A3B-UD-IQ4_XS") == 1
    assert "● Qwen4-35B-A3B-UD-IQ4_XS" in shown
    assert "20.5 GB" in shown
    assert "+11.5 GB engram" in shown and "+899 MB vision" in shown
    # Swift is on disk and the router knows it, but it is not loaded: one row.
    assert shown.count("Swift-1.5-Qwen3.8-27B-Uncensored-Q4_1-BF16") == 1
    assert "○ Swift-1.5-Qwen3.8-27B-Uncensored-Q4_1-BF16" in shown


def test_a_preset_outside_the_folder_is_still_a_row(tmp_path):
    body = BASE_STATUS + """
    s.llama = [{id: 'Other-Model', status: 'unloaded'}];
    s.llama_counts = {total: 1, loaded: 0, loading: 0};
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)

    assert "Other-Model" in shown
    assert "served, not in the models folder" in shown
    assert "○ Other-Model" in shown


def test_a_loading_model_is_marked_the_same_in_both_sources(tmp_path):
    body = BASE_STATUS + """
    s.llama = [{id: 'big', status: 'loading'}];
    s.disk_models = [{id: 'big', size: 10, mtime: 1}];
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)

    assert "● big" in shown


def test_the_list_says_what_it_could_not_name_or_show(tmp_path):
    body = BASE_STATUS + """
    s.llama = [{id: 'qwen', status: 'loaded'}];
    s.llama_counts = {total: 2, loaded: 1, loading: 0, hidden: 1};
    s.disk_models = [{id: 'qwen', size: null, mtime: 1}];
    s.disk_counts = {total: 2, hidden: 1, served: 1, partial: false};
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)

    assert "size unknown" in shown
    assert "1 hidden by LLAMA_PUBLIC_MODELS" in shown


def test_an_empty_folder_says_so_instead_of_no_response(tmp_path):
    body = BASE_STATUS + """
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)

    assert "models folder: empty" in shown
    assert "no response" not in shown


def test_an_unreadable_folder_is_not_also_called_empty(tmp_path):
    body = BASE_STATUS + """
    s.disk_models = {error: 'could not read the models folder'};
    s.disk_counts = {};
    s.llama = [{id: 'Qwen4', status: 'loaded'}];
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)

    assert "models folder: could not read the models folder" in shown
    assert "models folder: empty" not in shown
    assert "served, models folder not read" in shown


def test_a_fully_filtered_folder_says_hidden_not_empty(tmp_path):
    body = BASE_STATUS + """
    s.disk_models = [];
    s.disk_counts = {total: 5, hidden: 5, served: 0, partial: false};
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)

    assert "5 hidden by LLAMA_PUBLIC_MODELS" in shown
    assert "empty" not in shown


def test_the_mode_buttons_are_disabled_while_a_transition_runs(tmp_path):
    body = BASE_STATUS + """
    s.auto = {enabled: true, mode_busy: true};
    const buttons = [{disabled: false, dataset: {mode: 'llm'}, setAttribute() {}},
                     {disabled: false, dataset: {mode: 'idle'}, setAttribute() {}}];
    document.querySelectorAll = (sel) => (sel === '#modes button' ? buttons : []);
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return buttons.map((b) => b.disabled);
    """
    assert run(tmp_path, body) == [True, True]


def test_a_write_gets_a_minutes_deadline_while_a_read_keeps_45s(tmp_path):
    body = """
    globalThis.AbortSignal = {timeout: (ms) => ({timeout: ms})};
    const seen = [];
    fetch = (path, opts) => { seen.push([path, opts.signal && opts.signal.timeout]);
      return Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
        json: () => Promise.resolve({})}); };
    await act(null, '/api/mode/llm', {});
    return seen;
    """
    seen = run(tmp_path, body)
    assert seen[0][1] == 300000          # the write
    assert seen[1][1] == 45000           # the refresh it triggers


def test_an_unchanged_poll_does_not_rewrite_the_list(tmp_path):
    body = BASE_STATUS + """
    const box = {_writes: 0};
    Object.defineProperty(box, 'innerHTML',
      {set(v) { box._writes += 1; box._value = v; }, get() { return box._value || ''; }});
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    await refresh(true);
    return box._writes;
    """
    assert run(tmp_path, body) == 1


def test_two_rows_with_the_same_name_both_render(tmp_path):
    body = BASE_STATUS + """
    s.disk_models = [
      {id: 'Swift', root: '/r1', size: 10, mtime: 1, served: true, loaded: true},
      {id: 'Swift', root: '/r2', size: 20, mtime: 2, served: false, loaded: false},
    ];
    s.llama = [{id: 'Swift', status: 'loaded'}];
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)
    assert shown.count("Swift") == 2
    assert "/r1" in shown and "/r2" in shown


def test_a_family_match_does_not_add_a_second_row(tmp_path):
    body = BASE_STATUS + """
    s.disk_models = [{id: 'Qwen4-35B-A3B-UD-IQ4_XS', size: 10, mtime: 1,
                      served: true, loaded: true, matched: 'family'}];
    s.llama = [{id: 'Qwen4-35B-A3B-IQ4_XS', status: 'loaded'}];
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)
    assert shown.count("Qwen4-35B-A3B") == 1
    assert "served, not in the models folder" not in shown


def test_two_quants_of_one_family_are_not_both_marked(tmp_path):
    body = BASE_STATUS + """
    s.disk_models = [
      {id: 'Qwen3-8B-Q4_K_M', size: 10, mtime: 1, served: true, loaded: true},
      {id: 'Qwen3-8B-Q8_0', size: 20, mtime: 2, served: false, loaded: false},
    ];
    s.llama = [{id: 'Qwen3-8B-Q4_K_M', status: 'loaded'},
               {id: 'Qwen3-8B-Q8_0', status: 'unloaded'}];
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)
    # Q4 is the loaded one; Q8 must stay unserved and not inherit its status.
    assert "● Qwen3-8B-Q4_K_M" in shown
    assert "○ Qwen3-8B-Q8_0" in shown
    assert "served, not in the models folder" not in shown


def test_a_folder_named_preset_does_not_add_an_outside_row(tmp_path):
    body = BASE_STATUS + """
    s.disk_models = [{id: 'qwen4/Qwen4-35B-A3B-Q4_K_XL', size: 10, mtime: 1,
                      served: true, loaded: false}];
    s.llama = [{id: 'qwen4', status: 'unloaded'}];
    const box = {innerHTML: ''};
    const original = document.getElementById;
    document.getElementById = (id) => (id === 'llama-list' ? box : original(id));
    fetch = () => Promise.resolve({ok: true, status: 200, headers: {get: () => 'application/json'},
      json: () => Promise.resolve(s)});
    await refresh(true);
    return box.innerHTML;
    """
    shown = run(tmp_path, body)
    assert shown.count("Qwen4-35B-A3B-Q4_K_XL") == 1
    assert "served, not in the models folder" not in shown


def test_the_rail_marks_the_section_of_the_url(tmp_path):
    body = """
    function link(href) {
      const cls = new Set();
      return {href, cls, attrs: {},
        getAttribute() { return href; },
        classList: {toggle(c, on) { on ? cls.add(c) : cls.delete(c); }},
        setAttribute(k, v) { this.attrs[k] = v; },
        removeAttribute(k) { delete this.attrs[k]; }};
    }
    const links = [link('/'), link('#sec-modes'), link('#logs')];
    document.querySelectorAll = (sel) => (sel === '.rail a' ? links : []);
    location.hash = '#logs';
    markRail();
    return links.map((l) => [l.cls.has('on'), l.attrs['aria-current'] || null]);
    """
    assert run(tmp_path, body) == [[False, None], [False, None], [True, "true"]]


def test_follow_is_on_when_the_page_opens(tmp_path):
    body = """
    const initial = [followBox.checked, logTimer];
    let calls = 0;
    globalThis.setInterval = (fn, ms) => { calls += 1; return 9; };
    followBox.checked = false;
    startFollow();
    const off = [calls, logTimer];
    followBox.checked = true;
    startFollow();
    return [initial, off, calls, logTimer];
    """
    assert run(tmp_path, body) == [[True, 0], [0, None], 1, 9]
