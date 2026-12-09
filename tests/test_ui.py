"""The dashboard is wired by id: a missing element is a silent JavaScript error."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / "static"


def ids(html: str) -> set[str]:
    return set(re.findall(r'id="([^"]+)"', html))


def looked_up(html: str) -> set[str]:
    script = "\n".join(re.findall(r"<script>(.*?)</script>", html, re.S))
    return set(re.findall(r"\$\('([^']+)'\)", script))


def vendor_keys(html: str) -> set[str]:
    """The vendor keys the dashboard's own VENDORS map knows about."""
    block = re.search(r"const VENDORS = \{([^}]*)\}", html)
    assert block, "index.html has no VENDORS map"
    return set(re.findall(r"(\w+)\s*:", block.group(1)))


def test_every_vendor_the_page_names_has_a_colour():
    # NVIDIA green, AMD red, Intel blue, plus the muted one for anything else.
    html = (STATIC / "index.html").read_text()
    css = (STATIC / "panel.css").read_text()
    keys = vendor_keys(html)
    # The three the probe knows about have to be there; a fourth vendor is fine
    # as long as it comes with its .vendor-<key> rule, which the loop below checks.
    assert {"nvidia", "amd", "intel"} <= keys, f"the page lost a vendor: {sorted(keys)}"
    for key in sorted(keys | {"unknown"}):
        rule = re.search(rf"\.vendor-{key}\s*\{{([^}}]*)\}}", css)
        assert rule, f"panel.css has no .vendor-{key} rule"
        assert re.search(r"--vendor\s*:", rule.group(1)), f".vendor-{key} sets no --vendor"


def test_a_gpu_block_wears_the_vendor_it_was_probed_as():
    html = (STATIC / "index.html").read_text()
    css = (STATIC / "panel.css").read_text()
    assert re.search(r'class="gpu-block vendor-\$\{vkey\}"', html), "the per-card block carries no vendor class"
    assert re.search(r'class="pill vendor-tag"', html), "the vendor pill is not the coloured one"
    # Accent and label agree because both read the same --vendor. Anchor on the
    # declaration, not on the first rule with that selector: a media query may
    # add another one ahead of it.
    pills = re.findall(r"\.gpu-block \.pill\.vendor-tag\s*\{([^}]*)\}", css)
    assert any("color:var(--vendor)" in rule for rule in pills), "the vendor pill ignores --vendor"
    blocks = re.findall(r"\.gpu-block\s*\{([^}]*)\}", css)
    assert any("var(--vendor" in rule for rule in blocks), "the card block has no vendor accent"


def test_a_vendor_the_probe_does_not_name_is_the_neutral_one():
    # Absent, empty or unrecognised: vendor-unknown, never a bare "vendor-".
    html = (STATIC / "index.html").read_text()
    assert re.search(r"vkey = VENDORS\[x\.vendor\] \? x\.vendor : 'unknown'", html), \
        "the vendor class does not fall back to 'unknown'"
    assert ".vendor-unknown" in (STATIC / "panel.css").read_text()


@pytest.mark.parametrize("page", ["index.html", "howto.html", "login.html"])
def test_the_pages_and_their_assets_are_there(page):
    assert (STATIC / page).is_file()
    html = (STATIC / page).read_text()
    for asset in re.findall(r'(?:href|src)="(/static/[^"]+)"', html):
        assert (STATIC / asset.removeprefix("/static/")).is_file(), f"{page} links {asset}"


def test_every_element_the_dashboard_looks_up_exists():
    html = (STATIC / "index.html").read_text()
    missing = looked_up(html) - ids(html)
    assert not missing, f"the script looks up ids that are not in the markup: {sorted(missing)}"


def test_the_guest_pages_do_not_load_an_authenticated_asset():
    # login.html is served without a session, so its CSS is inline.
    assert "/static/" not in (STATIC / "login.html").read_text()


@pytest.mark.skipif(shutil.which("node") is None and not os.environ.get("CI"),
                    reason="node is not installed outside CI")
def test_the_inline_javascript_parses(tmp_path):
    html = (STATIC / "index.html").read_text()
    script_path = tmp_path / "index.js"
    script_path.write_text("\n".join(re.findall(r"<script>(.*?)</script>", html, re.S)))
    result = subprocess.run(["node", "--check", str(script_path)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_login_page_only_sends_you_back_to_this_origin():
    # `next=//panel.test//evil.com` parses as this origin, but its pathname is
    # `//evil.com`: handing that to `location.replace()` would leave the panel.
    html = (STATIC / "login.html").read_text()
    match = re.search(r"function nextTarget\(raw\) \{.*?\n\}", html, re.S)
    assert match, "login.html has no nextTarget()"

    script = (
        "globalThis.location = {origin: 'https://panel.test'};\n"
        f"{match.group(0)}\n"
        "const cases = ['//panel.test//evil.com', '//evil.com', '/howto', "
        "'https://panel.test/x', 'https://evil.com/x', '/\\\\evil.com', "
        "'https://panel.test@evil.com/'];\n"
        "console.log(JSON.stringify(cases.map(nextTarget)));\n"
    )
    result = subprocess.run(["node", "-e", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr

    targets = json.loads(result.stdout)
    assert all(target == "/" or target.startswith("https://panel.test/") for target in targets), targets
    assert targets[0] == "/"
    assert targets[1] == "/"
    assert targets[2] == "https://panel.test/howto"


def test_a_failed_poll_dims_the_controls_that_act_on_old_readings():
    css = (STATIC / "panel.css").read_text()
    stale = " ".join(re.findall(r"body\.stale[^{]*\{[^}]*\}", css))
    for anchor in ("#pl-now", "#pl-range", "#mode-now", "#auto-toggle",
                   "#idle-s", "#last-action", "#comfy-pill"):
        assert anchor in stale, f"body.stale does not dim {anchor}"


def test_the_live_clock_is_not_announced_by_screen_readers():
    # `#updated` is rewritten every five seconds; `aria-live` made a screen
    # reader queue a clock announcement forever.
    html = (STATIC / "index.html").read_text()
    assert 'id="updated" aria-live' not in html


def _luminance(hex_color):
    value = hex_color.lstrip("#")
    channels = [int(value[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def test_the_small_print_is_readable_on_the_dark_ground():
    # The clock and the guide's nav labels are 10.5-11.5px: they need 4.5:1.
    css = (STATIC / "panel.css").read_text()
    ground = re.search(r"--bg:\s*(#[0-9a-fA-F]{6})", css).group(1)
    faint = re.search(r"--text-faint:\s*(#[0-9a-fA-F]{6})", css).group(1)
    darker, lighter = sorted((_luminance(ground), _luminance(faint)))
    assert (lighter + 0.05) / (darker + 0.05) >= 4.5


def test_the_card_alert_is_a_live_region():
    html = (STATIC / "index.html").read_text()
    assert re.search(r'id="gpu-alert"[^>]*role="status"[^>]*aria-live="polite"', html)


def test_the_login_page_carries_its_fonts_inline_and_not_a_loader():
    html = (STATIC / "login.html").read_text()
    assert html.count("data:font/woff2;base64,") == 2
    # A FontFace loader bypassed the policy and made the test meaningless.
    assert "FontFace" not in html
