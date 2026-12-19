"""End-to-end checks against a private, temporary library and a real browser.

Run with the .venv-amt interpreter after setup --dev. Use --channel chrome
for an installed Google Chrome or omit it for Playwright's Chromium.
"""

from __future__ import annotations

import argparse
import re
import socket
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import uvicorn

from scripts.serve import HOST, LocalServer
from web.config import Settings
from web.examples import example_audio
from web.server import create_app


@contextmanager
def temporary_service(directory):
    app = create_app(Settings(data_dir=directory, environment="test"))
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
        config = uvicorn.Config(
            app,
            host=HOST,
            port=port,
            proxy_headers=False,
            ws="none",
            access_log=False,
            log_level="warning",
        )
        server = LocalServer(config)
        server.open_browser = False
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
        thread.start()
        try:
            deadline = time.monotonic() + 90
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Test server did not start")
                time.sleep(0.1)
            yield f"http://{HOST}:{port}"
        finally:
            server.should_exit = True
            thread.join(180)
            assert not thread.is_alive(), "Server did not shut down"


def fits(page, width):
    page.set_viewport_size({"width": width, "height": 920 if width > 600 else 844})
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    actual = page.evaluate("document.documentElement.scrollWidth")
    assert actual <= width + 1, (page.url, width, actual)


def screenshot(page, folder, name):
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=folder / f"{name}.png", full_page=True, animations="disabled")


def ready(page):
    # Print media hides controls deliberately. Playback readiness is independent of visibility.
    page.locator("#play:enabled").wait_for(state="attached", timeout=45000)
    page.locator('#notation[aria-busy="false"] svg[viewBox] text').filter(
        has_text="rendered by alphaTab"
    ).first.wait_for(timeout=30000)
    expect(page.locator("#print")).to_be_enabled()
    expect(page.locator("#play-error")).to_be_hidden()


def play_score(page):
    ready(page)
    play = page.locator("#play")
    page.locator("#speed").select_option("0.75")
    play.click()
    expect(play).to_have_attribute("aria-label", "暂停")
    expect(page.locator("#elapsed")).not_to_have_text("0:00", timeout=15000)
    play.click()
    expect(play).to_have_attribute("aria-label", "播放")
    page.locator("#loop").click()
    expect(page.locator("#loop")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#loop-range")).to_be_visible()
    page.locator("#loop-start").select_option(label="2")
    page.locator("#loop-end").select_option(label="2")
    expect(page.locator("#loop-start")).to_have_value("1")
    expect(page.locator(".measure.in-range")).to_have_count(1)
    expect(page.locator(".measure").nth(1)).to_have_attribute("aria-current", "true")
    play.click()
    # More than one complete bar at 88 BPM and 0.75x. The cursor stays in bar two.
    page.wait_for_timeout(4300)
    expect(play).to_have_attribute("aria-label", "暂停")
    expect(page.locator(".measure").nth(1)).to_have_attribute("aria-current", "true")
    play.click()
    page.locator("#loop-all").click()
    expect(page.locator(".measure.in-range")).to_have_count(0)
    page.locator("#loop").click()
    expect(page.locator("#loop-range")).to_be_hidden()
    page.locator(".measure").nth(3).click()
    expect(page.locator(".measure").nth(3)).to_have_attribute("aria-current", "true")
    expect(page.locator("#elapsed")).not_to_have_text("0:00")
    page.locator("#stop").click()
    expect(page.locator("#elapsed")).to_have_text("0:00")
    page.locator("#sound").select_option("nylon")
    ready(page)
    play.click()
    expect(page.locator("#elapsed")).not_to_have_text("0:00", timeout=15000)
    page.locator("#stop").click()


def download_html(page, folder):
    page.locator(".download-menu summary").click()
    with page.expect_download(timeout=30000) as info:
        page.locator('.menu a[href$="/html"]').click()
    saved = folder / "离线 吉他谱.html"
    info.value.save_as(saved)
    assert saved.stat().st_size > 1_000_000
    return saved


def check_pages(context, base, screenshots):
    page = context.new_page()
    page.goto(base + "/", wait_until="networkidle")
    for width in (320, 360, 390, 768, 1024, 1440):
        fits(page, width)
    screenshot(page, screenshots, "home")
    fits(page, 390)
    screenshot(page, screenshots, "mobile")
    page.locator('nav a[href="/guide"]').click()
    expect(page.locator("h1")).to_have_text("使用指南")
    fits(page, 320)
    page.locator('nav a[href="/library"]').click()
    expect(page.locator(".empty h2")).to_have_text("还没有曲谱")
    fits(page, 320)
    page.go_back()
    expect(page.locator("h1")).to_have_text("使用指南")
    page.locator(".brand").click()
    page.locator("#start").click()
    expect(page.locator("#file-error")).to_contain_text("请先选择")
    page.locator("#audio-file").set_input_files(
        {"name": "word.txt", "mimeType": "text/plain", "buffer": b"test"}
    )
    expect(page.locator("#file-error")).to_contain_text("MP3")
    # Block exactly one sample download. A quick submission must be disabled
    # until it resolves, and a locally selected recording must take priority.
    pending = []
    page.route("**/api/example-audio", lambda route: pending.append(route), times=1)
    with page.expect_request("**/api/example-audio"):
        page.locator("#load-sample").click()
    expect(page.locator("#start")).to_be_disabled()
    expect(page.locator("#start")).to_contain_text("载入示例")
    page.locator("#audio-file").set_input_files(
        {"name": "我的录音.wav", "mimeType": "audio/wav", "buffer": example_audio()}
    )
    pending.pop().abort()
    expect(page.locator("#file-name")).to_have_text("我的录音.wav")
    expect(page.locator("#skip")).not_to_be_checked()
    expect(page.locator("#submit-error")).to_be_hidden()
    expect(page.locator("#start")).to_be_enabled()
    page.locator("#load-sample").click()
    expect(page.locator("#skip")).to_be_checked()
    page.locator("#audio-file").set_input_files(
        {
            "name": "重新选择 练习.wav",
            "mimeType": "audio/wav",
            "buffer": example_audio(),
        }
    )
    expect(page.locator("#skip")).not_to_be_checked()
    expect(page.locator("#file-name")).to_contain_text("重新选择")
    page.locator("#clear").click()
    expect(page.locator("#dropzone")).to_be_visible()
    for slug in ("tide", "sunset", "morning"):
        page.locator(f'.example-card[href="/examples/{slug}"]').click()
        ready(page)
        assert page.locator(".measure").count() == 8
        assert page.locator("#track option").count() == (1 if slug == "tide" else 3)
        fits(page, 320)
        page.locator("#loop").click()
        fits(page, 320)
        page.locator("#loop").click()
        if slug != "morning":
            page.locator(".back").click()
    for width in (390, 768, 1024, 1440):
        fits(page, width)
    # Full-page screenshots can resize the viewport and trigger another SVG render.
    # Give the whole desktop score enough height before navigating and taking the shot.
    page.set_viewport_size({"width": 1440, "height": 1304})
    page.reload()
    page.wait_for_load_state("networkidle")
    ready(page)
    screenshot(page, screenshots, "score")
    ready(page)
    play_score(page)
    page.locator("#track").select_option("1")
    page.locator("#stave").select_option("both")
    ready(page)
    page.emulate_media(media="print")
    expect(page.locator(".transport")).to_be_hidden()
    expect(page.locator(".sheet")).to_be_visible()
    ready(page)
    assert page.locator("#notation").evaluate(
        """node => Array.from(node.querySelectorAll("svg")).every(svg =>
            svg.hasAttribute('viewBox') && svg.getBoundingClientRect().right <= node.getBoundingClientRect().right + 1
        )"""
    )
    assert len(page.pdf(format="A4", print_background=True)) > 8000
    page.emulate_media(media="screen")
    return page


def check_transcription(browser, page, base, screenshots):
    page.goto(base + "/")
    page.locator("#load-sample").click()
    expect(page.locator("#skip")).to_be_checked()
    page.locator("#start").click()
    page.wait_for_url(re.compile(r"/jobs/[0-9a-f]{32}$"))
    job_url = page.url
    page.locator("#progress").wait_for()
    page.locator('#progress a[href="/library"]').click()
    expect(page.locator(".job-row")).to_have_count(1)
    page.locator(".job-main").click()
    assert page.url == job_url
    # Keep another browser completely separate even with a known job URL.
    guest = browser.new_context()
    other = guest.new_page()
    assert other.goto(job_url).status == 404
    expect(other.locator("h1")).to_contain_text("找不到")
    other.locator('.missing a[href="/library"]').click()
    expect(other.locator(".empty h2")).to_have_text("还没有曲谱")
    guest.close()
    page.locator("#play:enabled").wait_for(timeout=300000)
    ready(page)
    expect(page.locator(".tags")).to_contain_text("4 小节")
    expect(page.locator(".measure strong")).to_have_text(["C", "Am", "F", "G"])
    page.locator("[data-favorite]").click()
    expect(page.locator("[data-favorite]")).to_have_attribute("aria-pressed", "true")
    page.locator(".back").click()
    page.locator('.filter-list a[href*="favorite"]').click()
    page.locator("input[type=search]").fill("晨光")
    page.locator("input[type=search]").press("Enter")
    page.wait_for_url("**/library?state=favorite&q=*")
    expect(page.locator(".job-row")).to_have_count(1)
    screenshot(page, screenshots, "library")
    page.locator(".job-main").click()
    ready(page)
    play_score(page)
    return job_url


def check_recovery_and_deletion(page, job_url, folder, second_base=None):
    page.locator(".back").click()
    expect(page.locator("input[type=search]")).to_have_value("晨光")
    expect(page.locator('.filter-list a[aria-current="true"]')).to_have_text("收藏")
    page.locator('nav a[href="/library"]').click()
    page.locator(".recovery summary").click()
    with page.expect_download() as recovery:
        page.locator("#save-recovery").click()
    key = folder / "本机恢复文件.txt"
    recovery.value.save_as(key)
    page.context.clear_cookies()
    page.reload()
    expect(page.locator(".empty h2")).to_have_text("还没有曲谱")
    if second_base:
        # The second app uses the same host, environment and browser, but a
        # different data root. Restoring the first must not replace its cookie.
        second = page.context.new_page()
        second.goto(second_base + "/")
        second.locator("#load-sample").click()
        expect(second.locator("#skip")).to_be_checked()
        second.locator(".modes label").filter(has_text="弹唱谱").click()
        expect(second.locator("#mode-description")).to_contain_text("按原曲律动编配")
        second.locator("#start").click()
        second.wait_for_url(re.compile(r"/jobs/[0-9a-f]{32}$"))
        second_job = second.url
        second.locator("#play:enabled").wait_for(timeout=300000)
        ready(second)
        expect(second.locator(".tags")).to_contain_text("4 小节 · 按乐句编配")
        expect(second.locator("#track option")).to_have_count(3)
        expect(second.locator("#track option").first).to_contain_text("吉他弹唱谱")
        second.locator(".tips summary").click()
        expect(second.locator(".tips")).to_contain_text("主歌 · 八分分解")
        expect(second.locator(".tips")).to_contain_text("每组一拍")
        play_score(second)
    page.locator(".recovery summary").click()
    page.locator("#recovery-file").set_input_files(str(key))
    expect(page.locator(".job-row")).to_have_count(1)
    expect(page.locator("[data-favorite]")).to_have_attribute("aria-pressed", "true")
    if second_base:
        assert second.goto(second_job).status == 200
        expect(second.locator("[data-favorite]")).to_have_attribute("aria-pressed", "false")
        assert second.goto(second_base + "/jobs/" + job_url.split("/")[-1]).status == 404
        second.close()
    page.locator("[data-delete]").click()
    page.locator('#confirm-dialog [value="cancel"]').click()
    expect(page.locator(".job-row")).to_have_count(1)
    page.locator("[data-delete]").click()
    page.locator('#confirm-dialog [value="confirm"]').click()
    expect(page.locator(".empty h2")).to_have_text("还没有曲谱")
    assert page.goto(job_url).status == 404


def check_failed_upload(page, base):
    # Valid container signature with broken content, handled by the actual decoder.
    page.goto(base + "/")
    page.locator("#audio-file").set_input_files(
        {"name": "截断的录音.wav", "mimeType": "audio/wav", "buffer": b"RIFF0000WAVEfmt bad"}
    )
    page.locator("#start").click()
    failed = page.locator('#progress[data-status="error"]')
    expect(failed).to_contain_text("无法解码", timeout=30000)
    with page.expect_event("framenavigated", predicate=lambda frame: frame == page.main_frame):
        with page.expect_response(lambda r: r.url.endswith("/retry") and r.status == 202):
            page.locator('[data-action="retry"]').click()
    expect(failed).to_contain_text("无法解码", timeout=30000)
    page.locator(".back").click()
    page.locator("[data-delete]").click()
    page.locator('#confirm-dialog [value="confirm"]').click()
    expect(page.locator(".empty h2")).to_have_text("还没有曲谱")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="chrome, msedge, or a Playwright channel")
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--engine", action="store_true", help="run the real upload and transcription worker")
    parser.add_argument("--demo", type=Path, help="also verify the built standalone demo")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="agt-browser-") as temp, temporary_service(Path(temp)) as base:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel=args.channel, headless=True)
            context = browser.new_context(locale="zh-CN", viewport={"width": 1440, "height": 920})
            errors, external = [], []
            local_origins = [base + "/"]
            context.on("page", lambda page: page.on("pageerror", lambda error: errors.append(str(error))))
            context.on(
                "request",
                lambda r: (
                    external.append(r.url)
                    if (
                        r.url.startswith(("http://", "https://"))
                        and not r.url.startswith(tuple(local_origins))
                    )
                    else None
                ),
            )
            page = check_pages(context, base, args.screenshots)
            print("Page navigation, 320–1440 px layouts, audio, tracks and print passed.", flush=True)
            job_url = check_transcription(browser, page, base, args.screenshots) if args.engine else None
            saved = download_html(page, Path(temp))
            if job_url:
                with temporary_service(Path(temp) / "another") as second_base:
                    local_origins.append(second_base + "/")
                    check_recovery_and_deletion(page, job_url, Path(temp), second_base)
                check_failed_upload(page, base)
                print(
                    "Transcription, two ports, browser isolation, search, favorites, recovery, retry and deletion passed.",
                    flush=True,
                )
            # Keep a blank tab alive. Some Edge builds exit the test browser
            # when the last tab is closed between the online and offline cases.
            page.goto("about:blank")
            context.set_offline(True)
            for path in [saved] + ([args.demo] if args.demo else []):
                offline = context.new_page()
                offline.goto(path.resolve().as_uri())
                play_score(offline)
                offline.close()
            assert not errors, errors
            assert not external, external
            print("Offline playback passed. No external requests or page exceptions.")
            context.close()
            browser.close()


if __name__ == "__main__":
    main()
