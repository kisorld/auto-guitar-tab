"""API, persistence and per-browser isolation. No network or ML models required."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from pipeline import PipelineCancelled
from utils_io import save_json
from web.config import WEB, Settings
from web.examples import EXAMPLES, example, example_audio
from web.server import DOWNLOADS, create_app
from web.storage import JobConflict, Library, QueueFull

OWNER = "a" * 64
ANOTHER = "b" * 64
AUDIO = b"RIFF" + (4).to_bytes(4, "little") + b"WAVEfmt "
KEY = "b" * 32


def wait_job(client, job_id, states=("done",), timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}?compact=1")
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] in states:
            return job
        time.sleep(0.025)
    raise AssertionError(job)


def submit(client, filename="晚风.wav", **options):
    response = client.post("/api/jobs", files={"file": (filename, AUDIO)}, data=options)
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def fake_pipeline(**kw):
    path = kw["jobs_root"] / kw["job_id"]
    assert path == kw["audio_path"].parent
    assert kw["audio_path"].name == "upload.wav"
    assert not kw["create_viewer"]
    kw["cache_cb"](KEY)
    cache = kw["cache_root"] / KEY
    cache.mkdir(exist_ok=True, parents=True)
    (cache / "guitar.wav").write_bytes(AUDIO)
    kw["progress_cb"](40, "处理中")
    demo = example("tide")
    summary = {
        **demo["summary"],
        "title": kw["title"],
        "fingerprint": KEY,
        "files": {"job_dir": str(path)},
        "preview": kw["preview"],
    }
    save_json(path / "summary.json", summary)
    save_json(path / "score.json", demo["score"])
    (path / "input.wav").write_bytes(AUDIO)
    (path / "output.atex").write_text(demo["alphatex"], encoding="utf-8")
    (path / "chord_sheet.txt").write_text(demo["chords"], encoding="utf-8")
    return summary


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path, environment="test", max_upload_mb=1, max_pending=2)


def test_pages_and_examples(settings):
    with TestClient(create_app(settings, runner=fake_pipeline)) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        first = client.get("/")
        assert first.status_code == 200
        assert "alphaTab.min.js" not in first.text and ".sf2" not in first.text
        assert "httponly" in first.headers["set-cookie"].lower()
        assert "samesite=lax" in first.headers["set-cookie"].lower()
        assert "frame-ancestors 'none'" in first.headers["content-security-policy"]
        assert client.get("/library").status_code == client.get("/guide").status_code == 200
        assert client.get("/library?state=bad&p=-3").url.path == "/library"
        assert client.get("/api/jobs?state=bad").status_code == 422
        for url in ("/missing", "/examples/no", "/?job=legacy", "/api/jobs/unknown", "/data/library.sqlite3"):
            assert client.get(url).status_code == 404
        assert client.get("/api/example-audio").content == example_audio()
        for slug in EXAMPLES:
            assert client.get("/examples/" + slug).status_code == 200
            for part in ("score", "chords", "atex"):
                r = client.get(f"/api/examples/{slug}/download/{part}")
                assert r.status_code == 200 and r.content
        assert client.get("/api/jobs").json() == {"items": [], "total": 0}


def test_owner_scope_all_routes_and_cache_deletion(settings):
    app = create_app(settings, runner=fake_pipeline)
    with TestClient(app) as owner:
        guest = TestClient(app)
        job_id = submit(owner, "../私密录音.wav", prefer_mode="guitar", preview="true")
        assert len(job_id) == 32
        wait_job(owner, job_id)
        path = "/api/jobs/" + job_id
        r = owner.get(path)
        row = r.json()
        assert row["status"] == "done" and row["title"] == "私密录音"
        assert row["preview"] and row["prefer_mode"] == "guitar"
        for field in ("files", "owner", "fingerprint", "cache_key", "suffix"):
            assert field not in row and field not in row["summary"]
        assert str(settings.root).replace("\\", "\\\\") not in r.text
        assert "no-store" in r.headers["cache-control"]
        assert owner.get("/?job=" + job_id).url.path == "/jobs/" + job_id
        assert guest.get("/api/jobs").json()["total"] == 0
        assert guest.get(path).status_code == 404
        assert guest.get("/jobs/" + job_id).status_code == 404
        assert guest.patch(path, json={"favorite": True}).status_code == 404
        for action in ("cancel", "retry"):
            assert guest.post(path + "/" + action).status_code == 404
        assert guest.delete(path).status_code == 404
        for kind in DOWNLOADS:
            url = f"{path}/download/{kind}"
            assert guest.get(url).status_code == 404
            result = owner.get(url)
            assert result.status_code == 200
            assert "attachment" in result.headers["content-disposition"]
            if kind == "html":
                assert "alphaTabSource" in result.text and "../../web" not in result.text
                assert "data:font/woff2;base64," in result.text
                assert "embedded-sounds" in result.text
        assert owner.get(path + "/download/raw").status_code == 404
        copy = submit(owner, "第二次.WAV")
        wait_job(owner, copy)
        wait_job(guest, submit(guest, "访客.wav"))
        assert len(list((settings.root / "workspaces").glob("*/cache/*/guitar.wav"))) == 2
        assert owner.delete(path).status_code == 204
        assert owner.get(path).status_code == 404
        assert owner.delete(path).status_code == 404
        assert not list(settings.root.rglob(job_id))
        assert len(list(settings.root.rglob("guitar.wav"))) == 2
        assert owner.delete("/api/jobs/" + copy).status_code == 204
        assert len(list(settings.root.rglob("guitar.wav"))) == 1
        assert guest.get("/api/jobs").json()["total"] == 1
        guest.close()


def test_query_persistence_and_favorites(settings):
    app = create_app(settings, runner=fake_pipeline)
    with TestClient(app) as client:
        first = submit(client, "独奏_100%.wav")
        wait_job(client, first)
        second = submit(client, "BLUE.wav")
        wait_job(client, second)
        assert client.get("/api/jobs?limit=1").json()["items"][0]["job_id"] == second
        assert client.get("/api/jobs?offset=1").json()["items"][0]["job_id"] == first
        assert client.get("/api/jobs?limit=51").status_code == 422
        assert client.get("/api/jobs?q=blue").json()["total"] == 1
        assert client.get("/api/jobs", params={"q": "%"}).json()["total"] == 1
        assert client.get("/api/jobs?state=active").json()["total"] == 0
        assert client.get("/api/jobs?state=done").json()["total"] == 2
        assert client.patch("/api/jobs/" + first, json={"favorite": True}).status_code == 200
        assert client.get("/api/jobs?state=favorite").json()["total"] == 1
        assert "独奏_100%" in client.get("/library?state=favorite").text
        cookies = client.cookies
    with TestClient(create_app(settings, runner=fake_pipeline)) as restarted:
        restarted.cookies.update(cookies)
        assert restarted.get("/api/jobs/" + first).json()["favorite"] is True
        assert restarted.get("/api/jobs").json()["total"] == 2


def test_upload_validation_and_origin(settings):
    with TestClient(create_app(settings, runner=fake_pipeline)) as client:
        for filename, data, status in (
            ("fake.wav", b"hello world", 415),
            ("test.exe", AUDIO, 415),
            ("test.mp3", AUDIO, 415),
            ("empty.wav", b"", 422),
            ("large.wav", AUDIO + b"x" * 1048576, 413),
            ("too-large.wav", b"X" * 1200000, 413),
        ):
            assert client.post("/api/jobs", files={"file": (filename, data)}).status_code == status
        assert (
            client.post("/api/jobs", files={"file": ("a.wav", AUDIO)}, data={"prefer_mode": "no"}).status_code
            == 422
        )
        assert (
            client.post("/api/jobs", files={"file": ("a.wav", AUDIO)}, data={"preview": "??"}).status_code
            == 422
        )
        assert client.post("/api/jobs", headers={"origin": "https://elsewhere.invalid"}).status_code == 403
        assert client.post("/api/jobs", headers={"sec-fetch-site": "cross-site"}).status_code == 403
        assert client.get("/", headers={"host": "other.invalid"}).status_code == 400
        assert client.get("/api/jobs").json()["total"] == 0
        assert not list(settings.root.rglob("upload.*"))


def test_running_and_queued_cancel_retry(settings):
    start, release = threading.Event(), threading.Event()

    def held(**kw):
        start.set()
        while not release.wait(0.025):
            if kw["cancel_cb"]():
                raise PipelineCancelled
        return fake_pipeline(**kw)

    with TestClient(create_app(settings, runner=held)) as client:
        first = submit(client)
        assert start.wait(4)
        second = submit(client)
        assert client.post("/api/jobs", files={"file": ("three.wav", AUDIO)}).status_code == 429
        assert len(list(settings.root.rglob("upload.wav"))) == 2
        assert client.delete("/api/jobs/" + first).status_code == 409
        assert client.post(f"/api/jobs/{first}/retry").status_code == 409
        assert client.get(f"/api/jobs/{second}/download/audio").status_code == 404
        assert client.post(f"/api/jobs/{second}/cancel").json()["status"] == "cancelled"
        assert client.post(f"/api/jobs/{first}/cancel").status_code == 200
        wait_job(client, first, ("cancelled",))
        release.set()
        assert client.post(f"/api/jobs/{second}/retry").status_code == 202
        wait_job(client, second)
        assert client.post(f"/api/jobs/{second}/cancel").status_code == 409
        assert client.delete("/api/jobs/" + first).status_code == 204


def test_worker_error_does_not_leak_path_or_stop_queue(settings):
    def fail(**kw):
        if kw["title"] == "坏录音":
            raise OSError("private path " + str(kw["audio_path"]))
        return fake_pipeline(**kw)

    with TestClient(create_app(settings, runner=fail)) as client:
        job = submit(client, "坏录音.wav")
        data = wait_job(client, job, ("error",))
        assert "private" not in data["message"] and "upload" not in data["message"]
        assert client.get("/jobs/" + job).status_code == 200
        assert client.get(f"/api/jobs/{job}/download/audio").status_code == 404
        wait_job(client, submit(client))


def test_recovery_and_isolation_across_environments(settings):
    db = Library(settings)
    db.initialize()
    for i in ("1", "2"):
        db.enqueue(OWNER, i * 32, "录音", ".wav", False, "auto", False)
    running = db.claim()
    db.progress(OWNER, running["job_id"], 44, "测试")
    db.progress(OWNER, running["job_id"], 12, "新的进度")
    assert db.get(OWNER, running["job_id"])["progress"] == 44
    db.recover()
    assert db.get(OWNER, running["job_id"])["status"] == "error"
    assert db.claim()["job_id"] == "2" * 32
    assert db.list(ANOTHER)["total"] == 0
    for env in ("development", "production"):
        other = Library(Settings(data_dir=settings.data_dir, environment=env))
        other.initialize()
        assert db.path != other.path and other.list(OWNER)["total"] == 0
        assert db.settings.workspace(OWNER) != other.settings.workspace(OWNER)
    with pytest.raises(ValueError):
        Settings(environment="../production")
    with pytest.raises(ValueError):
        settings.job_dir(OWNER, "../outside")


def test_concurrent_capacity_is_atomic(settings):
    db = Library(settings)
    db.initialize()

    def enqueue(n):
        try:
            db.enqueue(OWNER, str(n) * 32, "音频", ".wav", False, "auto", False)
            return True
        except QueueFull:
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(enqueue, range(6))) == settings.max_pending
        claimed = list(pool.map(lambda _: db.claim(), range(6)))
        ids = [item["job_id"] for item in claimed if item]
        assert len(ids) == len(set(ids)) == 2


def test_one_process_per_data_root(settings):
    with TestClient(create_app(settings, runner=fake_pipeline)):
        with pytest.raises(RuntimeError, match="另一服务"):
            with TestClient(create_app(settings, runner=fake_pipeline)):
                pass


def test_sqlite_newer_schema_is_not_overwritten(settings):
    db = Library(settings)
    db.initialize()
    with db.connect() as conn:
        conn.execute("PRAGMA user_version=999")
    with pytest.raises(RuntimeError, match="更高版本"):
        db.initialize()


def test_data_root_never_shared_as_web_assets(tmp_path):
    with pytest.raises(ValueError, match="Web"):
        Settings(data_dir=WEB / "static")
    for setting in ({"max_pending": 0}, {"max_upload_mb": -1}, {"environment": "../../bad"}):
        with pytest.raises(ValueError):
            Settings(data_dir=tmp_path, **setting)


def test_chunked_body_limit_and_incomplete_upload(settings):
    with TestClient(create_app(settings, runner=fake_pipeline)) as client:

        def chunks():
            yield b'--agt\r\nContent-Disposition: form-data; name="file"; filename="song.wav"\r\n\r\n' + AUDIO
            for _ in range(20):
                yield b"a" * 65536
            yield b"\r\n--agt--\r\n"

        response = client.post(
            "/api/jobs", content=chunks(), headers={"Content-Type": "multipart/form-data; boundary=agt"}
        )
        assert response.status_code == 413
        assert not list(settings.root.rglob("upload.*"))


def test_search_limits_and_pagination(settings):
    with TestClient(create_app(settings, runner=fake_pipeline)) as client:
        for number in range(1, 5):
            wait_job(client, submit(client, f"曲目_{number}.wav"))
        batch = client.get("/api/jobs", params={"q": "_", "offset": 1, "limit": 2}).json()
        assert batch["total"] == 4
        assert [item["title"] for item in batch["items"]] == ["曲目_3", "曲目_2"]
        assert client.get("/api/jobs", params={"q": "%"}).json()["total"] == 0
        assert client.get("/api/jobs", params={"limit": 100}).status_code == 422
        assert client.get("/api/jobs", params={"q": "z" * 101}).status_code == 422
        last = client.get("/library", params={"state": "done", "q": "曲目", "p": 500})
        assert last.url.params["p"] == "1" and last.url.params["q"] == "曲目"
        assert last.url.params["state"] == "done" and "曲目_4" in last.text
        assert "没有符合条件" in client.get("/library?p=500&q=缺失").text


def test_one_time_workspace_restore_keeps_private_data_and_revokes_previous_browser(settings):
    app = create_app(settings, runner=fake_pipeline)
    with TestClient(app) as original:
        guest = TestClient(app)
        job_id = submit(original)
        wait_job(original, job_id)
        resource = "/api/jobs/" + job_id
        old_cookie = original.cookies[settings.cookie_name]
        assert guest.post("/api/library/recovery").status_code == 409
        assert guest.post("/api/library/restore", content=b"bad").status_code == 422
        stale = original.post("/api/library/recovery").content
        response = original.post("/api/library/recovery")
        assert response.status_code == 200 and response.headers["cache-control"] == "private, no-store"
        key = response.content
        assert stale != key and key.startswith(b"AGT1-")
        assert old_cookie.encode() not in key and job_id.encode() not in key
        assert guest.post("/api/library/restore", content=stale).status_code == 409
        assert guest.get(resource).status_code == 404
        assert original.post("/api/library/restore", content=key).status_code == 409
        db = app.state.library
        with db.connect() as conn:
            row = dict(conn.execute("SELECT * FROM library_access").fetchone())
            assert key.decode().strip() not in str(row) and old_cookie not in str(row)
        assert guest.post("/api/library/restore", content=key).status_code == 204
        assert guest.get(resource).status_code == 200
        assert original.get(resource).status_code == 404
        assert original.post("/api/library/restore", content=key).status_code == 409
        assert original.delete(resource).status_code == 404
        third_key = guest.post("/api/library/recovery").content
        assert original.post("/api/library/restore", content=third_key).status_code == 204
        assert guest.get(resource).status_code == 404
        assert original.get(resource).status_code == 200
        cookies = original.cookies
    with TestClient(create_app(settings)) as restarted:
        restarted.cookies.update(cookies)
        assert restarted.get(resource).status_code == 200
        unused = restarted.post("/api/library/recovery").content
        assert restarted.delete(resource).status_code == 204
        assert restarted.post("/api/library/restore", content=unused).status_code == 409


def test_recovery_is_atomic_and_migration_preserves_jobs(settings):
    db = Library(settings)
    db.initialize()
    db.enqueue(OWNER, "1" * 32, "旧曲谱", ".wav", True, "auto", True)
    with db.connect() as conn:
        conn.executescript("DROP TABLE library_access; PRAGMA user_version=1;")
    db.initialize()
    assert db.get(OWNER, "1" * 32)["title"] == "旧曲谱"
    db.create_recovery_key(OWNER, OWNER, KEY * 2)

    def restore(number):
        credential = f"{number:064x}"
        try:
            db.restore_access(ANOTHER, KEY * 2, credential)
            return db.resolve(credential)
        except JobConflict:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(restore, range(8)))
    assert results.count(OWNER) == 1 and results.count(None) == 7
    assert db.resolve(OWNER) is None


def test_same_host_and_environment_with_different_data_roots(settings, tmp_path):
    first = create_app(settings, runner=fake_pipeline)
    second_settings = Settings(data_dir=tmp_path / "另一目录", environment="test")
    second = create_app(second_settings, runner=fake_pipeline)
    assert settings.cookie_name != second_settings.cookie_name
    with TestClient(first) as original, TestClient(second) as browser:
        old_job = submit(original)
        wait_job(original, old_job)
        recovery = original.post("/api/library/recovery").content
        new_job = submit(browser)
        wait_job(browser, new_job)
        # Simulate one cookie jar for two ports on the same loopback host.
        other_port = TestClient(first)
        other_port.cookies.update(browser.cookies)
        assert other_port.get("/api/jobs").json()["total"] == 0
        assert other_port.post("/api/library/restore", content=recovery).status_code == 204
        browser.cookies.update(other_port.cookies)
        assert browser.get("/api/jobs/" + new_job).status_code == 200
        assert browser.get("/api/jobs/" + old_job).status_code == 404
        assert other_port.get("/api/jobs/" + old_job).status_code == 200
        assert original.get("/api/jobs/" + old_job).status_code == 404


def test_legacy_cookie_only_migrates_into_known_library(settings, tmp_path):
    with TestClient(create_app(settings, runner=fake_pipeline)) as browser:
        job_id = submit(browser)
        wait_job(browser, job_id)
        old_token = browser.cookies[settings.cookie_name]
        browser.cookies.clear()
        browser.cookies.set("agt_test", old_token)
        assert browser.get("/api/jobs/" + job_id).status_code == 200
        assert browser.cookies[settings.cookie_name] == old_token
    unrelated = Settings(data_dir=tmp_path / "new", environment="test")
    with TestClient(create_app(unrelated)) as browser:
        browser.cookies.set("agt_test", old_token)
        assert browser.get("/api/jobs").json()["total"] == 0
        assert browser.cookies[unrelated.cookie_name] != old_token
