"""Model registry, hot swap and admin auth, with dummy models and a tmp_path registry."""
import gc
import threading
import time
import weakref

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app.cache import Cache
from app.main import create_app
from tests.dummy_model import DummyModel

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class Gated(DummyModel):
    """predict waits while `gate` is cleared; `entered` is set once a batch is running."""

    def __init__(self, version, delay=0.0):
        super().__init__(delay)
        self.version = version
        self.gate, self.entered = threading.Event(), threading.Event()
        self.gate.set()

    def predict(self, batch):
        self.entered.set()
        assert self.gate.wait(5)
        return super().predict(batch)


class Broken(DummyModel):
    def load(self):
        raise RuntimeError("stale export")


def build(name, version):
    return Broken() if version == "broken" else Gated(f"dummy-{version}")


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    from app.models import registry

    monkeypatch.setenv("FERRY_ADMIN_TOKEN", TOKEN)
    monkeypatch.setenv("FERRY_MODE", "batched")
    monkeypatch.setenv("FERRY_MAX_WAIT_MS", "0")
    monkeypatch.delenv("FERRY_BACKEND", raising=False)
    monkeypatch.delenv("FERRY_CACHE", raising=False)
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path)
    for v in ("v2", "broken"):
        (tmp_path / "dummy" / v).mkdir(parents=True)
        (tmp_path / "dummy" / v / "manifest.json").write_text("{}")
    (tmp_path / "dummy" / "no-manifest").mkdir()


def client(delay=0.0, build=build):
    models = {"dummy": Gated("dummy-torch", delay)}
    return TestClient(create_app(models, build)), models


def post_in_thread(c, out, key, text):
    t = threading.Thread(target=lambda: out.__setitem__(key, c.post("/predict/dummy", json={"text": text})))
    t.start()
    return t


def test_admin_is_404_without_token(monkeypatch):
    monkeypatch.delenv("FERRY_ADMIN_TOKEN")
    c, _ = client()
    with c:
        assert c.get("/admin/models", headers=AUTH).status_code == 404
        assert c.post("/admin/models/dummy/activate/v2", headers=AUTH).status_code == 404


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": TOKEN},
                                     {"Authorization": f"Bearer {TOKEN}x"}, {"Authorization": "Bearer \u00e9".encode("latin-1")}])
def test_admin_needs_the_right_token(headers):
    c, _ = client()
    with c:
        assert c.get("/admin/models", headers=headers).status_code == 401
        assert c.post("/admin/models/dummy/activate/v2", headers=headers).status_code == 401
        assert c.get("/admin/models", headers=AUTH).status_code == 200


def test_admin_scheme_is_case_insensitive():
    c, _ = client()
    with c:
        assert c.get("/admin/models", headers={"Authorization": f"bearer {TOKEN}"}).status_code == 200


@pytest.mark.parametrize("token", [None, TOKEN])
def test_admin_routes_in_openapi_only_when_enabled(monkeypatch, token):
    if token is None:
        monkeypatch.delenv("FERRY_ADMIN_TOKEN")
    c, _ = client()
    with c:
        paths = c.get("/openapi.json").json()["paths"]
    assert any(p.startswith("/admin") for p in paths) == (token is not None)


def test_lists_versions_from_registry():
    c, _ = client()
    with c:
        assert c.get("/admin/models", headers=AUTH).json() == {"dummy": {"active": "torch", "available": ["torch", "broken", "v2"]}}
        assert c.get("/health").json()["versions"] == {"dummy": "torch"}


def test_unknown_model_or_version_is_404():
    c, _ = client()
    with c:
        assert c.post("/admin/models/nope/activate/v2", headers=AUTH).status_code == 404
        assert c.post("/admin/models/dummy/activate/no-manifest", headers=AUTH).status_code == 404


def test_activate_switches_and_same_version_is_noop():
    c, _ = client()
    with c:
        r = c.post("/admin/models/dummy/activate/v2", headers=AUTH)
        assert r.status_code == 200 and r.json() == {"model": "dummy", "previous": "torch", "active": "v2"}
        assert c.post("/admin/models/dummy/activate/v2", headers=AUTH).json() == {"model": "dummy", "previous": "v2", "active": "v2"}
        assert c.get("/health").json()["versions"] == {"dummy": "v2"}
        assert c.post("/predict/dummy", json={"text": 3}).json()["version"] == "dummy-v2"


def test_swap_happens_only_between_batches():
    c, models = client()
    old = models["dummy"]
    out = {}
    with c:
        old.gate.clear()
        t1 = post_in_thread(c, out, 1, 1)
        assert old.entered.wait(5)  # batch 1 is running on the old model
        t2 = post_in_thread(c, out, 2, 2)  # preprocessed by the old model, queued behind batch 1
        time.sleep(0.2)
        assert c.post("/admin/models/dummy/activate/v2", headers=AUTH).status_code == 200  # does not wait for batch 1
        old.gate.set()
        t1.join(), t2.join()
    assert out[1].json()["version"] == "dummy-torch" and out[1].json()["result"] == {"value": 2}
    assert out[2].json()["version"] == "dummy-v2" and out[2].json()["result"] == {"value": 4}
    assert old.batches == [1] and models["dummy"].batches == [1]


@pytest.mark.parametrize("mode", ["batched", "naive"])
def test_requests_during_swaps_all_succeed(monkeypatch, mode):
    monkeypatch.setenv("FERRY_MODE", mode)
    c, _ = client(delay=0.02)
    out = {}
    with c:
        ts = [post_in_thread(c, out, i, i) for i in range(30)]
        for v in ("v2", "torch", "v2"):
            time.sleep(0.03)
            assert c.post(f"/admin/models/dummy/activate/{v}", headers=AUTH).status_code == 200
        [t.join() for t in ts]
    assert all(r.status_code == 200 for r in out.values())
    assert [out[i].json()["result"] for i in range(30)] == [{"value": 2 * i} for i in range(30)]
    assert {r.json()["version"] for r in out.values()} <= {"dummy-torch", "dummy-v2"}


def test_concurrent_swap_is_409_and_old_model_serves_while_loading():
    loading, release = threading.Event(), threading.Event()

    class SlowLoad(Gated):
        def load(self):
            loading.set()
            assert release.wait(5)

    c, _ = client(build=lambda name, version: SlowLoad(f"dummy-{version}"))
    out = {}
    with c:
        t = threading.Thread(target=lambda: out.__setitem__("a", c.post("/admin/models/dummy/activate/v2", headers=AUTH)))
        t.start()
        assert loading.wait(5)
        assert c.post("/admin/models/dummy/activate/v2", headers=AUTH).status_code == 409
        assert c.post("/admin/models/dummy/activate/torch", headers=AUTH).status_code == 409
        assert c.post("/predict/dummy", json={"text": 1}).json()["version"] == "dummy-torch"
        release.set()
        t.join()
        assert out["a"].status_code == 200
        assert c.post("/predict/dummy", json={"text": 1}).json()["version"] == "dummy-v2"


def test_cancelled_swap_keeps_the_guard_until_the_load_ends():
    loading, release = threading.Event(), threading.Event()

    class SlowLoad(Gated):
        def load(self):
            loading.set()
            assert release.wait(5)

    c, _ = client(build=lambda name, version: SlowLoad(f"dummy-{version}"))
    # the admin router is included as a wrapper; its routes sit on original_router, without the /admin prefix
    routes = [s for r in c.app.routes for s in [r, *getattr(getattr(r, "original_router", None), "routes", [])]]
    activate = next(r.endpoint for r in routes if getattr(r, "path", "").endswith("/models/{name}/activate/{version}"))
    with c:
        request = c.portal.start_task_soon(activate, "dummy", "v2")
        assert loading.wait(5)
        request.cancel()  # e.g. shutdown cancels the handler while its thread is still loading
        time.sleep(0.1)
        loading.clear()
        assert c.post("/admin/models/dummy/activate/v2", headers=AUTH).status_code == 409
        assert not loading.is_set()  # no second load started
        release.set()
        for _ in range(50):  # the guard goes once the cancelled request's load thread ends
            if (r := c.post("/admin/models/dummy/activate/v2", headers=AUTH)).status_code != 409:
                break
            time.sleep(0.1)
        assert r.status_code == 200 and r.json()["active"] == "v2"


def test_failed_load_keeps_old_model():
    c, _ = client()
    with c:
        r = c.post("/admin/models/dummy/activate/broken", headers=AUTH)
        assert r.status_code == 500 and "stale export" in r.json()["detail"]
        assert c.get("/admin/models", headers=AUTH).json()["dummy"]["active"] == "torch"
        assert c.post("/predict/dummy", json={"text": 1}).json()["version"] == "dummy-torch"
        assert c.post("/admin/models/dummy/activate/v2", headers=AUTH).status_code == 200  # not stuck as "loading"


def test_swap_refuses_a_version_with_other_preprocessing():
    class OtherPre(DummyModel):
        def preprocess(self, raw):
            return raw

    c, _ = client(build=lambda name, version: OtherPre())
    with c:
        r = c.post("/admin/models/dummy/activate/v2", headers=AUTH)
        assert r.status_code == 500 and "preprocess" in r.json()["detail"]


@pytest.mark.parametrize("mode", ["batched", "naive"])
def test_old_model_is_freed_after_swap(monkeypatch, mode):
    monkeypatch.setenv("FERRY_MODE", mode)
    c, models = client()
    ref = weakref.ref(models["dummy"])
    with c:
        assert c.post("/predict/dummy", json={"text": 1}).json()["version"] == "dummy-torch"
        assert c.post("/admin/models/dummy/activate/v2", headers=AUTH).status_code == 200
        assert c.post("/predict/dummy", json={"text": 1}).json()["version"] == "dummy-v2"
        gc.collect()
        assert ref() is None


def test_cache_key_uses_the_serving_version(monkeypatch):
    server = fakeredis.FakeServer()
    monkeypatch.setenv("FERRY_CACHE", "1")
    monkeypatch.setattr("app.cache.from_url", lambda url, **kw: fakeredis.FakeAsyncRedis(server=server))
    c, models = client()
    old = models["dummy"]
    out = {}
    with c:
        old.gate.clear()
        t1 = post_in_thread(c, out, 1, 1)
        assert old.entered.wait(5)
        t2 = post_in_thread(c, out, 2, 2)  # cache lookup under the old version, then queued
        time.sleep(0.2)
        assert c.post("/admin/models/dummy/activate/v2", headers=AUTH).status_code == 200
        old.gate.set()
        t1.join(), t2.join()
        again = c.post("/predict/dummy", json={"text": 2}).json()
    redis = fakeredis.FakeRedis(server=server)
    assert out[2].json()["version"] == "dummy-v2"
    assert redis.exists(Cache.key(models["dummy"], 2)) and not redis.exists(Cache.key(old, 2))
    assert again["cached"] is True and again["version"] == "dummy-v2"
