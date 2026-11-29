"""Offline unit tests for the Keenable Haystack components.

The HTTP transport is faked at the ``requests`` boundary, so these exercise
component wiring, serialization, endpoint selection, attribution headers, the
SSRF guard, HTTPS enforcement, error mapping, and Document/links construction
without a network.
"""

import pytest
from haystack import Document
from haystack.utils import Secret

from haystack_integrations.components.fetchers.keenable import KeenableFetcher
from haystack_integrations.components.websearch.keenable import KeenableWebSearch
from haystack_integrations.components.websearch.keenable import _client
from haystack_integrations.components.websearch.keenable._client import (
    KeenableError,
    keenable_post,
    normalize_key,
    reject_private_fetch_target,
    resolve_base_url,
)


class _FakeResponse:
    def __init__(self, status_code=200, json_body=None, text="", raise_on_json=False):
        self.status_code = status_code
        self._json = json_body
        self.text = text
        self._raise_on_json = raise_on_json

    @property
    def ok(self):
        return 200 <= self.status_code < 300

    def json(self):
        if self._raise_on_json:
            raise ValueError("no json")
        return self._json


class _Recorder:
    """Records the requests issued through the faked requests module.

    ``response`` is either a fixed response or a callable taking the JSON body and
    returning one (to answer each fetch batch with matching results).
    """

    last = {}
    calls = []

    def __init__(self, response):
        self._response = response
        _Recorder.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        _Recorder.last = {"method": "POST", "url": url, "json": json, "headers": headers}
        _Recorder.calls.append(_Recorder.last)
        return self._response(json) if callable(self._response) else self._response

    def get(self, *_a, **_k):
        raise AssertionError("no component should issue a GET request")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    monkeypatch.delenv("KEENABLE_API_URL", raising=False)


def _patch(monkeypatch, response):
    rec = _Recorder(response)
    monkeypatch.setattr(_client.requests, "post", rec.post)
    monkeypatch.setattr(_client.requests, "get", rec.get)


# --------------------------------------------------------------------------- #
# Component wiring + output sockets
# --------------------------------------------------------------------------- #


def test_websearch_output_sockets():
    sockets = KeenableWebSearch().__haystack_output__._sockets_dict
    assert set(sockets) == {"documents", "links"}


def test_fetcher_output_sockets():
    sockets = KeenableFetcher().__haystack_output__._sockets_dict
    assert set(sockets) == {"documents"}


def test_websearch_keyless_by_default():
    # No key in env, strict=False Secret -> resolves to None, no raise at init.
    ws = KeenableWebSearch()
    assert ws.api_key.resolve_value() is None


# --------------------------------------------------------------------------- #
# Serialization (Secret round-trips by env var name, not value)
# --------------------------------------------------------------------------- #


def test_websearch_to_from_dict(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "secret")
    ws = KeenableWebSearch(top_k=5, mode="pro", site="github.com", timeout=12.0)
    data = ws.to_dict()
    init = data["init_parameters"]
    assert init["top_k"] == 5
    assert init["mode"] == "pro"
    assert init["site"] == "github.com"
    assert init["timeout"] == 12.0
    # The raw key value must never be serialized; only the env var name is.
    assert "secret" not in str(data)
    assert init["api_key"]["env_vars"] == ["KEENABLE_API_KEY"]

    restored = KeenableWebSearch.from_dict(data)
    assert restored.top_k == 5
    assert restored.mode == "pro"
    assert restored.api_key.resolve_value() == "secret"


def test_fetcher_to_from_dict():
    f = KeenableFetcher(raise_on_failure=True, timeout=15.0)
    data = f.to_dict()
    restored = KeenableFetcher.from_dict(data)
    assert restored.raise_on_failure is True
    assert restored.timeout == 15.0


# --------------------------------------------------------------------------- #
# resolve_base_url + SSRF + key normalization
# --------------------------------------------------------------------------- #


def test_base_url_default_https():
    assert resolve_base_url() == "https://api.keenable.ai"


def test_base_url_http_public_rejected(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_URL", "http://api.keenable.ai")
    with pytest.raises(KeenableError):
        resolve_base_url()


def test_base_url_http_loopback_ok(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_URL", "http://localhost:8000")
    assert resolve_base_url() == "http://localhost:8000"


@pytest.mark.parametrize(
    "bad_base",
    [
        "https://169.254.169.254",  # AWS/GCP metadata, link-local
        "https://metadata.google.internal",  # GCP metadata host
        "https://[fe80::1]",  # IPv6 link-local
        "https://10.0.0.1",  # RFC1918 private
        "https://192.168.1.1",  # RFC1918 private
        "https://172.16.0.1",  # RFC1918 private
        "https://127.0.0.1",  # loopback over https
        "https://2130706433",  # decimal-encoded loopback
        "https://0x7f000001",  # hex-encoded loopback
    ],
)
def test_base_url_rejects_private_and_metadata(monkeypatch, bad_base):
    monkeypatch.setenv("KEENABLE_API_URL", bad_base)
    with pytest.raises(KeenableError):
        resolve_base_url()


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/x",
        "http://127.0.0.1/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/x",
        "http://metadata.google.internal/x",
        "https:///nohost",
    ],
)
def test_reject_private_fetch_target(url):
    with pytest.raises(KeenableError):
        reject_private_fetch_target(url)


def test_public_fetch_target_allowed():
    reject_private_fetch_target("https://example.com/article")
    reject_private_fetch_target("https://8.8.8.8/x")  # public numeric IP is fine


@pytest.mark.parametrize(
    "url",
    [
        "http://2130706433/secret",  # decimal form of 127.0.0.1
        "http://0x7f000001/secret",  # hex form of 127.0.0.1
        "http://0177.0.0.1/secret",  # octal-dotted form of 127.0.0.1
        "http://127.0.0.1./secret",  # trailing dot on IP literal
        "http://localhost./secret",  # trailing dot on hostname
        "http://LOCALHOST/secret",  # case
    ],
)
def test_reject_ssrf_bypass_encodings(url):
    with pytest.raises(KeenableError):
        reject_private_fetch_target(url)


def test_ipv6_public_address_allowed():
    # A globally routable IPv6 address must pass the guard.
    reject_private_fetch_target("https://[2606:4700:4700::1111]/x")


def test_normalize_key():
    assert normalize_key("  ") is None
    assert normalize_key("") is None
    assert normalize_key(None) is None
    assert normalize_key(" explicit ") == "explicit"


# --------------------------------------------------------------------------- #
# Transport: endpoint selection, attribution, errors
# --------------------------------------------------------------------------- #


def test_keyless_uses_public_path_and_attribution(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, None, 30.0)
    sent = _Recorder.last
    assert sent["url"].endswith("/v1/search/public")
    assert sent["headers"]["X-Keenable-Title"] == "Haystack"
    assert "X-API-Key" not in sent["headers"]
    assert sent["headers"]["User-Agent"].startswith("keenable-haystack/")


def test_keyed_uses_authenticated_path(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, "secret", 30.0)
    sent = _Recorder.last
    assert sent["url"].endswith("/v1/search")
    assert sent["headers"]["X-API-Key"] == "secret"


@pytest.mark.parametrize(
    ("status", "needle"),
    [(401, "authentication"), (402, "credits"), (429, "rate limit"), (500, "500")],
)
def test_error_status_mapping(monkeypatch, status, needle):
    _patch(monkeypatch, _FakeResponse(status_code=status, json_body={"message": "boom"}))
    with pytest.raises(KeenableError) as exc:
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, None, 30.0)
    assert needle in str(exc.value).lower()


@pytest.mark.parametrize("status", [401, 402, 429, 500])
def test_error_body_redacts_echoed_key(monkeypatch, status):
    # A server that echoes the X-API-Key in its error body must not leak it into
    # the KeenableError text — redacted for every status, not just 401.
    key = "sk-leak-123"
    _patch(monkeypatch, _FakeResponse(status_code=status, json_body={"message": f"got key={key}"}))
    with pytest.raises(KeenableError) as exc:
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, key, 30.0)
    assert key not in str(exc.value)
    assert "***" in str(exc.value)


def test_transport_error_does_not_use_exception_repr(monkeypatch):
    # Transport errors surface type + message, not the raw repr (which could
    # carry connection metadata from a wrapped exception).
    class _Boom(_client.requests.RequestException):
        def __repr__(self):
            return "Boom(secret-in-repr)"

    def _raise(*_a, **_k):
        raise _Boom("connection failed")

    monkeypatch.setattr(_client.requests, "post", _raise)
    with pytest.raises(KeenableError) as exc:
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, None, 30.0)
    assert "secret-in-repr" not in str(exc.value)
    assert "_Boom: connection failed" in str(exc.value)


def test_transport_error_redacts_api_key(monkeypatch):
    # Belt-and-suspenders: if an exception string ever carried the key, redact it.
    key = "sk-transport-secret-XYZ"

    def _raise(*_a, **_k):
        raise _client.requests.ConnectionError(f"failed with header key={key}")

    monkeypatch.setattr(_client.requests, "post", _raise)
    with pytest.raises(KeenableError) as exc:
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, key, 30.0)
    assert key not in str(exc.value)
    assert "***" in str(exc.value)


def test_non_json_raises(monkeypatch):
    _patch(monkeypatch, _FakeResponse(text="<html>", raise_on_json=True))
    with pytest.raises(KeenableError):
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, None, 30.0)


# --------------------------------------------------------------------------- #
# KeenableWebSearch.run -> documents + links
# --------------------------------------------------------------------------- #


def test_search_returns_documents_and_links(monkeypatch):
    body = {
        "results": [
            {"title": "T1", "url": "https://e1.com", "description": "d1"},
            {"title": "T2", "url": "https://e2.com", "description": "d2"},
        ]
    }
    _patch(monkeypatch, _FakeResponse(json_body=body))
    out = KeenableWebSearch().run(query="typescript", site="github.com", mode="pro")
    docs = out["documents"]
    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)
    assert docs[0].content == "d1"
    assert docs[0].meta["url"] == "https://e1.com"
    assert out["links"] == ["https://e1.com", "https://e2.com"]
    sent = _Recorder.last["json"]
    assert sent["query"] == "typescript"
    assert sent["site"] == "github.com"
    assert sent["mode"] == "pro"


def test_search_content_prefers_snippet_over_empty_description(monkeypatch):
    """The API returns both fields, and `description` is usually the empty one.

    Reading `description` first left every Document holding just its title, which
    is what shipped in 0.1.2 and earlier.
    """
    body = {
        "results": [
            {
                "title": "T1",
                "url": "https://e1.com",
                "description": "",
                "snippet": "the page text",
            }
        ]
    }
    _patch(monkeypatch, _FakeResponse(json_body=body))
    out = KeenableWebSearch().run(query="q")
    assert out["documents"][0].content == "the page text"
    # The raw result still reaches meta untouched, both fields included.
    assert out["documents"][0].meta["snippet"] == "the page text"
    assert out["documents"][0].meta["description"] == ""


def test_search_content_falls_back_to_description_then_title(monkeypatch):
    body = {"results": [{"title": "T", "url": "https://e.com", "description": "d"}]}
    _patch(monkeypatch, _FakeResponse(json_body=body))
    assert KeenableWebSearch().run(query="q")["documents"][0].content == "d"

    _patch(monkeypatch, _FakeResponse(json_body={"results": [{"title": "OnlyTitle", "url": "https://e.com"}]}))
    out = KeenableWebSearch().run(query="q")
    assert out["documents"][0].content == "OnlyTitle"


def test_search_top_k_sends_max_results(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch(top_k=3).run(query="q")
    assert _Recorder.last["json"]["max_results"] == 3


def test_search_without_top_k_omits_max_results(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch().run(query="q")
    assert "max_results" not in _Recorder.last["json"]


def test_search_top_k_still_trims_an_oversized_response(monkeypatch):
    body = {"results": [{"url": f"https://e{i}.com", "description": f"d{i}"} for i in range(5)]}
    _patch(monkeypatch, _FakeResponse(json_body=body))
    out = KeenableWebSearch(top_k=2).run(query="q")
    assert len(out["documents"]) == 2
    assert len(out["links"]) == 2


def test_search_exclude_domains_sent_cleaned(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch().run(query="q", exclude_domains=[" github.com ", "", "  ", "reddit.com"])
    assert _Recorder.last["json"]["exclude_domains"] == ["github.com", "reddit.com"]


@pytest.mark.parametrize("value", [None, [], ["", "  "], ""])
def test_search_blank_exclude_domains_not_sent(monkeypatch, value):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch().run(query="q", exclude_domains=value)
    assert "exclude_domains" not in _Recorder.last["json"]


def test_search_exclude_domains_bare_string_is_one_host(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch().run(query="q", exclude_domains="github.com")
    assert _Recorder.last["json"]["exclude_domains"] == ["github.com"]


def test_search_too_many_exclude_domains_rejected_before_request(monkeypatch):
    _Recorder.last = {}
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    with pytest.raises(KeenableError, match="2000"):
        KeenableWebSearch().run(query="q", exclude_domains=[f"d{i}.com" for i in range(2001)])
    assert _Recorder.last == {}


def test_search_query_time_and_date_filters_sent(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch().run(
        query="q", query_time="2026-06-01", published_after="7d", published_before=" 2026-05-01 "
    )
    sent = _Recorder.last["json"]
    assert sent["query_time"] == "2026-06-01"
    assert sent["published_after"] == "7d"
    assert sent["published_before"] == "2026-05-01"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_search_blank_string_filters_not_sent(monkeypatch, value):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch().run(query="q", query_time=value, site=value, published_after=value)
    sent = _Recorder.last["json"]
    assert {"query_time", "site", "published_after"}.isdisjoint(sent)


def test_search_default_mode_and_site(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch(
        api_key=Secret.from_token("k"), mode="pro", site="example.com"
    ).run(query="q")
    sent = _Recorder.last["json"]
    assert sent["mode"] == "pro"
    assert sent["site"] == "example.com"


def test_search_objective_sent_trimmed(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch(api_key=Secret.from_token("k")).run(
        query="q", objective="  Find the 2026 figure.  "
    )
    assert _Recorder.last["json"]["objective"] == "Find the 2026 figure."


@pytest.mark.parametrize("value", [None, "", "   "])
def test_search_blank_objective_not_sent(monkeypatch, value):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch(api_key=Secret.from_token("k")).run(query="q", objective=value)
    assert "objective" not in _Recorder.last["json"]


def test_search_overlong_objective_rejected_before_request(monkeypatch):
    _Recorder.last = {}
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    with pytest.raises(KeenableError, match="1000"):
        KeenableWebSearch(api_key=Secret.from_token("k")).run(
            query="q", objective="x" * 1001
        )
    assert _Recorder.last == {}


def test_search_objective_at_limit_counts_code_points(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    # 1,000 code points (2,000 UTF-16 units), padded with blanks that are trimmed.
    KeenableWebSearch(api_key=Secret.from_token("k")).run(
        query="q", objective=" " + "\U0001F600" * 1000 + " "
    )
    assert len(_Recorder.last["json"]["objective"]) == 1000


def test_search_bad_payload_raises(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"unexpected": True}))
    with pytest.raises(KeenableError):
        KeenableWebSearch().run(query="q")


def test_search_bad_payload_redacts_key(monkeypatch):
    # A 200 body that lacks a valid `results` but echoes the key must not leak it.
    key = "sk-echo-in-200-body"
    _patch(monkeypatch, _FakeResponse(json_body={"results": None, "debug": f"key={key}"}))
    with pytest.raises(KeenableError) as exc:
        KeenableWebSearch(api_key=Secret.from_token(key)).run(query="q")
    assert key not in str(exc.value)
    assert "***" in str(exc.value)


def test_search_keyed_endpoint(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableWebSearch(api_key=Secret.from_token("secret")).run(query="q")
    assert _Recorder.last["url"].endswith("/v1/search")
    assert _Recorder.last["headers"]["X-API-Key"] == "secret"


# --------------------------------------------------------------------------- #
# KeenableFetcher.run -> documents
# --------------------------------------------------------------------------- #


def _pages(**page):
    """Answer each fetch request with one successful page per requested URL."""

    def respond(body):
        results = [{"url": u, "content": f"body of {u}", **page} for u in body["urls"]]
        return _FakeResponse(json_body={"results": results})

    return respond


def test_fetch_returns_documents(monkeypatch):
    body = {
        "results": [
            {
                "url": "https://e.com",
                "title": "T",
                "content": "body",
                "author": "A",
                "image": "https://e.com/i.png",
                "favicon": "https://e.com/favicon.ico",
            }
        ]
    }
    _patch(monkeypatch, _FakeResponse(json_body=body))
    out = KeenableFetcher().run(urls=["https://e.com"])
    docs = out["documents"]
    assert len(docs) == 1
    assert docs[0].content == "body"
    assert docs[0].meta["url"] == "https://e.com"
    assert docs[0].meta["title"] == "T"
    assert docs[0].meta["author"] == "A"
    assert docs[0].meta["image"] == "https://e.com/i.png"
    assert docs[0].meta["favicon"] == "https://e.com/favicon.ico"


def test_fetch_keyless_posts_to_public_path(monkeypatch):
    _patch(monkeypatch, _pages())
    KeenableFetcher().run(urls=["https://e.com"])
    sent = _Recorder.last
    assert sent["method"] == "POST"
    assert sent["url"].endswith("/v1/fetch/public")
    assert sent["json"] == {"urls": ["https://e.com"]}
    assert "X-API-Key" not in sent["headers"]
    assert sent["headers"]["X-Keenable-Title"] == "Haystack"


def test_fetch_keyed_path(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "secret")
    _patch(monkeypatch, _pages())
    KeenableFetcher().run(urls=["https://e.com"])
    sent = _Recorder.last
    assert sent["method"] == "POST"
    assert sent["url"].endswith("/v1/fetch")
    assert not sent["url"].endswith("/public")
    assert sent["json"] == {"urls": ["https://e.com"]}
    assert sent["headers"]["X-API-Key"] == "secret"


def test_fetch_batches_urls_and_keeps_order(monkeypatch):
    urls = [f"https://e{i}.com" for i in range(25)]
    _patch(monkeypatch, _pages())
    out = KeenableFetcher().run(urls=urls)
    assert [len(c["json"]["urls"]) for c in _Recorder.calls] == [20, 5]
    assert [d.meta["url"] for d in out["documents"]] == urls
    assert out["documents"][24].content == "body of https://e24.com"


def test_fetch_repeated_url_sent_once_returned_per_occurrence(monkeypatch):
    _patch(monkeypatch, _pages())
    out = KeenableFetcher().run(urls=["https://a.com", "https://b.com", "https://a.com"])
    assert _Recorder.last["json"] == {"urls": ["https://a.com", "https://b.com"]}
    assert [d.meta["url"] for d in out["documents"]] == [
        "https://a.com",
        "https://b.com",
        "https://a.com",
    ]


def test_fetch_empty_urls_sends_nothing(monkeypatch):
    _patch(monkeypatch, _pages())
    assert KeenableFetcher().run(urls=[]) == {"documents": []}
    assert _Recorder.calls == []


def _one_ok_one_failed(_body):
    return _FakeResponse(
        json_body={
            "results": [
                {"url": "https://good.com", "content": "ok"},
                {"url": "https://gone.com", "error": {"status": 404, "message": "page not found"}},
            ]
        }
    )


def test_fetch_page_error_skipped_by_default(monkeypatch):
    _patch(monkeypatch, _one_ok_one_failed)
    out = KeenableFetcher().run(urls=["https://good.com", "https://gone.com"])
    assert [d.content for d in out["documents"]] == ["ok"]


def test_fetch_page_error_raises_when_configured(monkeypatch):
    _patch(monkeypatch, _one_ok_one_failed)
    with pytest.raises(KeenableError, match="404.*page not found"):
        KeenableFetcher(raise_on_failure=True).run(urls=["https://good.com", "https://gone.com"])


def test_fetch_page_error_redacts_echoed_key(monkeypatch):
    key = "sk-page-error-leak"
    body = {
        "results": [{"url": "https://e.com", "error": {"status": 500, "message": f"key={key}"}}]
    }
    _patch(monkeypatch, _FakeResponse(json_body=body))
    with pytest.raises(KeenableError) as exc:
        KeenableFetcher(api_key=Secret.from_token(key), raise_on_failure=True).run(
            urls=["https://e.com"]
        )
    assert key not in str(exc.value)
    assert "***" in str(exc.value)


@pytest.mark.parametrize(
    "body",
    [{"results": []}, {"results": None}, {"results": ["not a dict"]}, {"unexpected": True}],
)
def test_fetch_malformed_response(monkeypatch, body):
    _patch(monkeypatch, _FakeResponse(json_body=body))
    assert KeenableFetcher().run(urls=["https://e.com"]) == {"documents": []}
    with pytest.raises(KeenableError):
        KeenableFetcher(raise_on_failure=True).run(urls=["https://e.com"])


def test_fetch_failed_request_skips_its_batch_only(monkeypatch):
    def respond(body):
        if len(body["urls"]) == 20:
            return _FakeResponse(status_code=429, json_body={"message": "slow down"})
        return _pages()(body)

    _patch(monkeypatch, respond)
    urls = [f"https://e{i}.com" for i in range(22)]
    out = KeenableFetcher().run(urls=urls)
    assert [d.meta["url"] for d in out["documents"]] == urls[20:]
    with pytest.raises(KeenableError, match="429"):
        KeenableFetcher(raise_on_failure=True).run(urls=urls)


def test_fetch_skips_bad_urls_by_default(monkeypatch):
    _patch(monkeypatch, _pages())
    out = KeenableFetcher().run(urls=["ftp://e.com/x", "http://127.0.0.1/x", "https://good.com"])
    assert len(out["documents"]) == 1
    assert out["documents"][0].meta["url"] == "https://good.com"
    # Rejected URLs never reach the API.
    assert _Recorder.last["json"] == {"urls": ["https://good.com"]}


@pytest.mark.parametrize("bad_url", ["ftp://e.com/x", "http://127.0.0.1/x", "not-a-url"])
def test_fetch_raises_on_failure_when_configured(bad_url):
    with pytest.raises(KeenableError):
        KeenableFetcher(raise_on_failure=True).run(urls=[bad_url])


def test_fetch_skips_non_keenable_errors_when_tolerant(monkeypatch):
    # raise_on_failure=False must keep the run alive even if a non-KeenableError
    # escapes the transport (contract: one bad URL never fails the whole batch).
    def boom(*_a, **_k):
        raise RuntimeError("unexpected")

    f = KeenableFetcher()
    monkeypatch.setattr(f, "_fetch_batch", boom)
    assert f.run(urls=["https://good.com"]) == {"documents": []}


@pytest.mark.parametrize("bad_timeout", [0, -1.0])
def test_non_positive_timeout_rejected(bad_timeout):
    with pytest.raises(ValueError):
        KeenableWebSearch(timeout=bad_timeout)
    with pytest.raises(ValueError):
        KeenableFetcher(timeout=bad_timeout)


@pytest.mark.parametrize("bad_top_k", [0, -1, 51, 2.5, True])
def test_out_of_range_top_k_rejected(bad_top_k):
    with pytest.raises(ValueError):
        KeenableWebSearch(top_k=bad_top_k)


@pytest.mark.parametrize("top_k", [1, 50])
def test_top_k_bounds_accepted(top_k):
    assert KeenableWebSearch(top_k=top_k).top_k == top_k
