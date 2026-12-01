"""P0.1 hardened fetcher: SSRF controls, IP pinning, caps (spec §15). No network: MockTransport + fake DNS."""

from __future__ import annotations

import httpx
import pytest

from tariff_compiler.data.fetch import FetchError, fetch

PUBLIC = "93.184.216.34"


def dns(table):
    return lambda host, port: table[host]


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_connects_to_the_validated_ip_with_hostname_in_host_and_sni():
    seen = []

    def handler(req: httpx.Request):
        seen.append((req.url.host, req.headers["host"], req.extensions.get("sni_hostname")))
        return httpx.Response(200, content=b"%PDF-1.7 hello", headers={"content-type": "application/pdf"})

    got = fetch("https://tariffs.example.com/a.pdf?x=1", client=client(handler), resolver=dns({"tariffs.example.com": [PUBLIC]}))
    assert seen == [(PUBLIC, "tariffs.example.com", "tariffs.example.com")]
    assert (got.status, got.body, got.content_type, got.final_url) == (200, b"%PDF-1.7 hello", "application/pdf", "https://tariffs.example.com/a.pdf?x=1")


@pytest.mark.parametrize("ips", [["10.0.0.5"], ["127.0.0.1"], ["169.254.169.254"], ["::1"], ["::ffff:127.0.0.1"], [PUBLIC, "192.168.1.1"]])
def test_non_public_resolution_is_blocked_before_any_request(ips):
    calls = []
    with pytest.raises(FetchError) as ei:
        fetch("http://evil.example.com/", client=client(lambda r: calls.append(r) or httpx.Response(200)), resolver=dns({"evil.example.com": ips}))
    assert ei.value.reason == "blocked_ip" and calls == []


def test_every_redirect_hop_is_revalidated():
    def handler(req: httpx.Request):
        if req.headers["host"] == "good.example.com":
            return httpx.Response(302, headers={"location": "http://metadata.internal/latest"})
        raise AssertionError("must not connect to the internal host")

    with pytest.raises(FetchError) as ei:
        fetch("https://good.example.com/", client=client(handler),
              resolver=dns({"good.example.com": [PUBLIC], "metadata.internal": ["169.254.169.254"]}))
    assert ei.value.reason == "blocked_ip"


def test_redirect_and_size_caps():
    loop = client(lambda r: httpx.Response(301, headers={"location": "/again"}))
    with pytest.raises(FetchError) as ei:
        fetch("https://a.example.com/", client=loop, resolver=dns({"a.example.com": [PUBLIC]}), max_redirects=3)
    assert ei.value.reason == "too_many_redirects"
    big = client(lambda r: httpx.Response(200, content=b"x" * 2000))
    with pytest.raises(FetchError) as ei:
        fetch("https://a.example.com/", client=big, resolver=dns({"a.example.com": [PUBLIC]}), max_bytes=1000)
    assert ei.value.reason == "too_large"
    streamed = client(lambda r: httpx.Response(200, content=iter([b"x" * 600, b"x" * 600])))  # no Content-Length
    with pytest.raises(FetchError) as ei:
        fetch("https://a.example.com/", client=streamed, resolver=dns({"a.example.com": [PUBLIC]}), max_bytes=1000)
    assert ei.value.reason == "too_large"
    with pytest.raises(FetchError) as ei:
        fetch("file:///etc/passwd", client=big, resolver=dns({}))
    assert ei.value.reason == "bad_scheme"


@pytest.mark.network
def test_real_https_fetch_through_ip_pinning():
    got = fetch("https://example.com/", timeout=20)
    assert got.status == 200 and b"Example Domain" in got.body
