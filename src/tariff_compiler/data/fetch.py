"""Hardened HTTP fetcher (spec §15): SSRF-safe, size-capped, redirect-capped.

Every hop: resolve the host, require every resolved address to be public, then connect to
the *validated IP* (Host header + TLS SNI carry the name, so certificates are still checked
against the hostname). A DNS answer that changes between validation and connect therefore
cannot redirect the connection (anti-rebinding). Redirects are followed manually so every
hop is re-validated.

Time is bounded twice: httpx's per-operation ``timeout`` (connect, each read) and a total
``deadline_s`` on a monotonic clock, checked before every hop and after every chunk, so a
server that drips bytes just inside the read timeout still ends with ``FetchError("timeout")``.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

USER_AGENT = "Mozilla/5.0 (compatible; utility-tariff-compiler/0.1; research benchmark)"
DEFAULT_MAX_BYTES = 60 * 1024 * 1024
DEFAULT_TIMEOUT = 30.0
DEFAULT_DEADLINE = 300.0  # total seconds for one fetch, all hops and the body included
DEFAULT_MAX_REDIRECTS = 5

Resolver = Callable[[str, int], list[str]]


class FetchError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def system_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    return list(dict.fromkeys(i[4][0] for i in infos))


def is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%")[0])
    return addr.is_global and not addr.is_multicast


def _validated_ip(host: str, port: int, resolver: Resolver) -> str:
    try:
        ipaddress.ip_address(host)
        candidates = [host]
    except ValueError:
        try:
            candidates = resolver(host, port)
        except OSError as e:
            raise FetchError("dns_error", str(e)) from e
    if not candidates:
        raise FetchError("dns_error", f"no addresses for {host}")
    bad = [ip for ip in candidates if not is_public_ip(ip)]
    if bad:
        raise FetchError("blocked_ip", f"{host} resolves to non-public {bad}")
    return candidates[0]


@dataclass(frozen=True)
class Fetched:
    url: str
    final_url: str
    status: int
    content_type: str
    body: bytes
    fetched_at: str


def fetch(
    url: str,
    *,
    client: httpx.Client | None = None,
    resolver: Resolver = system_resolver,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    timeout: float = DEFAULT_TIMEOUT,
    deadline_s: float = DEFAULT_DEADLINE,
    clock: Callable[[], float] = time.monotonic,
) -> Fetched:
    deadline = clock() + deadline_s

    def time_left() -> float:
        left = deadline - clock()
        if left <= 0:
            raise FetchError("timeout", f"over the {deadline_s:g} s total deadline")
        return left

    own = client is None
    client = client or httpx.Client(timeout=timeout, follow_redirects=False)
    try:
        current = url
        for _hop in range(max_redirects + 1):
            op = min(timeout, time_left())
            parts = urlsplit(current)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise FetchError("bad_scheme", current)
            host = parts.hostname
            port = parts.port or (443 if parts.scheme == "https" else 80)
            ip = _validated_ip(host, port, resolver)
            ip_netloc = f"[{ip}]" if ":" in ip else ip
            if parts.port:
                ip_netloc += f":{parts.port}"
            pinned = urlunsplit((parts.scheme, ip_netloc, parts.path or "/", parts.query, ""))
            host_header = host if not parts.port else f"{host}:{parts.port}"
            req = client.build_request(
                "GET",
                pinned,
                headers={"Host": host_header, "User-Agent": USER_AGENT, "Accept": "*/*"},
                extensions={"sni_hostname": host, "timeout": {"connect": op, "read": op, "write": op, "pool": op}},
            )
            try:
                resp = client.send(req, stream=True)
            except httpx.HTTPError as e:
                raise FetchError("http_error", type(e).__name__) from e
            try:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if not loc:
                        raise FetchError("bad_redirect", "missing Location")
                    current = urljoin(current, loc)
                    continue
                declared = resp.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    raise FetchError("too_large", declared)
                buf = bytearray()
                try:
                    for chunk in resp.iter_bytes():
                        buf.extend(chunk)
                        if len(buf) > max_bytes:
                            raise FetchError("too_large", f">{max_bytes}")
                        time_left()
                except httpx.HTTPError as e:
                    raise FetchError("http_error", type(e).__name__) from e
                return Fetched(
                    url=url,
                    final_url=current,
                    status=resp.status_code,
                    content_type=resp.headers.get("content-type", "").split(";")[0].strip().lower(),
                    body=bytes(buf),
                    fetched_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                )
            finally:
                resp.close()
        raise FetchError("too_many_redirects", url)
    finally:
        if own:
            client.close()


class RateLimiter:
    """Thread-safe minimum interval between calls per host (polite crawling).

    Each caller reserves the next free slot for its host under a lock, then sleeps outside it,
    so a slow host never blocks other hosts.
    """

    def __init__(self, min_interval: float = 1.0, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.min_interval = min_interval
        self._next: dict[str, float] = {}
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()

    def wait(self, host: str) -> None:
        with self._lock:
            now = self._clock()
            slot = max(now, self._next.get(host, now))
            self._next[host] = slot + self.min_interval
        if slot > now:
            self._sleep(slot - now)
