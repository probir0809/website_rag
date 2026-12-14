"""robots.txt policy, including Content-Signal (AI usage preferences).

Beyond classic ``Allow``/``Disallow``/``Crawl-delay``, many sites now publish
``Content-Signal: search=yes, ai-input=no, ai-train=no`` (contentsignals.org).
RAG grounding is the ``ai-input`` use, so a site that sets ``ai-input=no`` for
our user agent (or ``*``) is refused before a single page is fetched.

Failure semantics follow RFC 9309:
- 4xx  → no robots.txt → everything allowed
- 5xx / network error → unreachable → do NOT crawl (raise)
"""

from __future__ import annotations

import urllib.robotparser
from dataclasses import dataclass, field
from urllib.parse import urljoin

import httpx
import logfire

# Content-Signal use that covers retrieval-augmented generation.
RAG_SIGNAL = "ai-input"


class RobotsUnavailableError(RuntimeError):
    """robots.txt could not be retrieved (5xx / network); crawling is unsafe."""


class ContentSignalRefusedError(RuntimeError):
    """The site explicitly opted out of AI input (RAG) via Content-Signal."""


@dataclass(slots=True)
class RobotsPolicy:
    user_agent: str
    exists: bool
    _parser: urllib.robotparser.RobotFileParser | None = None
    content_signals: dict[str, bool] = field(default_factory=dict)
    sitemaps: list[str] = field(default_factory=list)

    def can_fetch(self, url: str) -> bool:
        if self._parser is None:
            return True
        return self._parser.can_fetch(self.user_agent, url)

    @property
    def crawl_delay(self) -> float | None:
        if self._parser is None:
            return None
        delay = self._parser.crawl_delay(self.user_agent)
        return float(delay) if delay is not None else None

    @property
    def rag_allowed(self) -> bool | None:
        """True/False if the site expressed a preference for ai-input, else None."""
        return self.content_signals.get(RAG_SIGNAL)

    def assert_rag_allowed(self) -> None:
        if self.rag_allowed is False:
            raise ContentSignalRefusedError(
                f"robots.txt sets Content-Signal {RAG_SIGNAL}=no; refusing to ingest this site"
            )


def _ua_token(user_agent: str) -> str:
    """Product token robots.txt groups match on: 'ragingest/0.1 (...)' → 'ragingest'."""
    return user_agent.split("/", 1)[0].split(" ", 1)[0].strip().lower()


def parse_content_signals(robots_txt: str, user_agent: str) -> dict[str, bool]:
    """Extract Content-Signal values that apply to ``user_agent``.

    Signals live inside User-agent groups. A group naming our token wins over
    ``*``; signals outside any group apply to everyone.
    """
    token = _ua_token(user_agent)
    global_signals: dict[str, bool] = {}
    star_signals: dict[str, bool] = {}
    own_signals: dict[str, bool] = {}

    agents: list[str] = []
    in_rules = False  # a rule line ends the run of User-agent lines of a group
    for raw_line in robots_txt.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent":
            if in_rules:
                agents, in_rules = [], False
            agents.append(value.lower())
            continue
        in_rules = True
        if key != "content-signal":
            continue
        parsed = {}
        for pair in value.split(","):
            name, sep, flag = pair.partition("=")
            if sep and flag.strip().lower() in {"yes", "no"}:
                parsed[name.strip().lower()] = flag.strip().lower() == "yes"
        if not agents:
            global_signals.update(parsed)
        elif token in agents:
            own_signals.update(parsed)
        elif "*" in agents:
            star_signals.update(parsed)

    return global_signals | star_signals | own_signals


async def load_robots(client: httpx.AsyncClient, base_url: str, user_agent: str) -> RobotsPolicy:
    url = urljoin(base_url, "/robots.txt")
    with logfire.span("robots.load", url=url) as span:
        try:
            resp = await client.get(url, headers={"User-Agent": user_agent})
        except httpx.HTTPError as exc:
            raise RobotsUnavailableError(f"{url}: {exc}") from exc

        span.set_attribute("status_code", resp.status_code)
        if 400 <= resp.status_code < 500:
            logfire.info(
                "No robots.txt at {url} ({status}); all paths allowed",
                url=url,
                status=resp.status_code,
            )
            return RobotsPolicy(user_agent=user_agent, exists=False)
        if resp.status_code >= 500:
            raise RobotsUnavailableError(f"{url}: HTTP {resp.status_code}")

        text = resp.text
        parser = urllib.robotparser.RobotFileParser()
        parser.parse(text.splitlines())
        policy = RobotsPolicy(
            user_agent=user_agent,
            exists=True,
            _parser=parser,
            content_signals=parse_content_signals(text, user_agent),
            sitemaps=list(parser.site_maps() or []),
        )
        span.set_attributes(
            {
                "content_signals": str(policy.content_signals),
                "crawl_delay": policy.crawl_delay or 0,
                "sitemaps": len(policy.sitemaps),
            }
        )
        return policy
