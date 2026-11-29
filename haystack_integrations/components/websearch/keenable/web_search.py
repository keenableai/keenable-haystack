"""Keenable web-search component for Haystack."""

from __future__ import annotations

from typing import Any, Optional, Union

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.utils import Secret, deserialize_secrets_inplace

from haystack_integrations.components.websearch.keenable._client import (
    KeenableError,
    _redact,
    keenable_post,
    normalize_key,
)

MAX_OBJECTIVE_CHARS = 1000
MAX_RESULTS_LIMIT = 50
MAX_EXCLUDE_DOMAINS = 2000


@component
class KeenableWebSearch:
    """Searches the web with Keenable, a search engine built for AI agents.

    Mirrors the output shape of Haystack's built-in web-search components
    (``SerperDevWebSearch`` / ``SearchApiWebSearch``): ``run()`` returns
    ``documents`` (one ``Document`` per result, snippet as content, result
    fields as ``meta``) and ``links`` (the result URLs), so it is drop-in for
    pipelines wired to those.

    Keyless by default: with no API key the keyless public endpoint
    (``/v1/search/public``) is used. Provide an API key (the ``api_key`` argument
    or the ``KEENABLE_API_KEY`` environment variable) to use the authenticated
    endpoint (``/v1/search``); a key lifts the keyless hourly cap, while the
    per-second limit stays.

    The API endpoint is read from ``KEENABLE_API_URL`` (HTTPS enforced), never a
    ``run`` argument, so the search cannot be redirected to an arbitrary host.

    ### Usage

    ```python
    from haystack_integrations.components.websearch.keenable import KeenableWebSearch

    # No key -> keyless public endpoint. Set KEENABLE_API_KEY to lift the hourly cap.
    websearch = KeenableWebSearch(top_k=5)
    result = websearch.run(query="latest developments in AI agents")
    print(result["documents"])
    print(result["links"])
    ```
    """

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var("KEENABLE_API_KEY", strict=False),  # noqa: B008
        top_k: Optional[int] = None,
        mode: str = "pro",
        site: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        """
        :param api_key: Keenable API key. Falls back to ``KEENABLE_API_KEY``; when
            absent (or blank) the keyless public endpoint is used.
        :param top_k: Maximum number of results, 1 to 50, sent to the API as
            ``max_results``. Fewer come back if fewer pages match. ``None`` uses
            the API's default count.
        :param mode: Default search mode, ``"pro"`` (default). Overridable per run.
        :param site: Default single-domain restriction, e.g. ``"github.com"``.
            Overridable per run.
        :param timeout: Per-request timeout in seconds.
        """
        if timeout <= 0:
            msg = f"timeout must be a positive number of seconds, got {timeout!r}"
            raise ValueError(msg)
        if top_k is not None and (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= MAX_RESULTS_LIMIT
        ):
            msg = f"top_k must be None or an integer from 1 to {MAX_RESULTS_LIMIT}, got {top_k!r}"
            raise ValueError(msg)
        self.api_key = api_key
        self.top_k = top_k
        self.mode = mode
        self.site = site
        self.timeout = timeout

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(
            self,
            api_key=self.api_key.to_dict(),
            top_k=self.top_k,
            mode=self.mode,
            site=self.site,
            timeout=self.timeout,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KeenableWebSearch":
        deserialize_secrets_inplace(data["init_parameters"], keys=["api_key"])
        return default_from_dict(cls, data)

    @component.output_types(documents=list[Document], links=list[str])
    def run(
        self,
        query: str,
        site: Optional[str] = None,
        published_after: Optional[str] = None,
        published_before: Optional[str] = None,
        acquired_after: Optional[str] = None,
        acquired_before: Optional[str] = None,
        mode: Optional[str] = None,
        objective: Optional[str] = None,
        exclude_domains: Optional[list[str]] = None,
        query_time: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run a Keenable web search.

        :param query: The search query.
        :param site: Restrict results to a single domain (overrides the default).
        :param published_after: Only pages published after this moment: a date
            (YYYY-MM-DD), an ISO 8601 timestamp, or a relative offset such as
            ``7d`` or ``24h``. This is the filter for recent results.
        :param published_before: Only pages published before this moment (same
            formats as ``published_after``).
        :param acquired_after: Only pages indexed after this moment (same formats
            as ``published_after``).
        :param acquired_before: Only pages indexed before this moment.
        :param mode: Override the default search mode for this query.
        :param objective: Optional. Use for multi-step or ambiguous searches; omit for simple
            lookups. In one to three plain sentences, say what the search is
            for, what the query leaves out (who, where, when, which sources
            count) and what earlier searches found. Don't restate the question
            or include personal or confidential details. At most 1,000
            characters.
        :param exclude_domains: Never return results from these hosts. Each entry
            is a host name and also covers its subdomains (``"yahoo.com"`` excludes
            ``finance.yahoo.com``). At most 2,000 entries; blank entries are dropped
            and an empty list is not sent. Fewer results may come back.
        :param query_time: Leave empty for a normal search. Searches the index as it
            stood at this moment: pages acquired after it are left out. It sets no
            lower bound, so it is not a recency filter; for recent results use
            ``published_after``. Accepts an ISO 8601 timestamp, a YYYY-MM-DD date,
            a Unix epoch, or an offset back from now such as ``7d`` (units ``min``,
            ``h``, ``d``, ``w``, ``mo``, ``y``).
        :returns: A dict with ``documents`` (``list[Document]``) and ``links``
            (``list[str]``).
        """
        effective_mode = mode or self.mode
        api_key = normalize_key(self.api_key.resolve_value())

        payload: dict[str, Any] = {"query": query, "mode": effective_mode}
        if self.top_k is not None:
            payload["max_results"] = self.top_k
        for field, value in (
            ("site", site or self.site),
            ("published_after", published_after),
            ("published_before", published_before),
            ("acquired_after", acquired_after),
            ("acquired_before", acquired_before),
            ("query_time", query_time),
        ):
            # Blank values are not sent.
            value = value.strip() if isinstance(value, str) else value
            if value:
                payload[field] = value
        domains = _clean_domains(exclude_domains)
        if domains:
            payload["exclude_domains"] = domains
        # Ranking uses query and objective together; retrieval reads only the
        # query. Blank values are not sent.
        if objective and objective.strip():
            objective = objective.strip()
            if len(objective) > MAX_OBJECTIVE_CHARS:
                msg = (
                    f"objective is {len(objective)} characters; the limit is "
                    f"{MAX_OBJECTIVE_CHARS}. Shorten it to two or three sentences."
                )
                raise KeenableError(msg)
            payload["objective"] = objective

        data = keenable_post("/v1/search/public", "/v1/search", payload, api_key, self.timeout)
        results = data.get("results")
        if not isinstance(results, list):
            # Redact like _client does: a 200 body could echo the key (e.g. a
            # debug field), and it would otherwise land in the exception text.
            msg = f"Unexpected response from the Keenable search API: {_redact(repr(data)[:200], api_key)}"
            raise KeenableError(msg)

        # The API honors max_results; the slice only guards against a server
        # that returns more than asked.
        if self.top_k is not None:
            results = results[: self.top_k]

        documents: list[Document] = []
        links: list[str] = []
        for result in results:
            if not isinstance(result, dict):
                continue
            # `snippet` carries the page text; `description` is usually empty, so
            # reading it first would leave content as the bare title.
            content = (
                result.get("snippet")
                or result.get("description")
                or result.get("title")
                or ""
            )
            documents.append(Document(content=content, meta=dict(result)))
            link = result.get("url")
            if link:
                links.append(link)

        return {"documents": documents, "links": links}


def _clean_domains(domains: Union[list[str], str, None]) -> list[str]:
    """Strip ``exclude_domains`` entries and drop blanks; enforce the API's size limit.

    A bare string (as a model calling the component as a tool may send) counts as
    one host, not a sequence of characters.
    """
    if not domains:
        return []
    if isinstance(domains, str):
        domains = [domains]
    cleaned = [d.strip() for d in domains if isinstance(d, str) and d.strip()]
    if len(cleaned) > MAX_EXCLUDE_DOMAINS:
        msg = f"exclude_domains has {len(cleaned)} entries; the limit is {MAX_EXCLUDE_DOMAINS}."
        raise KeenableError(msg)
    return cleaned
