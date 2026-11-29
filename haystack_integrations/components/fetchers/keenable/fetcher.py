"""Keenable page-fetch component for Haystack."""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.utils import Secret, deserialize_secrets_inplace

# The transport lives in the websearch leaf package so it is defined once; the
# fetcher reuses it (keyed/keyless selection, attribution headers, SSRF guard).
from haystack_integrations.components.websearch.keenable._client import (
    FETCH_BATCH_SIZE,
    KeenableError,
    fetch_page_error,
    keenable_fetch,
    normalize_key,
    reject_private_fetch_target,
)

logger = logging.getLogger(__name__)


@component
class KeenableFetcher:
    """Fetches web pages via Keenable and returns their content as Documents.

    Given a list of URLs, returns one ``Document`` per successfully fetched page
    (``content`` is the page's main content as markdown; ``meta`` carries
    ``url``, ``title`` and the other fields Keenable returns for the page, such
    as ``description``, ``author``, ``image`` and ``favicon``). Pairs with
    :class:`KeenableWebSearch` — discover URLs with search, then read full pages
    here. Unlike Haystack's ``LinkContentFetcher`` + ``HTMLToDocument`` two-step,
    Keenable returns clean extracted markdown, so this is a single component that
    returns Documents directly.

    Keyless by default (``POST /v1/fetch/public``); an ``api_key`` (or
    ``KEENABLE_API_KEY``) switches to ``POST /v1/fetch``, which lifts the keyless
    hourly cap (the per-second limit stays). URLs are sent in batches of up to 20
    per request. Non-http(s) and private/internal URLs are rejected client-side
    before sending.

    ### Usage

    ```python
    from haystack_integrations.components.fetchers.keenable import KeenableFetcher

    fetcher = KeenableFetcher()
    result = fetcher.run(urls=["https://example.com/article"])
    print(result["documents"][0].content)
    ```
    """

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var("KEENABLE_API_KEY", strict=False),  # noqa: B008
        raise_on_failure: bool = False,
        timeout: float = 30.0,
    ) -> None:
        """
        :param api_key: Keenable API key. Falls back to ``KEENABLE_API_KEY``; when
            absent (or blank) the keyless public endpoint is used.
        :param raise_on_failure: If ``True``, a failed fetch raises; if ``False``
            (default, matching ``LinkContentFetcher``), the URL is logged and
            skipped so one bad URL does not fail the whole batch.
        :param timeout: Per-request timeout in seconds.
        """
        if timeout <= 0:
            msg = f"timeout must be a positive number of seconds, got {timeout!r}"
            raise ValueError(msg)
        self.api_key = api_key
        self.raise_on_failure = raise_on_failure
        self.timeout = timeout

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(
            self,
            api_key=self.api_key.to_dict(),
            raise_on_failure=self.raise_on_failure,
            timeout=self.timeout,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KeenableFetcher":
        deserialize_secrets_inplace(data["init_parameters"], keys=["api_key"])
        return default_from_dict(cls, data)

    @staticmethod
    def _check_url(url: str) -> None:
        if not url.lower().startswith(("http://", "https://")):
            msg = f"Refusing to fetch a non-http(s) URL: {url!r}"
            raise KeenableError(msg)
        reject_private_fetch_target(url)

    def _fetch_batch(
        self, urls: list[str], api_key: Optional[str]
    ) -> list[Union[Document, Exception]]:
        """Fetch distinct ``urls`` in one request; one Document or error per URL."""
        outcomes: list[Union[Document, Exception]] = []
        for page in keenable_fetch(urls, api_key, self.timeout):
            error = fetch_page_error(page, api_key)
            if error is not None:
                outcomes.append(error)
            else:
                outcomes.append(Document(content=page.get("content") or "", meta=dict(page)))
        return outcomes

    def _fail(self, url: str, error: Exception) -> None:
        if self.raise_on_failure:
            raise error
        logger.warning("Keenable could not fetch %r; skipping (%s).", url, error)

    @component.output_types(documents=list[Document])
    def run(self, urls: list[str]) -> dict[str, Any]:
        """Fetch each URL and return the extracted pages as Documents.

        :param urls: The URLs to fetch.
        :returns: A dict with ``documents`` (``list[Document]``), one per page
            fetched successfully, in the order of ``urls``.
        """
        api_key = normalize_key(self.api_key.resolve_value())

        valid: list[str] = []
        for url in urls:
            try:
                self._check_url(url)
            except Exception as e:  # noqa: BLE001 - contract: one bad URL must not fail the batch
                self._fail(url, e)
            else:
                valid.append(url)

        # The API wants each URL once per request; a repeated URL is fetched once
        # and still yields one Document per occurrence.
        distinct = list(dict.fromkeys(valid))
        outcomes: dict[str, Union[Document, Exception]] = {}
        for i in range(0, len(distinct), FETCH_BATCH_SIZE):
            batch = distinct[i : i + FETCH_BATCH_SIZE]
            try:
                outcomes.update(zip(batch, self._fetch_batch(batch, api_key)))
            except Exception as e:  # noqa: BLE001 - a failed request skips its URLs, not the run
                outcomes.update((url, e) for url in batch)

        documents: list[Document] = []
        for url in valid:
            outcome = outcomes[url]
            if isinstance(outcome, Document):
                documents.append(outcome)
            else:
                self._fail(url, outcome)
        return {"documents": documents}
