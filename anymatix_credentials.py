"""
A SECRET IS NEVER A NODE INPUT.

Everything in a prompt is kept verbatim by ComfyUI: `GET /queue`, `GET /history`
and the frontend's workflow view all return it, and on a shared server anyone
who can reach the port reads them. The user's Civitai key used to travel as the
`auth` field of every Civitai url leaf, so a queue dump on a lab machine showed
it in clear text (anymatix bug "A remote ComfyUI's queue and history show the
user's Civitai token in clear text", 2026-10-09).

The key now arrives out of band: the app POSTs it to `/anymatix/credentials`
before every prompt, and it lives here, in this process's memory only. It is
never written to disk, never printed, and there is no route that reads it back.
The fetchers ask `civitai_auth_tail(url)` for the query tail they used to read
off their input, so the effective url -- and the sidecar named after it -- is
exactly what it was.

ONE KEY PER CLIENT, NOT ONE PER PROCESS. Every app attached to the same
machine shares this engine, and each one pushes its key -- or an empty one --
before its own downloads and prompts. With a single slot, an app without a key
cleared the other app's key between its push and its download, and that
download failed with a Civitai 401 (anymatix bug "Two apps attached to one
SSH machine share one Civitai key", 2026-12-02). So the key is held per
`client_id`, the id the app's prompts and websocket already carry:

- a push names its client, and an empty key clears only that client's;
- a prompt's fetcher reads the key of the client whose prompt is executing
  (ComfyUI sets `PromptServer.instance.client_id` from the prompt's
  `extra_data` for the length of its execution);
- a prefetch runs on its own thread inside `acting_for(client)`, the client
  that asked for it.

A push with no client (an app from before this change) fills the shared slot,
which is also what a lookup with no client, or for a client that never
pushed, reads: an old app keeps working exactly as before.

THE HUGGING FACE TOKEN IS HELD THE SAME WAY, for the same reason (anymatix bug
"Two apps on one SSH machine share one Hugging Face token", 2026-12-10): one
token per `client_id`, read for the client resolved exactly as above. Unlike
the Civitai tail, which is read once before a download starts, the Hub header
is read again on the download's own worker threads (segments, the parallel
download's event loop), so the acting client is a context variable and the
fetcher hands its context to every thread it starts.
"""

import contextlib
import contextvars
import functools
import re
import threading
import traceback
from typing import Callable, Optional
from urllib.parse import urlparse

_lock = threading.Lock()
SHARED = ""
"""client_id -> key. `SHARED` is the slot of a push that names no client."""
_civitai_tokens: dict = {}
_huggingface_tokens: dict = {}
"""client_id -> Hugging Face token, slots as for `_civitai_tokens`."""
_acting: contextvars.ContextVar = contextvars.ContextVar("anymatix_acting_client", default=None)
_executing_client: Callable[[], Optional[str]] = lambda: None

CIVITAI_DOWNLOAD_HOSTS = ("civitai.com", "civitai.red")

# Where a Hugging Face token is sent: the Hub itself, never the CDN it
# redirects to. requests drops `Authorization` on a redirect to another host,
# and the CDN's signed url needs none.
HUGGINGFACE_HOSTS = ("huggingface.co", "hf.co")


def _client_key(client) -> str:
    return client.strip() if isinstance(client, str) and 0 < len(client.strip()) <= 128 else SHARED


def set_civitai_token(token, client=None) -> None:
    """Replace `client`'s key. Anything that is not a non-empty string clears it -- that client's only."""
    value = token.strip() if isinstance(token, str) else ""
    key = _client_key(client)
    with _lock:
        if value:
            _civitai_tokens[key] = value
        else:
            _civitai_tokens.pop(key, None)


def has_civitai_token(client=None) -> bool:
    with _lock:
        return _client_key(client) in _civitai_tokens


def set_executing_client_resolver(resolver: Callable[[], Optional[str]]) -> None:
    """How to read the client of the prompt executing now (the pack's `__init__` wires ComfyUI's)."""
    global _executing_client
    _executing_client = resolver


@contextlib.contextmanager
def acting_for(client):
    """Downloads on this thread use `client`'s key (a prefetch's own thread)."""
    reset = _acting.set(_client_key(client))
    try:
        yield
    finally:
        _acting.reset(reset)


def _current_client() -> str:
    acting = _acting.get()
    if acting is not None:
        return acting
    try:
        return _client_key(_executing_client())
    except Exception:
        return SHARED


def _current_token() -> str:
    client = _current_client()
    with _lock:
        return _civitai_tokens.get(client) or _civitai_tokens.get(SHARED, "")


def set_huggingface_token(token, client=None) -> None:
    """Replace `client`'s Hugging Face token. Anything that is not a non-empty string clears it -- that client's only.

    Sent by the app beside the Civitai key, in the same body of
    `POST /anymatix/credentials`, for gated Hugging Face downloads.
    """
    value = token.strip() if isinstance(token, str) else ""
    key = _client_key(client)
    with _lock:
        if value:
            _huggingface_tokens[key] = value
        else:
            _huggingface_tokens.pop(key, None)


def has_huggingface_token(client=None) -> bool:
    with _lock:
        return _client_key(client) in _huggingface_tokens


def _is_huggingface_host(host: str) -> bool:
    host = (host or "").lower()
    return any(host == h or host.endswith("." + h) for h in HUGGINGFACE_HOSTS)


def huggingface_auth_headers(url) -> dict:
    """`{"Authorization": "Bearer <token>"}` for a Hugging Face Hub url when a token is set; `{}` otherwise.

    A header, never a query pair: the Hub reads no token from the url, and a
    url is what ends up in sidecars, logs and error messages.
    """
    try:
        host = urlparse(str(url or "")).hostname or ""
    except Exception:
        return {}
    if not _is_huggingface_host(host):
        return {}
    client = _current_client()
    with _lock:
        token = _huggingface_tokens.get(client) or _huggingface_tokens.get(SHARED, "")
    return {"Authorization": f"Bearer {token}"} if token else {}


def civitai_auth_tail(url) -> Optional[str]:
    """`token=<key>` for a Civitai download url when a key is set; None otherwise.

    A url that already names a token is left alone (the caller strips it: a
    token inside a url is itself a secret in the prompt, and is never used).
    """
    try:
        host = urlparse(str(url or "")).hostname or ""
    except Exception:
        return None
    if host not in CIVITAI_DOWNLOAD_HOSTS:
        return None
    token = _current_token()
    return f"token={token}" if token else None


def strip_url_token(url) -> str:
    """The url with any `token=` query pair removed."""
    from urllib.parse import parse_qsl, urlencode, urlunparse

    text = str(url or "")
    try:
        p = urlparse(text)
        pairs = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if k != "token"]
        if len(pairs) == len(parse_qsl(p.query, keep_blank_values=True)):
            return text
        return urlunparse(p._replace(query=urlencode(pairs)))
    except Exception:
        return text


_URL_SECRET = re.compile(r"([?&](?:token|api_key|apikey|access_token)=)[^&\s\"'#)]+", re.IGNORECASE)


def redact_secrets(text) -> str:
    """`text` with every url credential pair, and every key held, masked.

    A failed download's exception names the url it asked for -- requests says
    "401 Client Error: Unauthorized for url: ...?token=<key>" -- and ComfyUI
    keeps the message in `/history` and prints the traceback to its console.
    """
    out = _URL_SECRET.sub(r"\1<redacted>", str(text))
    with _lock:
        held = [t for t in _civitai_tokens.values() if t]
        held += [t for t in _huggingface_tokens.values() if t]
    for token in held:
        if token:
            out = out.replace(token, "<redacted>")
    return out


def secrets_redacted(fn):
    """A node method whose failure can never carry a secret out.

    The effective url (base plus the `token=` tail) reaches requests, and
    requests puts it in every error it raises. When the formatted failure --
    message AND the exceptions chained under it, which ComfyUI's console
    traceback prints -- holds a secret, it is re-raised with the masked message
    and no chain. Anything else, ComfyUI's interrupt included, passes untouched.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            try:
                full = "".join(traceback.format_exception(type(e), e, e.__traceback__))
            except Exception:
                full = str(e)
            if redact_secrets(full) == full:
                raise
            raise RuntimeError(redact_secrets(str(e))) from None

    return wrapper
