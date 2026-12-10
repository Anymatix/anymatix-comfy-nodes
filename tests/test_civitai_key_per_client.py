"""
Two apps attached to one machine share this engine; each holds its own Civitai
key (anymatix bug "Two apps attached to one SSH machine share one Civitai key,
so one without a key can clear the other's", 2026-12-02).
"""

import os
import sys
import threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import anymatix_credentials as creds  # noqa: E402

URL = "https://civitai.com/api/download/models/1"
KEY_A = "key-of-app-a-0123456789"
KEY_B = "key-of-app-b-9876543210"


@pytest.fixture(autouse=True)
def _clean():
    executing = {"client": None}
    creds._civitai_tokens.clear()
    creds.set_executing_client_resolver(lambda: executing["client"])
    yield executing
    creds._civitai_tokens.clear()
    creds.set_executing_client_resolver(lambda: None)


def test_a_keyless_app_does_not_clear_another_apps_key(_clean):
    creds.set_civitai_token(KEY_A, "app-a")
    creds.set_civitai_token("", "app-b")  # app B, no key, pushes before its own run
    _clean["client"] = "app-a"
    assert creds.civitai_auth_tail(URL) == f"token={KEY_A}"
    assert creds.has_civitai_token("app-a") and not creds.has_civitai_token("app-b")


def test_the_executing_prompts_client_picks_the_key(_clean):
    creds.set_civitai_token(KEY_A, "app-a")
    creds.set_civitai_token(KEY_B, "app-b")
    _clean["client"] = "app-b"
    assert creds.civitai_auth_tail(URL) == f"token={KEY_B}"
    _clean["client"] = "app-a"
    assert creds.civitai_auth_tail(URL) == f"token={KEY_A}"


def test_a_prefetch_thread_uses_the_client_that_asked(_clean):
    creds.set_civitai_token(KEY_A, "app-a")
    creds.set_civitai_token(KEY_B, "app-b")
    _clean["client"] = "app-b"  # a prompt of app B executing meanwhile
    seen = []

    def prefetch():
        with creds.acting_for("app-a"):
            seen.append(creds.civitai_auth_tail(URL))

    t = threading.Thread(target=prefetch)
    t.start()
    t.join()
    assert seen == [f"token={KEY_A}"]
    assert creds.civitai_auth_tail(URL) == f"token={KEY_B}"


def test_an_emptied_key_is_forgotten_for_its_client():
    creds.set_civitai_token(KEY_A, "app-a")
    creds.set_civitai_token("", "app-a")
    with creds.acting_for("app-a"):
        assert creds.civitai_auth_tail(URL) is None


def test_an_app_that_names_no_client_keeps_the_shared_slot(_clean):
    creds.set_civitai_token(KEY_A)  # an app from before the change
    assert creds.civitai_auth_tail(URL) == f"token={KEY_A}"
    _clean["client"] = "some-old-app-window"  # its prompt carries a client id, its push did not
    assert creds.civitai_auth_tail(URL) == f"token={KEY_A}"


def test_redaction_masks_every_clients_key():
    creds.set_civitai_token(KEY_A, "app-a")
    creds.set_civitai_token(KEY_B, "app-b")
    out = creds.redact_secrets(f"{KEY_A} and {KEY_B}")
    assert KEY_A not in out and KEY_B not in out
