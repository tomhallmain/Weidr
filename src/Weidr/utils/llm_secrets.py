"""The LLM API keys, kept in Weidr's encrypted password store rather than in
config.json: the key of the LLM server (LLM_API_KEY_ID) and that of the
server asked again after a refusal (REFUSAL_RETRY_API_KEY_ID). Each id is
also the name of the config.json key that may hold it.

A key found in config.json (written before the store was used, or by hand)
is moved into the store on first use and removed from the file. Decrypted
keys are held in memory after the first read, since every LLM client build
asks for them.
"""

from __future__ import annotations

import os
import threading
from typing import Dict

from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("llm_secrets")

LLM_API_KEY_ID = "llm_api_key"
REFUSAL_RETRY_API_KEY_ID = "llm_refusal_retry_api_key"
API_KEY_IDS = (LLM_API_KEY_ID, REFUSAL_RETRY_API_KEY_ID)

_lock = threading.Lock()
_cached: Dict[str, str] = {}


def _store_available() -> bool:
    # Tests must not read or write the user's real key store.
    return not os.environ.get("PYTEST_CURRENT_TEST")


def _check_key_id(key_id: str) -> None:
    if key_id not in API_KEY_IDS:
        raise ValueError(f"Unknown LLM API key id: {key_id!r}")


def get_llm_api_key(config_obj=None, key_id: str = LLM_API_KEY_ID) -> str:
    """The API key *key_id*: from the store for the global config, else the
    config object's own value."""
    from Weidr.utils.config import config

    _check_key_id(key_id)
    c = config if config_obj is None else config_obj
    if c is not config or not _store_available():
        return getattr(c, key_id, "") or ""
    with _lock:
        plaintext = (getattr(c, key_id, "") or "").strip()
        if plaintext:
            _move_into_store(c, key_id, plaintext)
            return plaintext
        if key_id not in _cached:
            _cached[key_id] = _read_store(key_id)
        return _cached[key_id]


def set_llm_api_key(value: str, key_id: str = LLM_API_KEY_ID) -> bool:
    """Store *value* as *key_id*, or delete the stored key when it is empty.
    False when the store could not be written."""
    _check_key_id(key_id)
    value = (value or "").strip()
    if not _store_available():
        return False
    from Weidr.utils.constants import AppInfo
    from Weidr.utils.encryptor import delete_stored_password, store_encrypted_password

    with _lock:
        try:
            if value:
                if not store_encrypted_password(AppInfo.SERVICE_NAME, AppInfo.APP_IDENTIFIER,
                                                key_id, value):
                    return False
            else:
                delete_stored_password(AppInfo.SERVICE_NAME, AppInfo.APP_IDENTIFIER, key_id)
        except Exception as e:
            logger.error(_("Could not store the LLM API key: {0}").format(e))
            return False
        _cached[key_id] = value
        return True


def _read_store(key_id: str) -> str:
    from Weidr.utils.constants import AppInfo
    from Weidr.utils.encryptor import retrieve_encrypted_password

    try:
        return retrieve_encrypted_password(AppInfo.SERVICE_NAME, AppInfo.APP_IDENTIFIER, key_id) or ""
    except Exception as e:
        logger.error(_("Could not read the stored LLM API key: {0}").format(e))
        return ""


def _move_into_store(c, key_id: str, plaintext: str) -> None:
    """Called with _lock held."""
    from Weidr.utils.constants import AppInfo
    from Weidr.utils.encryptor import store_encrypted_password

    try:
        stored = store_encrypted_password(AppInfo.SERVICE_NAME, AppInfo.APP_IDENTIFIER,
                                          key_id, plaintext)
    except Exception as e:
        logger.error(_("Could not store the LLM API key: {0}").format(e))
        return
    if not stored:
        logger.error(_("Could not store the LLM API key; it stays in config.json"))
        return
    _cached[key_id] = plaintext
    errors = c.apply_and_persist({key_id: ""})
    if errors:
        logger.warning(_("The LLM API key is now stored encrypted, but could not be removed "
                         "from config.json: {0}").format("; ".join(errors)))
    else:
        logger.info(_("The LLM API key was moved from config.json into encrypted storage"))
