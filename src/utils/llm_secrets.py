"""The LLM API key, kept in Weidr's encrypted password store rather than in
config.json.

A key found in config.json (written before the store was used, or by hand)
is moved into the store on first use and removed from the file. The
decrypted key is held in memory after the first read, since every LLM
client build asks for it.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

from utils.logging_setup import get_logger
from utils.translations import I18N

_ = I18N._

logger = get_logger("llm_secrets")

LLM_API_KEY_ID = "llm_api_key"

_lock = threading.Lock()
_cached: Optional[str] = None


def _store_available() -> bool:
    # Tests must not read or write the user's real key store.
    return not os.environ.get("PYTEST_CURRENT_TEST")


def get_llm_api_key(config_obj=None) -> str:
    """The API key: from the store for the global config, else the config
    object's own value."""
    from utils.config import config

    c = config if config_obj is None else config_obj
    if c is not config or not _store_available():
        return getattr(c, "llm_api_key", "") or ""
    global _cached
    with _lock:
        plaintext = (getattr(c, "llm_api_key", "") or "").strip()
        if plaintext:
            _move_into_store(c, plaintext)
            return plaintext
        if _cached is None:
            _cached = _read_store()
        return _cached


def set_llm_api_key(value: str) -> bool:
    """Store *value*, or delete the stored key when it is empty. False when
    the store could not be written."""
    global _cached
    value = (value or "").strip()
    if not _store_available():
        return False
    from utils.constants import AppInfo
    from utils.encryptor import delete_stored_password, store_encrypted_password

    with _lock:
        try:
            if value:
                if not store_encrypted_password(AppInfo.SERVICE_NAME, AppInfo.APP_IDENTIFIER,
                                                LLM_API_KEY_ID, value):
                    return False
            else:
                delete_stored_password(AppInfo.SERVICE_NAME, AppInfo.APP_IDENTIFIER, LLM_API_KEY_ID)
        except Exception as e:
            logger.error(_("Could not store the LLM API key: {0}").format(e))
            return False
        _cached = value
        return True


def _read_store() -> str:
    from utils.constants import AppInfo
    from utils.encryptor import retrieve_encrypted_password

    try:
        return retrieve_encrypted_password(AppInfo.SERVICE_NAME, AppInfo.APP_IDENTIFIER, LLM_API_KEY_ID) or ""
    except Exception as e:
        logger.error(_("Could not read the stored LLM API key: {0}").format(e))
        return ""


def _move_into_store(c, plaintext: str) -> None:
    """Called with _lock held."""
    global _cached
    from utils.constants import AppInfo
    from utils.encryptor import store_encrypted_password

    try:
        stored = store_encrypted_password(AppInfo.SERVICE_NAME, AppInfo.APP_IDENTIFIER,
                                          LLM_API_KEY_ID, plaintext)
    except Exception as e:
        logger.error(_("Could not store the LLM API key: {0}").format(e))
        return
    if not stored:
        logger.error(_("Could not store the LLM API key; it stays in config.json"))
        return
    _cached = plaintext
    errors = c.apply_and_persist({"llm_api_key": ""})
    if errors:
        logger.warning(_("The LLM API key is now stored encrypted, but could not be removed "
                         "from config.json: {0}").format("; ".join(errors)))
    else:
        logger.info(_("The LLM API key was moved from config.json into encrypted storage"))
