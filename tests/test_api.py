"""API session handling. Calls the helpers directly, so no models are loaded."""
import time

import api


class FakeStore:
    def __init__(self):
        self.deleted = False

    def delete_collection(self):
        self.deleted = True


def _add_session(sid: str, last_used: float) -> FakeStore:
    store = FakeStore()
    api._sessions[sid] = {"store": store, "last_used": last_used}
    return store


def test_clear_deletes_the_vectors_not_just_the_session():
    store = _add_session("s1", time.monotonic())
    assert api.clear_session("s1") == {"cleared": True}
    assert store.deleted and "s1" not in api._sessions


def test_expired_sessions_are_deleted_and_fresh_ones_kept():
    old = _add_session("old", time.monotonic() - api.SESSION_TTL_SECONDS - 1)
    fresh = _add_session("fresh", time.monotonic())
    api._sweep_expired()
    assert old.deleted and not fresh.deleted
    assert "fresh" in api._sessions
    api._sessions.clear()
