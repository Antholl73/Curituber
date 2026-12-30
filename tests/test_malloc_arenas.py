"""Límite de arenas de malloc: solo en Linux y sin pisar un `MALLOC_ARENA_MAX` elegido a mano."""

from __future__ import annotations

import pytest

from curituber.app import malloc_arenas


class _FakeLibc:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def mallopt(self, param: int, value: int) -> int:
        self.calls.append((param, value))
        return 1


@pytest.fixture
def libc(monkeypatch: pytest.MonkeyPatch) -> _FakeLibc:
    fake = _FakeLibc()
    monkeypatch.setattr(malloc_arenas, "_libc", lambda: fake)
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    return fake


def test_limits_arenas_on_linux(monkeypatch: pytest.MonkeyPatch, libc: _FakeLibc) -> None:
    monkeypatch.setattr(malloc_arenas.sys, "platform", "linux")
    assert malloc_arenas.limit_malloc_arenas() is True
    assert libc.calls == [(-8, 2)]  # M_ARENA_MAX de glibc


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_does_nothing_outside_linux(
    monkeypatch: pytest.MonkeyPatch, libc: _FakeLibc, platform: str
) -> None:
    monkeypatch.setattr(malloc_arenas.sys, "platform", platform)
    assert malloc_arenas.limit_malloc_arenas() is False
    assert libc.calls == []


def test_respects_value_chosen_by_hand(monkeypatch: pytest.MonkeyPatch, libc: _FakeLibc) -> None:
    monkeypatch.setattr(malloc_arenas.sys, "platform", "linux")
    monkeypatch.setenv("MALLOC_ARENA_MAX", "4")
    assert malloc_arenas.limit_malloc_arenas() is False
    assert libc.calls == []


def test_libc_without_mallopt_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(malloc_arenas.sys, "platform", "linux")
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.setattr(malloc_arenas, "_libc", lambda: object())  # Sin `mallopt`
    assert malloc_arenas.limit_malloc_arenas() is False
