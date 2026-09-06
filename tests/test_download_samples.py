"""The sample fetcher, checked without a network.

``download`` takes its fetch as a parameter for exactly this reason: the parts
worth testing are the verification, the atomic rename and the skip, and none of
them need the internet.
"""

from __future__ import annotations

import sys
import hashlib
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "download_samples.py"

# MANIFEST.in prunes scripts/ from the sdist on purpose, and it also says the
# sdist should be able to run the suite. Both cannot be true for a module whose
# whole subject is a file the sdist does not carry, so it skips there rather than
# failing to import. The wheel job runs from the checkout and does reach it.
if not _SCRIPT.exists():  # pragma: no cover - only in an unpacked sdist
    pytest.skip(
        "scripts/download_samples.py is pruned from the sdist, so its tests cannot run from one",
        allow_module_level=True,
    )

_spec = importlib.util.spec_from_file_location("download_samples", _SCRIPT)
downloader = importlib.util.module_from_spec(_spec)
sys.modules["download_samples"] = downloader
_spec.loader.exec_module(downloader)

PAYLOAD = b"a real enough nd2" * 100


def _sample(**overrides):
    fields = {
        "name": "sample.nd2",
        "url": "https://example.invalid/sample.nd2",
        "size": len(PAYLOAD),
        "sha256": hashlib.sha256(PAYLOAD).hexdigest(),
        "description": "a stand-in",
    }
    fields.update(overrides)
    return downloader.Sample(**fields)


def _serving(payload=PAYLOAD, calls=None):
    def _fetch(url, into):
        if calls is not None:
            calls.append(url)
        into.write(payload)

    return _fetch


def test_a_good_download_lands_in_place(tmp_path) -> None:
    target = downloader.download(_sample(), tmp_path, fetch=_serving())
    assert target == tmp_path / "sample.nd2"
    assert target.read_bytes() == PAYLOAD


@pytest.mark.parametrize(
    ("override", "match"),
    [({"sha256": "0" * 64}, "sha256"), ({"size": len(PAYLOAD) + 1}, "bytes")],
    ids=["sha256", "size"],
)
def test_a_wrong_hash_is_refused_and_leaves_nothing_behind(tmp_path, override, match) -> None:
    """Both verification branches: a wrong sha256 and a wrong size."""
    with pytest.raises(ValueError, match=match):
        downloader.download(_sample(**override), tmp_path, fetch=_serving())

    assert list(tmp_path.iterdir()) == [], "a failed fetch must leave no file at all"


def test_an_interrupted_fetch_leaves_no_partial_file(tmp_path) -> None:
    def _dies(url, into):
        into.write(PAYLOAD[:20])
        raise OSError("connection reset")

    with pytest.raises(OSError, match="connection reset"):
        downloader.download(_sample(), tmp_path, fetch=_dies)

    assert list(tmp_path.iterdir()) == []


def test_a_file_already_there_is_not_fetched_again(tmp_path) -> None:
    calls: list[str] = []
    downloader.download(_sample(), tmp_path, fetch=_serving(calls=calls))
    assert len(calls) == 1

    downloader.download(_sample(), tmp_path, fetch=_serving(calls=calls))
    assert len(calls) == 1, "a verified file must not be fetched again"

    downloader.download(_sample(), tmp_path, fetch=_serving(calls=calls), force=True)
    assert len(calls) == 2, "force must fetch even when the file already verifies"


def test_a_file_that_no_longer_matches_is_fetched_again(tmp_path) -> None:
    calls: list[str] = []
    downloader.download(_sample(), tmp_path, fetch=_serving(calls=calls))
    (tmp_path / "sample.nd2").write_bytes(b"something else entirely")

    downloader.download(_sample(), tmp_path, fetch=_serving(calls=calls))

    assert len(calls) == 2
    assert (tmp_path / "sample.nd2").read_bytes() == PAYLOAD


def test_the_recorded_sample_is_a_literal_https_url() -> None:
    """No redirect through anything this repository controls, and no http."""
    for sample in downloader.SAMPLES:
        assert sample.url.startswith("https://")
        assert len(sample.sha256) == 64
        assert sample.size > 0


def test_the_module_reaches_no_network_when_imported() -> None:
    """Importing it must do nothing. Only calling it fetches.

    The real guarantee is structural, since scripts/ is not part of the
    installed package, but the module itself must also be inert on import.
    """
    spec = importlib.util.spec_from_file_location("download_samples_again", _SCRIPT)
    module = importlib.util.module_from_spec(spec)

    import urllib.request

    def _forbidden(*a, **k):
        raise AssertionError("importing the script opened a connection")

    original = urllib.request.urlopen
    urllib.request.urlopen = _forbidden
    try:
        spec.loader.exec_module(module)
    finally:
        urllib.request.urlopen = original

    assert module.SAMPLES
