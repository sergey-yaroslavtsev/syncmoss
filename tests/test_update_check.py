"""The check for a newer release at a usual start (update_check): PyPI's answer
read, compared as numbers, shown in a window that does not block the program;
no network, a firewall or any other trouble: nothing. The network is never
touched here: urlopen, or latest_version, is replaced.
"""
import io
import json
import socket
import ssl
import sys
import threading
import time
import urllib.error

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QMessageBox, QWidget

import syncmoss.update_check as uc
from syncmoss.constants import PYPI_JSON_URL, RELEASES_URL

CURRENT = '0.8.5'
NEWER = '99.0'


def _pump_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        QCoreApplication.processEvents()
        time.sleep(0.01)


@pytest.mark.parametrize("current, latest, newer", [
    ('0.8.5', '0.8.6', '0.8.6'),
    ('0.8.9', '0.8.10', '0.8.10'),     # numbers, not text: as text '0.8.10' < '0.8.9'
    ('0.8.5', '0.9', '0.9'),
    ('0.8.5', '0.8.5', None),
    ('0.9', '0.9.0', None),            # the same release
    ('0.10.0', '0.9.9', None),         # this one is later (a source checkout before its release)
    ('0.8.5', '0.9.0rc1', None),       # a pre-release is never offered
    ('0.8.5', None, None),             # no answer
])
def test_only_a_later_release_is_newer(current, latest, newer):
    assert uc.newer_version(current, latest) == newer


def _answering(answer):
    """A stand-in for urlopen: PyPI's page given as bytes, or the trouble raised."""
    asked = {}

    def urlopen(url, timeout=None, context=None):
        asked.update(url=url, timeout=timeout, context=context)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)
    return urlopen, asked


def test_the_newest_version_is_read_from_pypi(monkeypatch):
    urlopen, asked = _answering(json.dumps({'info': {'version': '0.9.1'}, 'releases': {}}).encode())
    monkeypatch.setattr(uc.urllib.request, 'urlopen', urlopen)
    assert uc.latest_version() == '0.9.1'
    # PyPI's page of the package, never without a time limit, over checked HTTPS
    assert asked['url'] == PYPI_JSON_URL and asked['timeout'] == uc.TIMEOUT > 0
    assert asked['context'].verify_mode == ssl.CERT_REQUIRED and asked['context'].check_hostname


@pytest.mark.parametrize("answer", [
    urllib.error.URLError("no network"),                                    # no network, no name lookup, refused
    socket.timeout("timed out"),                                            # no answer within TIMEOUT
    ssl.SSLCertVerificationError("certificate verify failed"),              # a proxy that opens HTTPS
    urllib.error.HTTPError(PYPI_JSON_URL, 503, "Service Unavailable", {}, None),
    b'<html>Please log in to the network</html>',                           # a hotel's login page
    b'{"message": "Not Found"}',                                            # JSON, but not PyPI's page
], ids=['no network', 'timeout', 'certificate', 'server error', 'not JSON', 'other JSON'])
def test_any_trouble_gives_no_version(monkeypatch, answer):
    urlopen, _ = _answering(answer)
    monkeypatch.setattr(uc.urllib.request, 'urlopen', urlopen)
    assert uc.latest_version() is None


def test_the_system_certificates_are_added(monkeypatch, tmp_path):
    """A frozen app's OpenSSL does not know the system's certificates: the
    first file of _CA_FILES that exists is added; one that does not, skipped."""
    present = tmp_path / 'cert.pem'
    present.write_text('')
    monkeypatch.setattr(uc, '_CA_FILES', (str(tmp_path / 'missing.pem'), str(present), str(present)))
    loaded = []

    def load_verify_locations(self, cafile=None, capath=None, cadata=None):
        if cafile is not None:          # (on Windows the default context loads its store as cadata)
            loaded.append(cafile)
    monkeypatch.setattr(ssl.SSLContext, 'load_verify_locations', load_verify_locations)
    uc._tls_context()
    assert loaded == [str(present)]


@pytest.mark.parametrize("latest, frozen", [
    (NEWER, False), (NEWER, True), (CURRENT, False), (None, False),
], ids=['newer, pip', 'newer, frozen', 'the same', 'no answer'])
def test_a_newer_release_is_shown_without_waiting_for_it(qapp, monkeypatch, latest, frozen):
    """start() is back at once, the question still open in a daemon thread (an
    exit does not wait for it); once answered, a newer release is shown in a
    window that does not block, nothing else is."""
    answered = threading.Event()

    def latest_version():
        answered.wait(10)
        return latest
    monkeypatch.setattr(uc, 'latest_version', latest_version)
    monkeypatch.setattr(uc, 'POLL_MS', 10)
    if frozen:
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
    window = QWidget()
    try:
        before = set(threading.enumerate())
        timer = uc.start(window, CURRENT)
        [thread] = set(threading.enumerate()) - before
        assert thread.is_alive() and thread.daemon and timer.isActive()
        assert window.findChildren(QMessageBox) == []
        answered.set()
        _pump_until(lambda: not timer.isActive())
        boxes = window.findChildren(QMessageBox)
        if latest != NEWER:
            assert boxes == []
            return
        [box] = boxes
        assert box.isVisible() and box.windowModality() == Qt.WindowModality.NonModal
        assert f'SYNCmoss {NEWER} is out (this is {CURRENT})' in box.text() and RELEASES_URL in box.text()
        assert ('pip install --upgrade syncmoss' in box.text()) == (not frozen)
    finally:
        answered.set()
        shiboken6.delete(window)
