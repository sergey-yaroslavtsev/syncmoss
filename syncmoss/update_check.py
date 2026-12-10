"""Is a newer SYNCmoss released? Asked once at a usual start (main.py; never by
the tests, --test or --compile), in a thread of its own, so the window never
waits for it.

The question is one HTTPS read of PyPI's page of the package (PYPI_JSON_URL,
JSON): nothing is sent but the request, nothing is downloaded or installed.
PyPI gets each release last, after the GitHub release with the binaries
(.github/workflows/release.yml), so a version found there can be downloaded.
No answer within TIMEOUT seconds, no network, a proxy or a firewall in the way,
anything else unexpected: nothing is said, the program goes on as always. A
newer version brings a small window that does not block the program.
"""
import json
import os
import re
import ssl
import sys
import threading
import urllib.request

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QMessageBox

from syncmoss.constants import PYPI_JSON_URL, RELEASES_URL

# Seconds the connection, and each read of the answer, may take
TIMEOUT = 5
# How often the window looks whether the thread has its answer, ms
POLL_MS = 500

# The trusted certificates of macOS and Linux, one file each. A frozen app's
# own OpenSSL looks for them where the build machine kept them (on macOS:
# nowhere), so the system's file is added. Windows: Python reads its store.
_CA_FILES = ('/etc/ssl/cert.pem', '/etc/ssl/certs/ca-certificates.crt', '/etc/pki/tls/certs/ca-bundle.crt')


def _tls_context():
    """The default HTTPS checks, with the system's certificates added (_CA_FILES)."""
    context = ssl.create_default_context()
    for path in _CA_FILES:
        if os.path.isfile(path):
            context.load_verify_locations(cafile=path)
            break
    return context


def latest_version():
    """The newest SYNCmoss on PyPI ('0.9.1'), or None: no answer within
    TIMEOUT seconds, no network, anything unexpected."""
    try:
        with urllib.request.urlopen(PYPI_JSON_URL, timeout=TIMEOUT, context=_tls_context()) as answer:
            return str(json.load(answer)['info']['version'])
    except Exception:       # whatever stopped it, the program goes on
        return None


def _parts(version):
    """'0.8.10' -> (0, 8, 10), zeros at the end dropped (0.9 is 0.9.0); None
    for anything but numbers and dots, so a pre-release ('0.9.0rc1') is never
    offered."""
    if version is None or not re.fullmatch(r'\d+(\.\d+)*', version):
        return None
    parts = [int(part) for part in version.split('.')]
    while parts and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def newer_version(current, latest):
    """`latest` when it is a later release than `current`, else None."""
    new, old = _parts(latest), _parts(current)
    return latest if new is not None and old is not None and new > old else None


def notice(window, current, latest):
    """The window that says `latest` is out, over `window`; it does not block
    the program. The link opens the release page; a pip install also gets the
    command, which can be selected and copied."""
    text = f'SYNCmoss {latest} is out (this is {current}): <a href="{RELEASES_URL}">release page</a>'
    if not getattr(sys, 'frozen', False):
        text += '<br>pip install --upgrade syncmoss'
    box = QMessageBox(QMessageBox.Icon.Information, "New version", text, QMessageBox.StandardButton.Ok, window)
    box.setTextFormat(Qt.TextFormat.RichText)
    box.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
    box.setWindowModality(Qt.WindowModality.NonModal)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    box.show()
    return box


def start(window, current):
    """At a usual start, `window` shown: latest_version() asked in a daemon
    thread (one stuck in a lookup does not hold the program at its exit), its
    answer taken up in the GUI thread by a timer of `window` every POLL_MS (no
    Qt call from the thread), notice() if it is newer than `current`. Returns
    the timer: it stops once the answer is in."""
    answer = []
    thread = threading.Thread(target=lambda: answer.append(latest_version()),
                              name='SYNCmoss update check', daemon=True)
    timer = QTimer(window)
    timer.setInterval(POLL_MS)

    def look():
        if thread.is_alive():
            return
        timer.stop()
        latest = newer_version(current, answer[0] if answer else None)
        if latest is not None:
            notice(window, current, latest)

    timer.timeout.connect(look)
    thread.start()
    timer.start()
    return timer
