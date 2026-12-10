"""console_io: what gives the windowed Windows build (the only executable of
the bundle) a working stdout, and how main.py takes its switches out of argv.
Ported from the SYNCtime branch's tests/test_launcher.py.

The terminal cases (AttachConsole, AllocConsole) need a real windowed process
started from a terminal; the frozen --test in CI starts it redirected.
"""
import os
import sys

import pytest

from syncmoss import console_io


def test_consume_flag_removes_every_occurrence():
    argv = ['app', '--console', 'x', '--console']
    assert console_io.consume_flag(argv, '--console') is True
    assert argv == ['app', 'x']
    assert console_io.consume_flag(argv, '--console') is False


def test_consume_flag_accepts_several_names():
    argv = ['app', '-V']
    assert console_io.consume_flag(argv, '--version', '-V') is True
    assert argv == ['app']


def test_consume_flag_is_case_insensitive_and_exact():
    argv = ['app', '--Test', '--test-again', 'x']
    assert console_io.consume_flag(argv, '--test') is True
    assert argv == ['app', '--test-again', 'x']          # not a prefix match


def test_version_prints_the_version_and_starts_nothing(monkeypatch, capsys):
    """``syncmoss --version``: the version line, exit code 0, and no pool,
    compiling, window or update check."""
    import numba  # noqa: F401 -- loaded first: main.py's import leaves numba's folder alone (jit_cache.configure)
    import syncmoss.main as main_module
    monkeypatch.setattr(sys, 'argv', ['syncmoss', '--version'])
    monkeypatch.setattr(main_module, 'new_pool', lambda: pytest.fail("a pool was started"))
    monkeypatch.setattr(main_module, 'compile_if_needed', lambda *a, **k: pytest.fail("compiling was started"))
    monkeypatch.setattr(main_module.update_check, 'start', lambda *a, **k: pytest.fail("the update check was started"))
    assert main_module.main() == 0
    assert capsys.readouterr().out.strip() == f"SYNCmoss {main_module.__VERSION__}"


@pytest.mark.parametrize('switch', ['--help', '-h'])
def test_help_lists_every_switch_and_starts_nothing(monkeypatch, capsys, switch):
    """``syncmoss --help``: every switch main() takes out of sys.argv is
    listed (read from main.py's consume_flag calls, so a new switch left out
    of the list fails here), exit code 0, and no pool, compiling, window or
    update check."""
    import ast
    import inspect
    import numba  # noqa: F401 -- loaded first: main.py's import leaves numba's folder alone (jit_cache.configure)
    import syncmoss.main as main_module
    taken = {arg.value for node in ast.walk(ast.parse(inspect.getsource(main_module)))
             if isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'consume_flag'
             for arg in node.args[1:] if isinstance(arg, ast.Constant)}
    assert {'--help', '-h', '--version', '--fresh', '--compile', '--console'} <= taken
    monkeypatch.setattr(sys, 'argv', ['syncmoss', switch])
    monkeypatch.setattr(main_module, 'new_pool', lambda: pytest.fail("a pool was started"))
    monkeypatch.setattr(main_module, 'compile_if_needed', lambda *a, **k: pytest.fail("compiling was started"))
    monkeypatch.setattr(main_module.update_check, 'start', lambda *a, **k: pytest.fail("the update check was started"))
    assert main_module.main() == 0
    out = capsys.readouterr().out
    assert out.startswith(f"SYNCmoss {main_module.__VERSION__}")
    missing = [name for name in sorted(taken) if name not in out.replace(',', ' ').split()]
    assert not missing, f"not in --help: {missing}"


def test_enable_console_leaves_working_streams_alone():
    """The case that must never break: a normal interpreter (or a redirected
    frozen build) already has stdio, so enable_console must not replace it."""
    before = (sys.stdout, sys.stderr)
    assert console_io.enable_console() is True
    assert (sys.stdout, sys.stderr) == before


@pytest.mark.skipif(sys.platform != 'win32', reason="elsewhere a GUI binary keeps the stdio it inherited")
def test_a_windowed_build_with_redirected_output_gets_streams(monkeypatch):
    """The frozen --test in CI: started redirected, descriptor 1 is valid but
    a windowed build may have no sys.stdout on top of it."""
    assert os.fstat(1)                                     # valid here (pytest's capture)
    for name in ('stdin', 'stdout', 'stderr'):
        monkeypatch.setattr(sys, name, getattr(sys, name))  # restored afterwards
    monkeypatch.setattr(sys, 'stdout', None)
    monkeypatch.setattr(sys, 'stderr', None)
    assert console_io.enable_console() is True
    assert sys.stdout is not None and sys.stderr is not None
    assert sys.stdout.fileno() == 1 and sys.stderr.fileno() == 2
    print("Mössbauer δ", file=sys.stdout)                 # writes, in UTF-8
    sys.stdout.flush()
