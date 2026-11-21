from forge.main import run


def test_main_cli_headless_mode(capsys):
    code = run(["-p", "Check status", "--output-format", "stream-json"])
    assert code == 0
    out = capsys.readouterr().out
    assert "FORGE received: Check status" in out


def test_main_cli_default_banner(capsys):
    code = run([])
    assert code == 0
    assert "FORGE CLI ready" in capsys.readouterr().out


def test_main_cli_explicit_dry_run(capsys):
    code = run(["-p", "Offline goal", "--dry-run", "--allow-headless-approval"])
    assert code == 0
    assert "FORGE received: Offline goal" in capsys.readouterr().out


def test_main_cli_missing_resume_session(capsys):
    code = run(["-p", "Continue", "--resume", "missing-session", "--output-format", "text"])
    assert code == 1