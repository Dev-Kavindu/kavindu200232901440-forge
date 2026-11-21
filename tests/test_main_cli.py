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