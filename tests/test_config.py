import json
from datetime import date
from pathlib import Path

import pytest
from conftest import make_digest, make_paper

from arxiv_digest import cli, deliver
from arxiv_digest.config import ConfigError, load_config, write_example
from arxiv_digest.dedup import SeenStore


def test_defaults_without_a_file():
    config = load_config()
    assert config.categories == ["cs.LG"] and config.max_papers == 5 and not config.dedup


def test_file_then_flags_the_last_one_wins(tmp_path):
    Path("arxiv-digest.toml").write_text('categories = ["cs.CV"]\nmax_papers = 3\nslack = true\n')
    config = load_config()  # found in the current directory
    assert config.categories == ["cs.CV"] and config.max_papers == 3 and config.slack
    config = load_config(overrides={"max_papers": 8, "slack": False})
    assert config.categories == ["cs.CV"] and config.max_papers == 8 and not config.slack


def test_the_example_config_is_valid_and_init_does_not_overwrite():
    path = write_example()
    config = load_config(path)
    assert config.dedup and config.interests and config.outputs == [Path("digest.md")]
    with pytest.raises(ConfigError, match="already exists"):
        write_example()
    write_example(force=True)


@pytest.mark.parametrize(
    "toml, message",
    [
        ("max_paper = 3", "max_paper: Extra inputs are not permitted"),  # a typo is an error
        ("max_papers = 0", "max_papers: Input should be greater than or equal to 1"),
        ('outputs = ["digest.pdf"]', "unknown suffix"),
        ("categories = []", "categories"),
        ("max_papers = ", "arxiv-digest.toml"),  # not TOML
    ],
)
def test_bad_configs_are_rejected_with_a_clear_message(toml, message):
    Path("arxiv-digest.toml").write_text(toml)
    with pytest.raises(ConfigError, match=message):
        load_config()


def test_missing_explicit_config():
    with pytest.raises(ConfigError, match="no such file"):
        load_config(Path("nope.toml"))


def test_seen_store_round_trip_and_pruning(tmp_path):
    path = tmp_path / "state" / "seen.json"
    store = SeenStore(path, keep_days=30, today=date(2027, 1, 1))
    store.seen["2511.00001"] = "2026-11-01"  # older than 30 days: dropped on save
    store.add([make_paper(1), make_paper(2)])
    store.save()
    assert json.loads(path.read_text()) == {"2612.00001": "2027-01-01", "2612.00002": "2027-01-01"}
    later = SeenStore(path, today=date(2027, 1, 5))
    later.add([make_paper(1)])  # keeps the first day it was sent
    assert later.seen["2612.00001"] == "2027-01-01" and not path.with_suffix(".tmp").exists()


def test_corrupted_state_stops_instead_of_resending_everything(tmp_path):
    path = tmp_path / "seen.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="fix or delete it"):
        SeenStore(path)


def fake_run(calls):
    def run(categories, max_papers, **kwargs):
        calls.append(kwargs)
        digest = make_digest(2)
        digest.items = [i for i in digest.items if i.paper.arxiv_id not in (kwargs.get("exclude") or set())]
        return digest

    return run


def test_cli_reads_the_config_and_marks_papers_seen_after_success(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "run_digest", fake_run(calls))
    Path("arxiv-digest.toml").write_text('dedup = true\noutputs = ["out/digest.md"]\ninterests = ["llm"]\n')
    assert cli.main(["digest"]) == 0
    assert calls[0]["interests"] == ["llm"] and calls[0]["exclude"] == set()
    assert Path("out/digest.md").exists()
    assert set(json.loads(Path(".cache/seen.json").read_text())) == {"2612.00001", "2612.00002"}

    assert cli.main(["digest"]) == 0  # second run: everything already sent
    assert calls[1]["exclude"] == {"2612.00001", "2612.00002"}


def test_cli_nothing_new_sends_nothing(monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_digest", lambda *a, **k: make_digest(0))
    monkeypatch.setattr(cli, "post_slack", lambda digest: pytest.fail("should not post"))
    assert cli.main(["digest", "--slack"]) == 0
    assert "No new papers" in capsys.readouterr().err


def test_cli_failed_delivery_does_not_mark_papers_seen(monkeypatch):
    monkeypatch.setattr(cli, "run_digest", fake_run([]))
    monkeypatch.setattr(deliver, "load_env", lambda: None)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    assert cli.main(["digest", "--dedup", "--slack"]) == 1
    assert not Path(".cache/seen.json").exists()  # the next run tries again


def test_cli_flags_override_the_file(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "run_digest", fake_run(calls))
    Path("arxiv-digest.toml").write_text("dedup = true\nmax_papers = 3\n")
    assert cli.main(["digest", "--no-dedup", "--max-papers", "7"]) == 0
    assert calls[0]["exclude"] is None and not Path(".cache/seen.json").exists()


def test_cli_init_writes_the_example(capsys):
    assert cli.main(["init"]) == 0
    assert Path("arxiv-digest.toml").exists() and "Wrote arxiv-digest.toml" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["init"])


def test_env_file_is_read_from_the_current_directory(monkeypatch):
    import os

    from arxiv_digest.env import load_env

    monkeypatch.delenv("ARXIV_DIGEST_TEST_VAR", raising=False)
    Path(".env").write_text("ARXIV_DIGEST_TEST_VAR=from-cwd\n")
    load_env()
    assert os.environ.pop("ARXIV_DIGEST_TEST_VAR") == "from-cwd"
