import json
import plistlib

import pytest

from nba_study import studio_collector as studio


def test_service_runs_local_interpreter_and_restarts_only_on_errors(tmp_path):
    job = plistlib.loads(plistlib.dumps(studio.launch_agent(tmp_path)))
    assert job["WorkingDirectory"] == str(tmp_path)
    assert job["ProgramArguments"][0] == str(tmp_path / ".venv/bin/python")
    assert job["ProgramArguments"][-1] == "nba_study.studio_collector"
    assert job["RunAtLoad"] and job["KeepAlive"] == {"SuccessfulExit": False}
    assert job["EnvironmentVariables"]["PYTHONPATH"] == "src:.tools/nba-lineup-pdf"


def test_early_failure_keeps_lineup_supervision_and_settlement_alive(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    observed = []

    def invoke(name, fail=False):
        def work(*args, **kwargs):
            observed.append(name)
            if fail:
                raise ValueError("official feed unavailable")
            return {"status": "ok"}
        return work

    monkeypatch.setattr(studio.lineup_daily, "launch_detached", invoke("lineup"))
    monkeypatch.setattr(studio.daily_baseline, "issue_day", invoke("early", fail=True))
    monkeypatch.setattr(studio.lineup_study, "advance_study", invoke("paired"))
    monkeypatch.setattr(studio, "settle", invoke("settle"))
    monkeypatch.setattr(studio, "settle_cup", invoke("cup"))
    monkeypatch.setattr(studio.time, "sleep", lambda _: None)
    states = iter([None, {"status": "comparison_complete"}])
    monkeypatch.setattr(studio, "stop_status", lambda _: next(states))
    studio.run_service()
    assert observed == ["lineup", "early", "paired", "settle", "cup"]
    result = json.loads((studio.SERVICE / "status.json").read_bytes())
    assert list(result["failures"]) == ["baseline"]
    assert result["status"] == "comparison_complete"


def test_only_studio_can_install_or_run(monkeypatch):
    monkeypatch.setattr(studio.socket, "gethostname", lambda: "MacBook-Air.local")
    monkeypatch.setattr(studio.sys, "argv", ["studio_collector", "--install-plist"])
    with pytest.raises(SystemExit):
        studio.main()
