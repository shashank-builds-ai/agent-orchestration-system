import pytest

from agent_orchestration import Orchestrator
from agent_orchestration.cli import main
from agent_orchestration.demo import run_demo


def test_demo_exercises_delegation_tools_gate_and_recall(db):
    lines = run_demo(db)
    output = "\n".join(lines)
    assert "supervisor planned 4 steps" in output
    assert "late-payment fee is 8 percent" in output  # recalled seed memory
    assert "[compute] 100" in output                   # 1250 * 0.08 via the tool
    assert "waiting_approval" in output
    assert "After restart + approval: completed." in output
    assert "Memory now holds 4 notes" in output        # 3 seeds + saved summary
    assert "Audit trail: 13 events" in output
    # The saved summary is really in the database, not just printed.
    assert Orchestrator(db).memory.count() == 4


def test_demo_refuses_a_database_that_already_has_data(db):
    run_demo(db)
    with pytest.raises(ValueError, match="fresh"):
        run_demo(db)


def test_cli_round_trip(db, capsys):
    db = str(db)
    assert main(["--db", db, "remember", "Deploy window is Tuesday evening."]) == 0
    assert main(["--db", db, "recall", "deploy window"]) == 0
    assert "Tuesday" in capsys.readouterr().out

    assert main(["--db", db, "run", "Compute 20 + 22 and save a note"]) == 0
    out = capsys.readouterr().out
    assert "waiting_approval" in out and "42" in out
    run_id = out.split()[0]

    assert main(["--db", db, "status", run_id]) == 0
    assert main(["--db", db, "approve", run_id, "--note", "ok"]) == 0
    assert "completed" in capsys.readouterr().out
    assert main(["--db", db, "events", run_id]) == 0
    assert "approval_granted" in capsys.readouterr().out
    assert main(["--db", db, "runs"]) == 0
    assert run_id in capsys.readouterr().out


def test_cli_edit_and_reject(db, capsys):
    db = str(db)
    main(["--db", db, "run", "Compute 1 + 1 and save a note"])
    run_id = capsys.readouterr().out.split()[0]
    assert main(["--db", db, "edit", run_id, "--tool-args", '{"text": "edited note"}']) == 0
    capsys.readouterr()
    assert main(["--db", db, "recall", "edited note"]) == 0
    assert "edited note" in capsys.readouterr().out

    main(["--db", db, "run", "Compute 2 + 2 and save a note"])
    second = capsys.readouterr().out.split()[0]
    assert main(["--db", db, "reject", second]) == 0
    assert "skipped" in capsys.readouterr().out


def test_cli_reports_errors_without_a_traceback(db, capsys):
    assert main(["--db", str(db), "status", "run_missing"]) == 1
    assert "error:" in capsys.readouterr().err
