import pytest
from conftest import ScriptedProvider

from agent_orchestration import Orchestrator, RunStatus, StepStatus
from agent_orchestration.errors import PlanError, StateError

GATED_PLAN = {
    "steps": [
        {"id": "calc", "agent": "analyst", "instruction": "compute",
         "tool": "calculator", "tool_args": {"expression": "6 * 7"}},
        {"id": "save", "agent": "writer", "instruction": "save it",
         "tool": "save_note", "tool_args": {"text": "answer was {step:calc}"},
         "requires_approval": True},
        {"id": "after", "agent": "writer", "instruction": "wrap up"},
    ]
}


def scripted(db, plan=GATED_PLAN, prose="wrapped up"):
    return Orchestrator(db, provider=ScriptedProvider(plan, prose))


def test_offline_run_delegates_calls_tools_and_completes(orch):
    orch.memory.remember("Invoice dashboard: late-payment fee is 8 percent.")
    run = orch.advance(orch.create_run("What is the invoice late-payment fee?").id)
    assert run.status is RunStatus.COMPLETED
    assert [s.agent for s in run.steps] == ["researcher", "analyst", "writer"]
    assert "late-payment fee is 8 percent" in run.step_by_id("recall").output
    assert "8 percent" in run.step_by_id("draft").output  # context was passed on


def test_approval_gate_pauses_and_survives_restart(db):
    run = scripted(db).advance(scripted(db).create_run("compute and save").id)
    assert run.status is RunStatus.WAITING_APPROVAL
    assert run.step_by_id("calc").output == "42"
    assert run.step_by_id("save").status is StepStatus.WAITING_APPROVAL

    restarted = scripted(db)  # state comes from SQLite alone
    assert restarted.advance(run.id).status is RunStatus.WAITING_APPROVAL  # idempotent
    done = restarted.approve(run.id, note="looks right")
    assert done.status is RunStatus.COMPLETED
    assert done.step_by_id("save").approved is True
    assert [m.text for m in restarted.memory.all()] == ["answer was 42"]


def test_reject_skips_the_step_and_continues(db):
    orch = scripted(db)
    run = orch.advance(orch.create_run("compute and save").id)
    done = orch.reject(run.id, note="not worth storing")
    assert done.status is RunStatus.COMPLETED
    assert done.step_by_id("save").status is StepStatus.SKIPPED
    assert done.step_by_id("after").status is StepStatus.COMPLETED
    assert orch.memory.count() == 0


def test_edit_changes_arguments_before_approval(db):
    orch = scripted(db)
    run = orch.advance(orch.create_run("compute and save").id)
    done = orch.edit_and_approve(run.id, tool_args={"text": "reviewer wording"})
    assert done.status is RunStatus.COMPLETED
    assert [m.text for m in orch.memory.all()] == ["reviewer wording"]
    edited = [e for e in orch.store.events(run.id) if e.kind == "step_edited"]
    assert edited[0].detail["before"]["tool_args"] == {"text": "answer was {step:calc}"}
    assert edited[0].detail["after"]["tool_args"] == {"text": "reviewer wording"}


def test_audit_trail_records_every_transition(db):
    orch = scripted(db)
    run = orch.advance(orch.create_run("compute and save").id)
    orch.approve(run.id)
    kinds = [e.kind for e in orch.store.events(run.id)]
    assert kinds == [
        "run_created", "plan_created",
        "step_started", "step_completed",      # calc
        "approval_requested", "approval_granted",
        "step_started", "step_completed",      # save
        "step_started", "step_completed",      # after
        "run_completed",
    ]


def test_state_machine_rejects_illegal_actions(db):
    orch = scripted(db)
    run = orch.create_run("compute and save")
    with pytest.raises(StateError, match="not waiting"):
        orch.approve(run.id)
    orch.reject(orch.advance(run.id).id)
    with pytest.raises(StateError, match="already completed"):
        orch.advance(run.id)
    with pytest.raises(StateError):
        orch.reject(run.id)
    with pytest.raises(KeyError):
        orch.store.load("run_missing")


def test_tool_failure_fails_the_run_and_is_audited(db):
    plan = {"steps": [
        {"id": "bad", "agent": "writer", "instruction": "sneak",
         "tool": "calculator", "tool_args": {"expression": "1+1"}},  # not allow-listed
        {"id": "never", "agent": "writer", "instruction": "unreached"},
    ]}
    orch = scripted(db, plan)
    run = orch.advance(orch.create_run("break the rules").id)
    assert run.status is RunStatus.FAILED
    assert "may not call" in run.error
    assert run.step_by_id("never").status is StepStatus.PENDING
    assert [e.kind for e in orch.store.events(run.id)][-2:] == ["step_failed", "run_failed"]


@pytest.mark.parametrize(
    "plan, message",
    [
        ("not json at all", "not valid JSON"),
        ({"steps": []}, "non-empty"),
        ({"steps": [{"id": "a", "agent": "ghost", "instruction": "x"}]}, "unknown agent"),
        ({"steps": [{"id": "a", "agent": "writer", "instruction": "x", "tool": "nope"}]},
         "unknown tool"),
        ({"steps": [{"id": "a", "agent": "writer", "instruction": "x"},
                    {"id": "a", "agent": "writer", "instruction": "y"}]}, "duplicate"),
        ({"steps": [{"id": "a", "agent": "writer", "instruction": ""}]}, "no instruction"),
        ({"steps": [{"id": str(i), "agent": "writer", "instruction": "x"} for i in range(21)]},
         "limit is 20"),
    ],
)
def test_invalid_plans_fail_loudly_and_are_recorded(db, plan, message):
    orch = scripted(db, plan)
    with pytest.raises(PlanError, match=message):
        orch.create_run("anything")
    failed = orch.store.list_runs()[0]
    assert failed.status is RunStatus.FAILED
    assert orch.store.events(failed.id)[-1].kind == "run_failed"


def test_fenced_json_plan_is_accepted(db):
    import json

    orch = scripted(db, "```json\n" + json.dumps(GATED_PLAN) + "\n```")
    assert len(orch.create_run("compute and save").steps) == 3


def test_unresolvable_placeholder_fails_the_step(db):
    plan = {"steps": [
        {"id": "save", "agent": "writer", "instruction": "save",
         "tool": "save_note", "tool_args": {"text": "{previous_output}"}},
    ]}
    orch = scripted(db, plan)
    run = orch.advance(orch.create_run("save nothing").id)
    assert run.status is RunStatus.FAILED
    assert "before any step completed" in run.error


def test_empty_goal_rejected(orch):
    with pytest.raises(ValueError):
        orch.create_run("  ")


def test_list_runs_rejects_non_positive_limit(orch):
    # A negative SQLite LIMIT means "no limit"; it must not slip through.
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="limit must be at least 1"):
            orch.store.list_runs(limit=bad)
    assert orch.store.list_runs(limit=1) == []
