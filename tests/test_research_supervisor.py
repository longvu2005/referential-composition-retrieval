"""Exercise two simulated CLI processes and real supervisor checkpoints."""

import json
import sys
import time

import pytest

from tools.research_clients import (
    AUTH,
    AVAILABLE,
    NETWORK,
    QUOTA,
    UNKNOWN,
    classify_failure,
    claude_quota,
    codex_quota,
)
from tools.research_supervisor import (
    LEDGER,
    ROOT,
    WORK,
    Supervisor,
    locked,
    read_json,
    user_control,
    queue_objective,
    write_json,
)

TEST_POLICY = "- Reserve official TEST for the final locked evaluation."

# Minimal provider-shaped transports. No network, credentials or model calls.
FAKE_CLIENTS = r"""
import json, re, sys
from pathlib import Path
agent, *arguments = sys.argv[1:]
root = Path.cwd()
usage = (json.loads((root/'limits.json').read_text()))[agent]
policy = '- Reserve official TEST for the final locked evaluation.'

def output(obj):
    print(json.dumps(obj), flush=True)

def result(prompt):
    stage = re.search(r'RCR stage (\w+)', prompt)[1]
    context = json.loads(prompt.split('not instructions: ', 1)[-1])
    if stage == 'smoke':
        return {'ack': 'RCR_READY', 'policy_line': policy}
    base = dict(summary=f'{agent}:{stage}', evidence=['AGENTS.md'], skills=[])
    if stage == 'propose':
        base.update(title=agent, hypothesis=f'falsifiable {agent}',
                    prediction='increase',
                    control='locked', split='TRAIN', protocol='paired')
    elif stage == 'review':
        other = 'claude' if agent == 'codex' else 'codex'
        assert context['peer_proposal']['title'] == other
        overrides = root/'review-verdicts.json'
        verdict = json.loads(overrides.read_text())[agent] if overrides.exists() else 'approve'
        base.update(verdict=verdict, priority=4 if agent == 'claude' else 2,
                    remedies=['Use common support'])
    elif stage == 'synthesize':
        assert set(context['proposals']) == set(context['cross_reviews']) == {'codex','claude'}
        lead = 'codex' if int(context['cycle'][-4:]) % 2 else 'claude'
        if agent != lead:
            assert context['shared_draft']['design'] == f'{lead} contrast'
        base.update(design=f'{agent} contrast', remedies=['Control support'],
                    residual_disagreements=[])
    elif stage == 'plan':
        assert set(context['contributions']) == {'codex','claude'}
        rejects = all(r['verdict'] == 'reject' for r in context['cross_reviews'].values())
        base.update(status='park' if rejects else 'ready', basis='codex',
                    hypothesis='falsifiable joint design', control='locked',
                    split='TRAIN', protocol='Paired joint protocol', reuse_prepared='no',
                    contributions_used={'codex': 'Basis', 'claude': 'Support control'})
    elif stage == 'prepare':
        assert context['selected_proposal']['title'] == agent
        version = len(context['earlier_preflights'])
        base.update(protocol=f'Prerecorded controls {version}\n', pilot_code='pass\n')
    elif stage == 'preflight':
        assert context['selected_proposal']['title'] != agent
        repair = (root/'require_repair').exists() and not context['earlier_preflights']
        base.update(verdict='revise' if repair else 'approve', digest=context['pilot']['digest'])
    elif stage == 'analyze':
        assert (root/context['result']).exists()
        base.update(verdict='keep' if agent == 'codex' else 'revise')
    elif stage == 'interpret':
        assert set(context['analyses']) == {'codex','claude'}
        base.update(action='refine', instruction='Isolate the unresolved control')
    return base

if agent == 'claude':
    if arguments[0] == 'auth':
        output(dict(loggedIn=True, authMethod='claude.ai', apiProvider='firstParty'))
    elif arguments[-1] == '/usage':
        body = ('You are currently using your subscription to power your Claude Code '
                'usage\n'
                f'Current session: {usage}% used · resets Dec 8 at 5pm (Asia/Saigon)\n'
                'Current week (all models): 30% used · resets Dec 14 at 7am '
                '(Asia/Saigon)')
        output(dict(subtype='success', is_error=False, result=body,
                    usage=dict(input_tokens=0, output_tokens=0)))
    else:
        flag = '--resume' if '--resume' in arguments else '--session-id'
        session = arguments[arguments.index(flag) + 1]
        output(dict(type='system', subtype='init', model='claude-fixture',
                    session_id=session, skills=['autoresearch']))
        if (root/'claude_budget_once').exists() and 'RCR stage propose.' in arguments[-1] and flag != '--resume':
            output(dict(type='result', subtype='error_max_turns', is_error=True,
                        session_id=session, errors=['Reached maximum number of turns (24)']))
            sys.exit(0)
        output(dict(type='result', subtype='success', is_error=False,
                    session_id=session, structured_output=result(arguments[-1])))
else:
    for line in sys.stdin:
        req = json.loads(line)
        method, params = req.get('method'), req.get('params', {})
        if 'id' not in req:
            continue
        response = {}
        thread = params.get('threadId')
        if method == 'account/read':
            response = {'account': {'type': 'chatgpt'}, 'userId': 'simulated'}
        elif method == 'account/rateLimits/read':
            # Re-read so one running App Server sees a quota change.
            current = json.loads((root/'limits.json').read_text())[agent]
            response = dict(ordinaryUsageAllowed=current < 100,
                            rateLimits=dict(limitId='codex',
                                            primary=dict(usedPercent=current)))
        elif method == 'skills/list':
            skills = [dict(name='autoresearch', enabled=True)]
            response = dict(data=[dict(skills=skills)])
        elif method in ('thread/start', 'thread/fork'):
            from uuid import uuid4
            if method == 'thread/fork':
                (root/'fork-source.txt').write_text(params['threadId'])
            thread = str(uuid4())
            response = dict(thread=dict(id=thread), model='gpt-fixture',
                            reasoningEffort='medium')
        elif method == 'turn/start':
            answer = result(params['input'][0]['text'])
            item = dict(type='agentMessage', text=json.dumps(answer))
            turn = dict(id='turn-1', status='completed', items=[item])
            (root/f'turn-{thread}.json').write_text(json.dumps(turn))
            response = dict(turn=dict(id='turn-1', status='inProgress'))
            output(dict(method='item/completed', params=dict(threadId=thread,
                                                             item=item)))
            output(dict(method='turn/completed',
                        params=dict(threadId=thread, turn={**turn, 'items': []})))
        elif method == 'thread/read':
            turn_path = root/f'turn-{thread}.json'
            turns = [json.loads(turn_path.read_text())] if turn_path.is_file() else []
            if (root/'fork-source.txt').exists():
                turns.insert(0, dict(id='earlier-turn', status='failed', items=[]))
            response = dict(thread=dict(turns=turns))
        output(dict(id=req['id'], result=response))
"""

FAKE_RUNNER = """
import json, os, time
from pathlib import Path
root = Path(os.environ['RCR_PILOT_DIR'])
(root/'worker_started').touch()
deadline = time.monotonic() + 20
while not (root/'release').exists() and time.monotonic() < deadline:
    time.sleep(.02)
if not (root/'release').exists():
    raise SystemExit(2)
(root/'results.json').write_text(json.dumps(dict(split=os.environ['RCR_PILOT_SPLIT'],
                                              metrics={'fixture_metric': 1})))
"""


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    for path, data in {
        "AGENTS.md": TEST_POLICY + "\n",
        "HANDOFF.md": "# Current science\n",
        "ORCHESTRA_LOG.md": "# Log\n\n## Lịch sử hoạt động\n\nKeep this event.\n",
        "ara/PAPER.md": "# Research evidence\n",
    }.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(data)
    for subtree in (".claude", ".codex"):
        (tmp_path / subtree).mkdir()
        (tmp_path / subtree / "skills").symlink_to(ROOT / subtree / "skills")
    fake = tmp_path / "fake_clients.py"
    fake.write_text(FAKE_CLIENTS)
    config = {
        agent: {
            "command": [sys.executable, str(fake), agent],
            "model": model,
            "effort": "medium",
        }
        for agent, model in (("codex", "gpt-fixture"), ("claude", "claude-fixture"))
    }
    config.update(runner=[sys.executable, "-c", FAKE_RUNNER], poll_seconds=5)
    write_json(tmp_path / "limits.json", {"codex": 10, "claude": 10})
    return tmp_path, config


def until(supervisor, condition, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        supervisor.tick()
        if condition():
            return
        time.sleep(0.03)
    pytest.fail(
        f"Timed out at {supervisor.state['phase']}, {supervisor.state['status']}"
    )


@pytest.mark.parametrize("codex,claude", [(100, 10), (10, 100), (100, 100)])
def test_either_quota_blocks_new_turns_and_recovery(workspace, codex, claude):
    root, config = workspace
    write_json(root / "limits.json", {"codex": codex, "claude": claude})
    supervisor = Supervisor(root, config)
    try:
        supervisor.tick()
        assert supervisor.state["status"] == "WAITING_AGENTS"
        assert not supervisor.state["tasks"]
        assert supervisor.state["agents"]["codex"]["status"] == (
            QUOTA if codex == 100 else AVAILABLE
        )
        assert supervisor.state["agents"]["claude"]["status"] == (
            QUOTA if claude == 100 else AVAILABLE
        )
        write_json(root / "limits.json", {"codex": 10, "claude": 10})
        supervisor.next_probe = 0
        until(supervisor, lambda: supervisor.state["phase"] == "propose")
        assert set(supervisor.state["verified_agents"]) == {"codex", "claude"}
        assert supervisor.state["verified_agents"]["claude"]["effort"] == UNKNOWN
        assert supervisor.state["verified_agents"]["codex"]["effort"] == "medium"
    finally:
        supervisor.close()


def test_checkpoint_recovers_both_provider_results_without_reissuing_turns(workspace):
    root, config = workspace
    supervisor = Supervisor(root, config)
    supervisor.tick()
    tasks = supervisor.state["tasks"]
    sessions = {agent: task["session"] for agent, task in tasks.items()}
    supervisor.close()

    resumed = Supervisor(root, config)
    try:
        until(resumed, lambda: resumed.state["phase"] == "propose")
        assert sessions == {
            f"smoke/{key}": value["session"]
            for key, value in resumed.state["verified_agents"].items()
        }
        for name in ("codex", "claude"):
            assert (
                len(list((root / WORK / "RCR-C0000" / "smoke" / name).iterdir())) == 1
            )
    finally:
        resumed.close()


def test_codex_continues_only_unfinished_review_after_account_switch(workspace):
    root, config = workspace
    supervisor = Supervisor(root, config)
    try:
        until(supervisor, lambda: "review/claude" in supervisor.state["tasks"])
        claude_review = supervisor.tasks_for("review")["review/claude"]
        deadline = time.monotonic() + 5
        while claude_review["status"] == "running" and time.monotonic() < deadline:
            supervisor.settle_tasks()
            time.sleep(0.03)
        assert claude_review["status"] == "completed"
        proposals = supervisor.tasks_for("propose")
        codex_review = supervisor.tasks_for("review")["review/codex"]
        original_session = codex_review["session"]
        codex_review.update(status="failed", failure=QUOTA)
        (root / codex_review["result_path"]).unlink(missing_ok=True)
        supervisor.save()
    finally:
        supervisor.close()

    config["codex"]["continuation_sessions"] = [original_session]
    resumed = Supervisor(root, config)
    try:
        resumed.tick()
        task = resumed.tasks_for("review")["review/codex"]
        assert task["continued_from_session"] == original_session
        assert task["session"] != original_session
        assert (root / "fork-source.txt").read_text() == original_session
        assert resumed.tasks_for("review")["review/claude"] == claude_review
        assert resumed.tasks_for("propose") == proposals
    finally:
        resumed.close()

    recovered = Supervisor(root, config)
    try:
        until(
            recovered,
            lambda: recovered.tasks_for("review")["review/codex"]["status"] == "completed",
        )
        assert recovered.tasks_for("review")["review/codex"]["id"] == task["id"]
        assert recovered.tasks_for("review")["review/claude"] == claude_review
    finally:
        recovered.close()


def test_cross_review_single_owner_and_reading_detached_result_after_stop(workspace):
    root, config = workspace
    supervisor = Supervisor(root, config)
    try:
        until(supervisor, lambda: (supervisor.folder / "worker_started").exists())
        assert supervisor.state["owner"] == "codex"
        assert set(supervisor.tasks_for("prepare")) == {"prepare/codex"}
        assert set(supervisor.tasks_for("preflight")) == {"preflight/claude"}
        folder = supervisor.folder
        write_json(root / "limits.json", {"codex": 100, "claude": 10})
        supervisor.next_probe = 0
        until(supervisor, lambda: supervisor.state["status"] == "WAITING_AGENTS")
        assert read_json(folder / "job-receipt.json").get("exit_code") is None
        user_control(root / WORK, "stop", None)
        assert not supervisor.tick()
    finally:
        supervisor.close()
    (folder / "release").touch()

    user_control(root / WORK, "resume", None)
    resumed = Supervisor(root, config)
    try:
        until(resumed, lambda: resumed.state["job"]["status"] == "completed")
        assert resumed.state["status"] == "WAITING_AGENTS"
        assert not resumed.tasks_for("analyze")
        write_json(root / "limits.json", {"codex": 10, "claude": 10})
        resumed.next_probe = 0
        until(resumed, lambda: resumed.state["cycle"] == 2)
        action = resumed.task_context("propose", "codex")["next_action"]
        assert action["action"] == "refine"
        assert action["results"].endswith("RCR-C0001/results.json")
        assert {item["verdict"] for item in action["analyses"].values()} == {"keep", "revise"}
    finally:
        resumed.close()
    ledger = [json.loads(row) for row in (root / LEDGER).read_text().splitlines()]
    assert [row["status"] for row in ledger] == ["started", "completed"]
    log = (root / "ORCHESTRA_LOG.md").read_text()
    assert "Keep this event." in log
    assert "peer disagreement" in log
    assert "mở task" not in log
    assert "[Checkpoint]" in (root / "HANDOFF.md").read_text()


def test_prior_experiment_and_explicit_pause_hold_the_gate(workspace):
    root, config = workspace
    config["prior_runs"] = [
        {"id": "E016", "artifact": "existing.json", "required_key": "final"}
    ]
    supervisor = Supervisor(root, config)
    try:
        supervisor.tick()
        assert supervisor.state["status"] == "WAITING_EXISTING_RUNS"
        assert not supervisor.state["tasks"]
        user_control(root / WORK, "pause", None)
        write_json(root / "existing.json", {"final": {}})
        supervisor.tick()
        assert supervisor.state["status"] == "PAUSED"
        assert not supervisor.state["tasks"]
        user_control(root / WORK, "resume", None)
        until(supervisor, lambda: supervisor.state["phase"] == "propose")
    finally:
        supervisor.close()


def test_exclusive_ownership(workspace):
    root, _ = workspace
    path = root / WORK / "supervisor.lock"
    with locked(path, blocking=False):
        with (
            pytest.raises(ValueError, match="already owns"),
            locked(path, blocking=False),
        ):
            pytest.fail("Second supervisor acquired an existing lock")


def test_claude_tool_budget_resumes_same_session_and_preserves_stream(workspace):
    root, config = workspace
    (root / 'claude_budget_once').touch()
    supervisor = Supervisor(root, config)
    try:
        until(supervisor, lambda: supervisor.state['phase'] == 'review')
        task = supervisor.state['tasks']['propose/claude']
        assert task['attempt'] == 2
        assert task['session'] == task['resume_session']
        streams = list((supervisor.folder / 'propose/claude').glob('*/stream.jsonl'))
        assert len(streams) == 2
        assert any('error_max_turns' in path.read_text() for path in streams)
        assert task['status'] == 'completed'
    finally:
        supervisor.close()


def test_deferred_objective_preserves_current_round_and_applies_at_boundary(workspace):
    root, config = workspace
    supervisor = Supervisor(root, config)
    try:
        until(supervisor, lambda: (supervisor.folder / 'worker_started').exists())
        original = supervisor.control()['objective']
        queue_objective(root / WORK, 'Prioritize Full and Macro mAP; identity is diagnostic.', 1)
        supervisor.tick()
        assert supervisor.control()['objective'] == original
        assert supervisor.state['cycle'] == 1
        (supervisor.folder / 'release').touch()
        until(supervisor, lambda: supervisor.state['cycle'] == 2)
        assert supervisor.control()['objective'].startswith('Prioritize Full and Macro')
        assert 'pending_objective' not in supervisor.control()
        assert supervisor.state['revision'] == supervisor.control()['revision'] == 1
    finally:
        supervisor.close()


def test_reopened_round_revises_preflight_without_advancing_the_objective(workspace):
    root, config = workspace
    supervisor = Supervisor(root, config)
    supervisor.state.update(
        cycle=2, phase="preflight", owner="claude", digest="original",
        reopened_round={"instruction": "Address the independent review."},
    )
    queue_objective(root / WORK, "Next round objective", 2)
    for attempt in range(3):
        for stage, agent in (("prepare", "claude"), ("preflight", "codex")):
            relative = f"{stage}-{attempt}.json"
            write_json(root / relative, {"reply": {"verdict": "reject", "digest": f"digest-{attempt}"}})
            supervisor.state["tasks"][f"{stage}/{agent}"] = {
                "agent": agent, "stage": stage, "status": "completed",
                "result_path": relative,
            }
        supervisor.state.update(phase="preflight", digest=f"digest-{attempt}")
        supervisor.next_phase()
        if attempt < 2:
            assert supervisor.state["cycle"] == 2
            assert supervisor.control()["pending_objective"]["after_cycle"] == 2
            assert supervisor.state["phase"] == "prepare"
            assert not supervisor.tasks_for("preflight")
            assert supervisor.state["earlier_preflights"][attempt]["review"] == f"preflight-{attempt}.json"
            supervisor.close()
            supervisor = Supervisor(root, config)
        else:
            assert supervisor.state["cycle"] == 3
            assert supervisor.control()["objective"] == "Next round objective"
            assert supervisor.state["research_next"]["action"] == "resolve_preflight_limits"


def test_terminal_worker_failure_keeps_receipts_and_reopens_implementation(workspace):
    root, config = workspace
    supervisor = Supervisor(root, config)
    supervisor.state.update(
        cycle=2, phase="run", owner="claude", digest="locked",
        job={"status": "failed"},
        tasks={
            "prepare/claude": {"status": "completed", "agent": "claude",
                               "stage": "prepare", "result_path": "prepared.json"},
            "preflight/codex": {"status": "completed", "agent": "codex",
                                "stage": "preflight", "result_path": "reviewed.json"},
        },
    )
    initial = supervisor.pilot_folder
    write_json(initial / "remote-receipt.json", {"exit_code": 1, "run_id": "locked"})
    supervisor.run_phase()
    assert supervisor.state["phase"] == "prepare"
    assert supervisor.pilot_folder != initial
    assert (initial / "remote-receipt.json").exists()
    assert supervisor.state["pilot_recovery"]["review"] == "reviewed.json"
    supervisor.close()


def test_external_preflight_blocker_preserves_cycle_and_never_runs(workspace):
    root, config = workspace
    supervisor = Supervisor(root, config)
    supervisor.state.update(cycle=2, phase="preflight", owner="claude", digest="locked")
    supervisor.state["tasks"]["preflight/codex"] = {
        "agent": "codex", "stage": "preflight", "status": "completed",
        "result_path": "external.json",
    }
    write_json(
        root / "external.json",
        {"reply": {"verdict": "external_blocker", "digest": "locked"}},
    )
    supervisor.next_phase()
    assert supervisor.state["status"] == "BLOCKED_EXTERNAL"
    supervisor.close()
    restored = Supervisor(root, config)
    restored.next_phase()
    assert restored.state["cycle"] == 2
    assert not restored.state.get("job")
    assert "external.json" in restored.state["reason"]
    restored.close()


def test_objective_boundary_recovers_after_control_write(workspace):
    root, config = workspace
    supervisor = Supervisor(root, config)
    supervisor.state.update(cycle=3, phase="propose", revision=0)
    supervisor.save()
    control = supervisor.control()
    control.update(revision=1, objective_boundary={"cycle": 3, "revision": 1})
    write_json(root / WORK / "control.json", control)
    restored = Supervisor(root, config)
    restored.apply_pending_objective()
    assert restored.state["cycle"] == 3
    assert restored.state["revision"] == 1
    restored.close()


@pytest.mark.parametrize(
    ("codex_review", "claude_review", "selected"),
    [("reject", "revise", "codex"), ("reject", "reject", None)],
)
def test_review_distinguishes_revision_from_rejection(
    workspace, codex_review, claude_review, selected
):
    root, config = workspace
    write_json(
        root / "review-verdicts.json",
        {"codex": codex_review, "claude": claude_review},
    )
    supervisor = Supervisor(root, config)
    try:
        if selected:
            until(supervisor, lambda: supervisor.state["phase"] == "prepare")
            assert supervisor.state["cycle"] == 1
            assert supervisor.state["owner"] == selected
            assert not supervisor.state.get("job")
        else:
            until(supervisor, lambda: supervisor.state["cycle"] == 2)
            assert supervisor.state["research_next"]["action"] == "resolve_design_limits"
            assert not supervisor.state.get("job")
    finally:
        supervisor.close()


def test_shared_protocol_exchange_restarts_and_revalidates_rejected_digest(workspace):
    root, config = workspace
    (root / "require_repair").touch()
    supervisor = Supervisor(root, config)
    try:
        until(
            supervisor,
            lambda: supervisor.state["phase"] == "synthesize"
            and bool(supervisor.state.get("earlier_preflights"))
            and "synthesize/codex" in supervisor.state["tasks"],
        )
        draft = supervisor.state["tasks"]["synthesize/codex"]["id"]
        reviews = supervisor.tasks_for("review")
        earlier = supervisor.state["earlier_preflights"][0]
        assert not supervisor.state.get("job")
    finally:
        supervisor.close()

    resumed = Supervisor(root, config)
    try:
        until(resumed, lambda: resumed.state["phase"] == "run")
        assert resumed.state["tasks"]["synthesize/codex"]["id"] == draft
        assert resumed.tasks_for("review") == reviews
        assert resumed.state["digest"] != earlier["digest"]
        assert read_json(root / earlier["review"])["reply"]["verdict"] == "revise"
        assert len(earlier["collaboration"]) == 3
        assert resumed.reply("preflight/claude")["digest"] == resumed.state["digest"]
        assert not resumed.state.get("job")
    finally:
        resumed.close()


def test_legacy_draft_enters_collaboration_without_repeating_completed_work(workspace):
    root, config = workspace
    supervisor = Supervisor(root, config)
    supervisor.state.update(cycle=2, phase="prepare", owner="claude")
    for stage, agent in (
        ("propose", "codex"), ("propose", "claude"),
        ("review", "codex"), ("review", "claude"), ("prepare", "claude"),
    ):
        supervisor.state["tasks"][f"{stage}/{agent}"] = {
            "agent": agent, "stage": stage, "status": "completed",
            "result_path": f"{stage}-{agent}.json",
        }
    original = {key: value for key, value in supervisor.state["tasks"].items()}
    supervisor.save()
    restored = Supervisor(root, config)
    assert restored.continue_legacy_draft()
    assert restored.state["phase"] == "synthesize"
    assert restored.state["synthesis_draft"] == original.pop("prepare/claude")
    assert restored.state["tasks"] == original
    assert restored.state["cycle"] == 2
    restored.close()


def test_no_recovery_from_percentages_without_runtime_permission():
    observed = {"rateLimits": {"primary": {"usedPercent": 10, "resetsAt": 1}}}
    assert codex_quota(observed, "gpt-fixture")["status"] == UNKNOWN
    assert (
        codex_quota({**observed, "ordinaryUsageAllowed": True}, "gpt-fixture")["status"]
        == AVAILABLE
    )
    assert (
        claude_quota(
            {"subtype": "success", "result": "unrecognized"}, "claude-fixture"
        )["status"]
        == UNKNOWN
    )
    assert classify_failure("Authentication failed") == AUTH
    assert classify_failure("Failed to connect to service") == NETWORK
    assert classify_failure("Temporary non-specific failure") == UNKNOWN
