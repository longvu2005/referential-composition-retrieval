"""Local cooperative RCR supervisor. Run with python -m tools.research_supervisor."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from scripts.experiments.sigir.ledger import record
from tools.research_clients import (
    AUTH,
    AVAILABLE,
    NETWORK,
    QUOTA,
    UNKNOWN,
    TURN_BUDGET,
    Claude,
    ClientError,
    Codex,
    availability,
)
from tools.research_cycle import (
    AGENTS,
    PEER,
    SCHEMAS,
    pilot_digest,
    prompt_for,
    skills_for,
    validate_reply,
)

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("runs/rcr-cooperative")
LEDGER = Path("runs/rcr-sigir-20261208/ledger.jsonl")
DEFAULT_OBJECTIVE = (
    "Bind identity and conditions to the same subject in DUAL and directed RELATIONAL. "
    "Prioritize end-to-end Full-mAP and Macro-mAP with generalizable, minimal "
    "mechanisms and matched controls. Identity metrics are diagnostic flexible "
    "guardrails; moderate identity degradation is acceptable for meaningful, "
    "reproducible end-to-end gains. Do not reject solely on identity decrease. "
    "Aspirational Full-mAP ≥ 70% and Macro-mAP ≥ 65%."
)
DEFAULT_CONTROL = {"mode": "run", "revision": 0, "objective": DEFAULT_OBJECTIVE}
RETRYABLE = {QUOTA, AUTH, NETWORK, "CONTEXT_WINDOW_EXHAUSTED", TURN_BUDGET}
ACTIVE = {"launching", "running"}
DISPLAY_NAMES = {"codex": "Codex", "claude": "Claude Code"}


def stamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_json(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
            if path.exists():
                os.chmod(temp, path.stat().st_mode & 0o777)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, body):
    atomic_text(path, json.dumps(body, indent=2, ensure_ascii=False) + "\n")


@contextmanager
def locked(path, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            flags = 0 if blocking else fcntl.LOCK_NB
            fcntl.flock(handle, fcntl.LOCK_EX | flags)
        except BlockingIOError as error:
            raise ValueError("A supervisor already owns this workspace") from error
        yield


def update_section(path, label, content, before=None, event=None):
    original = path.read_text(encoding="utf-8")
    start = f"<!-- {label}:start -->"
    end = f"<!-- {label}:end -->"
    new = f"{start}\n{content.rstrip()}\n{end}\n"
    if start in original:
        left, remaining = original.split(start, 1)
        if end not in remaining:
            raise ValueError(f"Unclosed {label} section in {path.name}")
        right = remaining.split(end, 1)[1].removeprefix("\n")
        updated = left + new + right
    elif before and before in original:
        updated = original.replace(before, new + "\n" + before, 1)
    else:
        updated = original.rstrip() + "\n\n" + new
    if event:
        updated = updated.rstrip() + f"\n\n### {stamp()} · Điều phối RCR\n\n- {event}\n"
    atomic_text(path, updated)


def valid_command(command):
    return (
        isinstance(command, list)
        and bool(command)
        and all(isinstance(arg, str) and bool(arg) for arg in command)
    )


def supervisor_running(work):
    path = work / "supervisor.lock"
    if not path.exists():
        return False
    with path.open() as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def load_config(path):
    config = read_json(path)
    if config is None:
        raise ValueError(f"Missing {path}. Run init first.")
    for name in AGENTS:
        agent = config.get(name) or {}
        if (
            not valid_command(agent.get("command"))
            or not agent.get("model")
            or not agent.get("effort")
        ):
            raise ValueError(
                f"Configure {name}.command, {name}.model and {name}.effort"
            )
    if config.get("runner") is not None and not valid_command(config["runner"]):
        raise ValueError("runner must be an argument array or null")
    if not 5 <= config.get("poll_seconds", 90) <= 600:
        raise ValueError("poll_seconds must be between 5 and 600")
    return config


def probe_one(client):
    try:
        return client.probe()
    except ClientError as error:
        return availability(error.status, str(error))
    except (OSError, KeyError, TypeError, ValueError):
        return availability(UNKNOWN, "Runtime status could not be validated")


def display(text):
    return str(text).replace("|", "\\|").replace("\n", " ")[:540]


class Supervisor:
    def __init__(self, root, config):
        self.root = root
        self.config = config
        self.work = root / WORK
        self.path = self.work / "checkpoint.json"
        self.state = read_json(
            self.path,
            {
                "cycle": 0,
                "phase": "smoke",
                "revision": 0,
                "status": "INITIALIZING",
                "tasks": {},
                "agents": {},
                "quota_latches": {},
                "owner": None,
            },
        )
        self.clients = {
            "codex": Codex(config["codex"], root),
            "claude": Claude(config["claude"], root),
        }
        self.next_probe = 0
        self.recovering = set(self.state["tasks"])
        self.want_stop = False

    @property
    def cycle_id(self):
        return f"RCR-C{self.state['cycle']:04d}"

    @property
    def folder(self):
        return self.work / self.cycle_id

    def save(self):
        write_json(self.path, self.state)

    def control(self):
        return read_json(self.work / "control.json", DEFAULT_CONTROL)

    def tasks_for(self, stage=None):
        phase = stage or self.state["phase"]
        return {
            k: v for k, v in self.state["tasks"].items() if k.startswith(phase + "/")
        }

    def publish(self, event=None, handoff=False):
        state = self.state
        objective = display(self.control()["objective"])
        stage = f"{self.cycle_id}/{state['phase']}"
        table = [
            "### Điều phối Codex và Claude Code",
            "",
            f"**{state['status']}** · {stage} · {display(state.get('reason', ''))}",
            f"Mục tiêu: {objective}",
            "",
            "| Agent | Phiên và task | Model / effort | Hạn mức đã đọc | Skill |",
            "| --- | --- | --- | --- | --- |",
        ]
        for agent in AGENTS:
            current = next(
                (
                    task
                    for task in reversed(list(state["tasks"].values()))
                    if task["agent"] == agent
                ),
                state.get("verified_agents", {}).get(agent, {}),
            )
            health = state["agents"].get(agent, {})
            quota = ", ".join(
                f"{window['window']} {window['used_percent']}%, reset {window['reset']}"
                for window in health.get("windows", [])
            )
            observed = (
                f"{health.get('status', UNKNOWN)} ({health.get('checked_at', UNKNOWN)})"
            )
            if quota:
                observed += f" · {quota}"
            observed += f" · {health.get('source', UNKNOWN)}"
            skills = (
                ", ".join(
                    f"{skill['name']} {skill['status']}"
                    for skill in current.get("skills", [])
                )
                or "—"
            )
            task_label = "smoke xác minh" if current and "stage" not in current else "—"
            if "stage" in current:
                task_label = f"{current['stage']} · {current['status']}"
            table.append(
                f"| {DISPLAY_NAMES[agent]} | {current.get('session', UNKNOWN)} "
                f"· {task_label} | "
                f"{current.get('model', UNKNOWN)} / {current.get('effort', UNKNOWN)} | "
                f"{display(observed)} | {display(skills)} |"
            )
        table.append("")
        watches = ", ".join(watch.get("id", UNKNOWN) for watch in self.waiting_prior())
        job = state.get("job") or {}
        details = []
        if watches:
            details.append(f"Run chờ đối soát: {watches}.")
        if job:
            details.append(f"Pilot {self.cycle_id}: {job['status']}.")
        if state.get("owner"):
            details.append(f"Chủ pilot: {DISPLAY_NAMES[state['owner']]}.")
        if state.get("last_trace"):
            path = state["last_trace"]
            details.append(f"[Biên bản gần nhất]({path}).")
        table.append(" ".join(details))
        update_section(
            self.root / "ORCHESTRA_LOG.md",
            "rcr-supervisor",
            "\n".join(table),
            before="## Lịch sử hoạt động",
            event=event,
        )
        if handoff:
            lines = [
                "## Tiếp quản điều phối",
                "",
                f"Checkpoint lúc {stamp()}. {self.cycle_id}/{state['phase']} · "
                f"**{state['status']}**. {display(state.get('reason', ''))}",
                "",
                "[Nhật ký](ORCHESTRA_LOG.md#điều-phối-codex-và-claude-code) · "
                f"[Checkpoint]({WORK}/checkpoint.json)",
            ]
            if state.get("last_trace"):
                lines[-1] += f" · [Biên bản ARA]({state['last_trace']})"
            update_section(self.root / "HANDOFF.md", "rcr-supervisor", "\n".join(lines))

    def transition(self, status, reason):
        if (self.state["status"], self.state.get("reason")) != (status, reason):
            self.state.update(status=status, reason=reason)
            self.save()
            self.publish(f"**Runtime-verified · {status}.** {reason}", handoff=True)

    def probe(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {
                agent: pool.submit(probe_one, client)
                for agent, client in self.clients.items()
            }
            return {agent: future.result() for agent, future in futures.items()}

    def refresh(self):
        previous = self.state["agents"]
        current = self.probe()
        latches = self.state["quota_latches"]
        for agent, health in current.items():
            if agent not in latches:
                continue
            latch = latches[agent]
            if health["status"] == QUOTA:
                latch["seen_in_provider"] = True
            if health["status"] == AVAILABLE:
                windows = health["windows"]
                before = {w["window"]: w for w in latch["windows"]}
                recovered = latch.get("seen_in_provider") or any(
                    w["window"] in before
                    and w["used_percent"] < before[w["window"]]["used_percent"]
                    for w in windows
                )
                if recovered:
                    del latches[agent]
                else:
                    health.update(
                        status=QUOTA,
                        source="Turn rejected usage. Recovery unconfirmed.",
                    )
        self.state["agents"] = current
        self.save()
        self.next_probe = time.monotonic() + self.config.get("poll_seconds", 90)
        change = [
            f"{DISPLAY_NAMES[agent]} {current[agent]['status']}"
            for agent in AGENTS
            if (previous.get(agent) or {}).get("status") != current[agent]["status"]
        ]
        if change:
            self.publish("**Runtime-verified.** " + ", ".join(change) + ".")

    def waiting_prior(self):
        waiting = []
        for watch in self.config.get("prior_runs", []):
            try:
                artifact = read_json(self.root / watch["artifact"], {})
            except (OSError, ValueError):
                artifact = {}
            if not isinstance(artifact, dict) or watch["required_key"] not in artifact:
                waiting.append(watch)
        return waiting

    def reconcile_prior(self):
        pending = {entry["id"] for entry in self.waiting_prior()}
        reconciled = self.state.setdefault("reconciled_runs", [])
        for watch in self.config.get("prior_runs", []):
            run = watch["id"]
            if run in pending or run in reconciled:
                continue
            reconciled.append(run)
            self.save()
            self.publish(
                f"**Runtime · Đã nhận artifact cuối {run}.** "
                f"[Bằng chứng]({watch['artifact']}).",
                handoff=True,
            )

    def task_context(self, stage, agent):
        context = {
            "cycle": self.cycle_id,
            "previous_trace": self.state.get("last_trace", ""),
            "ledger": str(LEDGER),
        }
        if stage == "review":
            context["peer_proposal"] = self.reply(f"propose/{PEER[agent]}")
        if stage in {"prepare", "preflight", "analyze"}:
            owner = self.state["owner"]
            context["selected_proposal"] = self.reply(f"propose/{owner}")
            context["cross_review"] = self.reply(f"review/{PEER[owner]}")
        if stage in {"preflight", "analyze"}:
            context["pilot"] = {
                "protocol": self.relative(self.folder / "protocol.md"),
                "source": self.relative(self.folder / "pilot.py"),
                "digest": self.state["digest"],
            }
        if stage == "analyze":
            context["result"] = self.relative(self.folder / "results.json")
        return context

    def relative(self, path):
        return str(path.relative_to(self.root))

    def reply(self, key):
        artifact = self.state["tasks"][key]["result_path"]
        return read_json(self.root / artifact)["reply"]

    def start_task(self, key, agent, stage):
        previous = self.state["tasks"].get(key) or {}
        attempt = previous.get("attempt", 0) + 1
        task_id = str(uuid4())
        artifact = self.folder / stage / agent / task_id
        artifact.mkdir(parents=True)
        task = {
            "id": task_id,
            "agent": agent,
            "stage": stage,
            "status": "launching",
            "requested_model": self.config[agent]["model"],
            "requested_effort": self.config[agent]["effort"],
            "attempt": attempt,
            "started_at": stamp(),
            "stream": str(artifact / "stream.jsonl"),
            "result_path": self.relative(artifact / "reply.json"),
        }
        if agent == "claude" and previous.get("failure") == TURN_BUDGET:
            task["resume_session"] = previous["session"]
            task["previous_artifact"] = previous["result_path"]
        self.state["tasks"][key] = task
        self.recovering.discard(key)
        client = self.clients[agent]
        try:
            task["skills"] = skills_for(self.root, agent, stage)
            discovered = getattr(client, "discovered", None) or set()
            for skill in task["skills"]:
                if skill["name"] in discovered:
                    skill["discovered"] = "runtime_verified"
            client.begin(task)
            write_json(artifact / "assignment.json", task)
            self.save()
            source = [
                f"[Orchestra: {item['name']}] {item['purpose']} "
                f"`{item['source']}` v{item['version']}"
                for item in task["skills"]
            ]
            routing = " · ".join(source) or "Công việc xác minh, không dùng Orchestra."
            self.publish(
                f"**Runtime · {DISPLAY_NAMES[agent]} mở task {stage}** phiên "
                f"`{task['session']}`. Đã lưu quyền sở hữu lượt. {routing}"
            )
            prompt = prompt_for(
                stage,
                self.control()["objective"],
                task["skills"],
                self.task_context(stage, agent),
            )
            if task.get("resume_session"):
                prompt = (
                    "Continue the SAME assigned task from the existing conversation. "
                    "The previous CLI process stopped at its tool-turn budget, not quota. "
                    "Reuse evidence and skill sources already read; do not restart the "
                    "survey or reread large artifacts. Complete the structured answer "
                    "using at most 8 additional targeted tool calls. Report remaining "
                    "uncertainty rather than expanding the investigation indefinitely.\n"
                    + prompt
                )
            task["turn"] = client.launch(task, prompt, SCHEMAS[stage])
            task["status"] = "running"
            write_json(artifact / "assignment.json", task)
            self.save()
        except (OSError, ValueError, ClientError) as error:
            if (
                "session" in task
                and isinstance(error, ClientError)
                and error.status == UNKNOWN
            ):
                self.transition(
                    "WAITING_RECONCILE",
                    f"Kiểm tra phiên đã cấp của {DISPLAY_NAMES[agent]}.",
                )
            else:
                self.fail_task(task, error)

    def fail_task(self, task, error):
        kind = error.status if isinstance(error, ClientError) else UNKNOWN
        agent = task["agent"]
        task.update(status="failed", failure=kind, finished_at=stamp())
        if kind == QUOTA:
            self.state["quota_latches"][agent] = {
                "windows": self.state["agents"].get(agent, {}).get("windows", []),
            }
        if kind in {QUOTA, AUTH, NETWORK}:
            self.state["agents"][agent] = availability(
                kind, "Result of the active turn"
            )
            self.next_probe = 0
        self.save()
        self.publish(
            f"**Runtime · {DISPLAY_NAMES[agent]} {task['stage']} gián đoạn.** {kind}. "
            f"Phiên `{task.get('session', UNKNOWN)}`.",
            handoff=True,
        )
        self.clients[agent].release(task)

    def settle_tasks(self):
        for key, task in self.state["tasks"].items():
            if task["status"] not in ACTIVE or not task.get("session"):
                continue
            agent = task["agent"]
            path = self.root / task["result_path"]
            try:
                cached = read_json(path)
                if cached:
                    task.update(cached["runtime"])
                    reply = cached["reply"]
                else:
                    reply = self.clients[agent].result(
                        task, recover=key in self.recovering
                    )
                if reply is None:
                    continue
                validate_reply(task["stage"], reply)
                if task["stage"] == "smoke" and not (
                    "TEST" in reply["policy_line"]
                    and reply["policy_line"].strip()
                    in (self.root / "AGENTS.md").read_text(encoding="utf-8")
                ):
                    raise ValueError(
                        "The agent did not demonstrate shared policy access"
                    )
                runtime = {
                    key: task.get(key, UNKNOWN)
                    for key in ("session", "model", "effort")
                }
                write_json(path, {"runtime": runtime, "reply": reply})
            except ClientError as error:
                if key not in self.recovering or error.status != UNKNOWN:
                    self.fail_task(task, error)
                continue
            except (OSError, ValueError, KeyError) as error:
                self.fail_task(task, error)
                continue
            skill_reports = {item["name"]: item for item in reply.get("skills", [])}
            for skill in task["skills"]:
                if report := skill_reports.get(skill["name"]):
                    skill["status"] = report["status"] + "_agent_reported"
                    skill["evidence"] = report["evidence"]
            task.update(status="completed", finished_at=stamp())
            if task["stage"] == "smoke":
                verified = self.state.setdefault("verified_agents", {})
                verified[agent] = runtime | {"time": stamp()}
            self.save()
            self.persist_trace()
            self.clients[agent].release(task)
            self.recovering.discard(key)
            self.publish(
                f"**Runtime · {DISPLAY_NAMES[agent]} {task['stage']} đã xong.** "
                f"[`{self.cycle_id}`]({task['result_path']})."
            )

    def persist_trace(self, decision=None):
        if self.state["phase"] == "smoke":
            return
        path = Path("ara/trace/sessions") / f"cooperative_{self.cycle_id}.yaml"
        report = {
            "session": {
                "id": self.cycle_id,
                "timestamp": stamp(),
                "summary": decision or "Cycle in progress",
            },
            "focus": self.control()["objective"],
            "status": decision or "in_progress",
            "provenance": "user"
            if decision == "User redirected research"
            else "ai-suggested",
            "checkpoint": str(WORK / "checkpoint.json"),
            "tasks": [],
        }
        for key, task in self.state["tasks"].items():
            if "result_path" not in task:
                continue
            reply = self.reply(key) if task["status"] == "completed" else {}
            report["tasks"].append(
                {
                    "agent": DISPLAY_NAMES[task["agent"]],
                    "task": task["stage"],
                    "session": task.get("session", UNKNOWN),
                    "model": task.get("model", UNKNOWN),
                    "reasoning_effort": task.get("effort", UNKNOWN),
                    "status": task["status"],
                    "artifact": task["result_path"],
                    "summary": reply.get("summary"),
                    "verdict": reply.get("verdict"),
                    "evidence": reply.get("evidence", []),
                    "skill_usage": task.get("skills", []),
                }
            )
        write_json(self.root / path, report)
        index_path = self.root / "ara/trace/sessions/session_index.yaml"
        try:
            index = read_json(index_path, {"sessions": []})
        except ValueError:
            index = (
                None  # Preserve an external ARA index with a different serialization.
            )
        if index is not None:
            entry = {"id": self.cycle_id, "file": path.name}
            if entry not in index["sessions"]:
                index["sessions"].append(entry)
                write_json(index_path, index)
        self.state["last_trace"] = str(path)
        self.save()

    def advance(self, phase):
        self.state["phase"] = phase
        self.next_probe = 0
        self.transition("RUNNING", f"Tiếp tục {self.cycle_id}/{phase}.")

    def finish_cycle(self, decision):
        self.persist_trace(decision)
        self.publish(
            f"**Agent-reported · Hoàn tất vòng {self.cycle_id}.** {decision}. "
            f"[Biên bản]({self.state.get('last_trace', 'ara/PAPER.md')}).",
            handoff=True,
        )
        self.state.update(cycle=self.state["cycle"] + 1, tasks={}, owner=None)
        for key in ("digest", "job"):
            self.state.pop(key, None)
        self.apply_pending_objective()
        self.advance("propose")

    def apply_pending_objective(self):
        """Apply a user-requested priority change after the current round ends."""
        with locked(self.work / "control.lock"):
            control = self.control()
            pending = control.get("pending_objective")
            if not pending or self.state["cycle"] <= pending["after_cycle"]:
                return
            control.update(objective=pending["objective"], revision=control["revision"] + 1)
            control.pop("pending_objective")
            write_json(self.work / "control.json", control)
        self.state["revision"] = control["revision"]
        self.save()
        self.publish(
            "**User-directed · Đã áp dụng ưu tiên cho vòng mới.** Full mAP và Macro mAP "
            "là tiêu chí chính; identity là chẩn đoán và guardrail linh hoạt.",
            handoff=True,
        )

    def choose(self):
        reviews = {agent: self.reply(f"review/{PEER[agent]}") for agent in AGENTS}
        eligible = [agent for agent in AGENTS if reviews[agent]["verdict"] == "approve"]
        order = AGENTS if self.state["cycle"] % 2 else tuple(reversed(AGENTS))
        eligible.sort(
            key=lambda agent: (
                -reviews[agent]["priority"],
                order.index(agent),
            )
        )
        for agent in eligible:
            proposal = self.reply(f"propose/{agent}")
            signature = hypothesis_signature(proposal)
            if self.seen_hypothesis(signature):
                continue
            self.state.update(owner=agent, hypothesis_signature=signature)
            self.advance("prepare")
            return
        self.finish_cycle("Peer review found no eligible independent pilot")

    def seen_hypothesis(self, signature):
        ledger = self.root / LEDGER
        if not ledger.is_file():
            return False
        return any(
            json.loads(line).get("hypothesis_signature") == signature
            for line in ledger.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )

    def append_ledger(self, status, **fields):
        path = self.root / LEDGER
        path.parent.mkdir(parents=True, exist_ok=True)
        event_id = f"{self.cycle_id}/{status}"
        if path.is_file() and any(
            json.loads(line).get("cooperative_event") == event_id
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ):
            return
        record(
            self.cycle_id,
            ledger_path=path,
            status=status,
            cooperative_event=event_id,
            **fields,
        )

    def poll_job(self):
        job = self.state.get("job")
        if not job or job.get("status") in {"completed", "failed"}:
            return
        receipt = read_json(self.folder / "job-receipt.json")
        if not receipt:
            return
        if "exit_code" not in receipt:
            if job.get("status") != "running":
                job.update(status="running", pid=receipt["pid"])
                self.save()
                self.publish(
                    f"**Runtime · {self.cycle_id} đang chạy.** PID {receipt['pid']}."
                )
            return
        result_path = self.folder / "results.json"
        try:
            artifact = read_json(result_path, {})
        except ValueError:
            artifact = {}
        split = self.reply(f"propose/{self.state['owner']}")["split"]
        valid = (
            receipt["exit_code"] == 0
            and isinstance(artifact, dict)
            and artifact.get("split") == split
            and isinstance(artifact.get("metrics"), dict)
            and bool(artifact["metrics"])
        )
        job.update(
            status="completed" if valid else "failed", exit_code=receipt["exit_code"]
        )
        self.append_ledger(
            job["status"],
            split=split,
            artifacts=[self.relative(result_path)],
            hypothesis_signature=self.state["hypothesis_signature"],
        )
        self.save()
        self.publish(
            f"**Runtime · Pilot {self.cycle_id} {job['status']}.** "
            f"[Receipt]({self.relative(self.folder / 'job-receipt.json')}).",
            handoff=True,
        )

    def run_phase(self):
        job = self.state.get("job")
        if job:
            if job["status"] == "completed":
                self.advance("analyze")
            elif job["status"] == "failed":
                self.finish_cycle("Pilot failed or did not produce matching evidence")
            else:
                self.transition(
                    "WAITING_PILOT", "Đợi receipt của pilot. Không tự khởi chạy lại."
                )
            return
        if not self.config.get("runner"):
            self.transition(
                "WAITING_RUNNER", "Chưa cấu hình lệnh runner được ủy quyền."
            )
            return
        owner = self.state["owner"]
        proposal = self.reply(f"propose/{owner}")
        split = proposal["split"]
        if split not in self.config.get("runner_splits", ["TRAIN"]):
            self.transition(
                "WAITING_RUNNER", f"Runner chưa được phép dùng split {split}."
            )
            return
        digest = self.state["digest"]
        if pilot_digest(self.folder) != digest:
            self.transition("WAITING_RECONCILE", "Pilot đã thay đổi sau phản biện.")
            return
        command = [
            arg.replace("{pilot_dir}", str(self.folder))
            for arg in self.config["runner"]
        ]
        write_json(
            self.folder / "job-command.json",
            {"argv": command, "split": split, "digest": digest},
        )
        self.state["job"] = {
            "status": "launching",
            "digest": digest,
            "intent_at": stamp(),
        }
        self.save()
        self.append_ledger(
            "started",
            split=split,
            hypothesis=proposal["hypothesis"],
            hypothesis_signature=self.state["hypothesis_signature"],
            artifacts=[self.relative(self.folder / "protocol.md")],
            digest=digest,
        )
        self.publish(
            f"**Runtime · Khóa lượt chạy {self.cycle_id}.** "
            f"[Giao thức]({self.relative(self.folder / 'protocol.md')}).",
            handoff=True,
        )
        try:
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "tools.research_supervisor",
                    "_worker",
                    str(self.folder),
                ],
                cwd=self.root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            self.transition(
                "WAITING_RECONCILE",
                "Worker chưa báo receipt. Cần đối soát trước khi chạy lại.",
            )

    def next_phase(self):
        stage = self.state["phase"]
        owner = self.state["owner"]
        if stage == "smoke":
            self.state.update(cycle=1, tasks={})
            self.advance("propose")
        elif stage == "propose":
            self.advance("review")
        elif stage == "review":
            self.choose()
        elif stage == "prepare":
            reply = self.reply(f"prepare/{owner}")
            atomic_text(self.folder / "pilot.py", reply["pilot_code"])
            atomic_text(self.folder / "protocol.md", reply["protocol"])
            self.state["digest"] = pilot_digest(self.folder)
            self.advance("preflight")
        elif stage == "preflight":
            review = self.reply(f"preflight/{PEER[owner]}")
            if (
                review["verdict"] != "approve"
                or review["digest"] != self.state["digest"]
            ):
                self.finish_cycle(
                    "Peer rejected the implementation or the evidence digest"
                )
            else:
                self.advance("run")
        elif stage == "analyze":
            verdicts = [self.reply(key)["verdict"] for key in self.tasks_for()]
            decision = (
                verdicts[0]
                if len(set(verdicts)) == 1
                else f"peer disagreement ({', '.join(verdicts)})"
            )
            self.finish_cycle(decision)

    def tick(self):
        if time.monotonic() >= self.next_probe and not self.want_stop:
            self.refresh()
        self.settle_tasks()
        self.poll_job()
        self.reconcile_prior()
        self.apply_pending_objective()
        # Reconcile the explicit terminal receipt from older client versions which
        # classified max-turn exhaustion as UNKNOWN. Never infer it from silence.
        for task in self.state["tasks"].values():
            if task.get("agent") != "claude" or task.get("status") != "failed" or task.get("failure") != UNKNOWN:
                continue
            stream = Path(task.get("stream", ""))
            if not stream.is_file():
                continue
            terminal = None
            for line in stream.read_text(errors="replace").splitlines():
                try:
                    packet = json.loads(line)
                except ValueError:
                    continue
                if packet.get("type") == "result":
                    terminal = packet
            if terminal and terminal.get("session_id") == task.get("session") and terminal.get("subtype") == "error_max_turns":
                task["failure"] = TURN_BUDGET
                self.save()
        active = any(task["status"] in ACTIVE for task in self.state["tasks"].values())
        control = self.control()
        mode = "stop" if self.want_stop else control["mode"]
        if mode == "stop":
            draining = any(
                t["status"] == "running" and k not in self.recovering
                for k, t in self.state["tasks"].items()
            )
            self.transition(
                "STOPPING" if draining else "STOPPED",
                "Đã khóa khởi tạo mới. Pilot độc lập giữ nguyên.",
            )
            return draining
        if mode == "pause":
            self.transition("PAUSED", "Người dùng đã tạm dừng khởi tạo công việc mới.")
            return True
        if any(
            health["status"] != AVAILABLE for health in self.state["agents"].values()
        ):
            details = ", ".join(
                f"{DISPLAY_NAMES[agent]}={self.state['agents'][agent]['status']}"
                for agent in AGENTS
            )
            self.transition("WAITING_AGENTS", details + ". Chờ xác minh cả hai agent.")
            return True
        if self.waiting_prior():
            self.transition(
                "WAITING_EXISTING_RUNS", "Đợi artifact hoàn tất của các run đã đăng ký."
            )
            return True
        if not (self.root / "ara/PAPER.md").is_file():
            self.transition(
                "WAITING_SHARED_STATE", "Chưa xác minh được manifest ARA dùng chung."
            )
            return True
        if control["revision"] != self.state["revision"]:
            if active or (self.state.get("job") or {}).get("status") in ACTIVE:
                self.transition(
                    "WAITING_REDIRECT", "Đợi lượt đang chạy trước khi đổi hướng."
                )
                return True
            self.state["revision"] = control["revision"]
            if self.state["phase"] != "smoke":
                self.finish_cycle("User redirected research")
        stage = self.state["phase"]
        if stage == "run":
            if self.control() == control:
                self.run_phase()
            return True
        tasks = self.tasks_for()
        if any(
            t["status"] == "launching"
            or (k in self.recovering and t["status"] == "running")
            for k, t in tasks.items()
        ):
            self.transition(
                "WAITING_RECONCILE", "Đợi bằng chứng lượt đã cấp. Chưa cấp task mới."
            )
            return True
        participants = {
            "prepare": [self.state["owner"]],
            "preflight": [PEER.get(self.state["owner"])],
        }
        for agent in participants.get(stage, AGENTS):
            key = f"{stage}/{agent}"
            task = tasks.get(key)
            if task and task["status"] in ACTIVE:
                continue
            if task and task["status"] == "completed":
                continue
            if task and (task.get("failure") not in RETRYABLE or task["attempt"] >= 3):
                self.transition(
                    "WAITING_RECONCILE", f"Task {key} chưa có kết quả hợp lệ."
                )
                return True
            if self.control() != control:
                return True
            self.transition("RUNNING", f"Tiếp tục {self.cycle_id}/{stage}.")
            self.start_task(key, agent, stage)
            if self.state["tasks"][key]["status"] != "running":
                return True
        tasks = self.tasks_for()
        if tasks and all(task["status"] == "completed" for task in tasks.values()):
            self.next_phase()
        return True

    def close(self):
        for client in self.clients.values():
            client.close()


def hypothesis_signature(proposal):
    content = "\n".join(proposal[key] for key in ("hypothesis", "control", "split"))
    return hashlib.sha256(" ".join(content.casefold().split()).encode()).hexdigest()


def worker(folder):
    receipt = folder / "job-receipt.json"
    with locked(folder / "job.lock", blocking=False):
        if receipt.exists():
            return 1
        job = read_json(folder / "job-command.json")
        write_json(receipt, {"pid": os.getpid(), "started_at": stamp()})
        if pilot_digest(folder) != job["digest"]:
            write_json(
                receipt, {"pid": os.getpid(), "exit_code": 2, "finished_at": stamp()}
            )
            return 2
        with (folder / "job.log").open("a", encoding="utf-8") as output:
            try:
                result = subprocess.run(
                    job["argv"],
                    cwd=folder,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    check=False,
                    env={
                        **os.environ,
                        "RCR_PILOT_DIR": str(folder),
                        "RCR_PILOT_SPLIT": job["split"],
                    },
                )
                code = result.returncode
            except OSError:
                code = 127
        write_json(
            receipt, {"pid": os.getpid(), "exit_code": code, "finished_at": stamp()}
        )
        return code


def init(root, path, claude_bin):
    if path.exists():
        raise ValueError(f"Configuration already exists at {path}")
    extensions = Path.home() / ".vscode/extensions"
    candidates = sorted(
        extensions.glob("anthropic.claude-code-*/resources/native-binary/claude")
    )
    claude_cli = (
        claude_bin
        or shutil.which("claude")
        or (str(candidates[-1]) if candidates else "claude")
    )
    config = {
        "codex": {
            "command": ["codex", "app-server", "--listen", "stdio://"],
            "model": "gpt-6.2-sol",
            "effort": "max",
        },
        "claude": {
            "command": [claude_cli],
            "model": "claude-opus-5-5",
            "effort": "high",
        },
        "poll_seconds": 90,
        "runner": None,
        "runner_splits": ["TRAIN"],
        "prior_runs": [
            {
                "id": "E016",
                "artifact": "runs/rcr-sigir-20261208/e016/results.json",
                "required_key": "mean_minimum_minus_mean_pp",
            }
        ],
    }
    write_json(path, config)
    print(path.relative_to(root) if path.is_relative_to(root) else path)


def user_control(work, action, objective):
    with locked(work / "control.lock"):
        control = read_json(work / "control.json", DEFAULT_CONTROL.copy())
        if action == "redirect":
            if not objective or len(objective) > 2000:
                raise ValueError(
                    "Provide a nonempty objective of up to 2,000 characters"
                )
            control.update(objective=objective, revision=control["revision"] + 1)
            control.pop("pending_objective", None)
        else:
            control["mode"] = {"pause": "pause", "resume": "run", "stop": "stop"}[
                action
            ]
        write_json(work / "control.json", control)
    print(json.dumps(control, ensure_ascii=False, indent=2))


def queue_objective(work, objective, after_cycle):
    """Queue a priority change without interrupting the current round."""
    if not objective or len(objective) > 2000 or type(after_cycle) is not int:
        raise ValueError("Invalid deferred objective")
    with locked(work / "control.lock"):
        control = read_json(work / "control.json", DEFAULT_CONTROL.copy())
        control["pending_objective"] = {
            "after_cycle": after_cycle, "objective": objective, "provenance": "user"
        }
        write_json(work / "control.json", control)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / WORK / "config.json")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("init")
    setup.add_argument("--claude-bin")
    for name in ("doctor", "start", "status", "pause", "resume", "stop"):
        commands.add_parser(name)
    commands.add_parser("redirect").add_argument("objective")
    commands.add_parser("_worker", help=argparse.SUPPRESS).add_argument(
        "folder", type=Path
    )
    args = parser.parse_args(argv)
    work = ROOT / WORK
    try:
        if args.command == "_worker":
            return worker(args.folder)
        if args.command == "init":
            init(ROOT, args.config, args.claude_bin)
        elif args.command == "status":
            state = read_json(work / "checkpoint.json", {"status": "NOT_STARTED"})
            print(
                json.dumps(
                    {
                        "control": read_json(work / "control.json", DEFAULT_CONTROL),
                        "supervisor_running": supervisor_running(work),
                        "checkpoint": state,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif args.command in {"pause", "resume", "stop", "redirect"}:
            user_control(work, args.command, getattr(args, "objective", None))
        else:
            config = load_config(args.config)
            supervisor = Supervisor(ROOT, config)
            try:
                if args.command == "doctor":
                    print(json.dumps(supervisor.probe(), ensure_ascii=False, indent=2))
                else:
                    with locked(work / "supervisor.lock", blocking=False):
                        # Reload the checkpoint after taking exclusive ownership.
                        supervisor = Supervisor(ROOT, config)
                        for sig in (signal.SIGINT, signal.SIGTERM):
                            signal.signal(
                                sig, lambda *_: setattr(supervisor, "want_stop", True)
                            )
                        while supervisor.tick():
                            time.sleep(2)
            finally:
                supervisor.close()
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
