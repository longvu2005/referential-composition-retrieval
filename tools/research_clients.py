"""Supported runtime interfaces for the RCR research supervisor."""

import json
import queue
import re
import subprocess
import threading
from datetime import UTC, datetime
from pathlib import Path

UNKNOWN = "UNKNOWN"
QUOTA = "QUOTA_EXHAUSTED"
AUTH = "AUTH_FAILED"
NETWORK = "NETWORK_FAILED"
AVAILABLE = "AVAILABLE"
TURN_BUDGET = "TURN_BUDGET_EXHAUSTED"
INTERRUPTED = "TASK_INTERRUPTED"
INVALID_RESULT = "INVALID_RESULT"
CLAUDE_GUARD = [
    "--restricted",
    "--strict-mcp-config",
    "--mcp-config",
    '{"mcpServers":{}}',
    "--permission-mode",
    "plan",
    "--permission-prompts",
    "none",
]


class ClientError(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def availability(status, source, windows=None):
    return {
        "status": status,
        "source": source,
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "windows": windows or [],
    }


def codex_error(data):
    code = data.get("codexErrorInfo")
    if isinstance(code, str):
        if code == "contextWindowExceeded":
            return "CONTEXT_WINDOW_EXHAUSTED"
        if code in {
            "usageLimitExceeded",
            "rateLimitExceeded",
            "apiKeySpendLimitExceeded",
            "projectSpendLimitExceeded",
            "organizationSpendLimitExceeded",
        }:
            return QUOTA
        if code == "unauthorized":
            return AUTH
    if isinstance(code, dict):
        for kind, detail in code.items():
            http = detail.get("httpStatusCode") if isinstance(detail, dict) else None
            if http in (401, 403):
                return AUTH
            if http == 429:
                return QUOTA
            if kind in {
                "httpConnectionFailed",
                "responseStreamConnectionFailed",
                "responseStreamDisconnected",
                "responseTooManyFailedAttempts",
            }:
                return NETWORK
    return classify_failure(data.get("message", ""))


def classify_failure(message):
    """Recognize explicit CLI failure signals. Ambiguous errors stay UNKNOWN."""
    message = str(message).casefold()
    if re.search(
        r"\b(usage limit exceeded|you.ve hit your (?:[a-z]+ )?limit|you have reached "
        r"(your |the )?(usage|rate) limit|rate_limit_error)\b",
        message,
    ):
        return QUOTA
    if re.search(
        r"\b(not logged in|please (run )?(/login|log in)|unauthorized|"
        r"invalid authentication|authentication failed|invalid api key|"
        r"authentication_error)\b",
        message,
    ):
        return AUTH
    if re.search(
        r"\b(econnreset|enotfound|econnrefused|enetunreach|connection refused|"
        r"network error|error sending request|failed to connect|dns error|"
        r"operation timed out|connection reset)\b",
        message,
    ):
        return NETWORK
    return UNKNOWN


def codex_quota(payload, model):
    """Use only authoritative included-usage permission to infer recovery."""
    general = payload.get("rateLimits") or {}
    buckets = payload.get("rateLimitsByLimitId") or {}
    default_id = general.get("limitId") or "codex"
    relevant = {default_id: general}
    relevant.update(
        {
            key: value
            for key, value in buckets.items()
            if key == default_id
            or key == model
            or value.get("normalModelSlug") == model
        }
    )
    windows = []
    stopped = False
    for key, bucket in relevant.items():
        stopped |= bool(
            bucket.get("rateLimitReachedType") or bucket.get("spendControlReached")
        )
        for name in ("primary", "secondary"):
            window = bucket.get(name) or {}
            percent = window.get("usedPercent")
            if not isinstance(percent, (int, float)) or not 0 <= percent <= 100:
                continue
            stopped |= percent == 100
            reset = window.get("resetsAt")
            reset_text = UNKNOWN
            if isinstance(reset, int):
                try:
                    reset_text = datetime.fromtimestamp(reset, UTC).isoformat()
                except (OSError, OverflowError, ValueError):
                    pass
            windows.append(
                {
                    "window": f"{key}/{name}",
                    "used_percent": percent,
                    "reset": reset_text,
                }
            )
    if stopped:
        status = QUOTA
    else:
        status = AVAILABLE if payload.get("ordinaryUsageAllowed") is True else UNKNOWN
    return availability(status, "account/rateLimits/read", windows)


CLAUDE_WINDOW = re.compile(
    r"^(Current session|Current week \([^)]+\)):\s+(\d+(?:\.\d+)?)% used"
    r"(?:\s+[·•]\s+resets ([^\r\n]+))?\s*$",
    re.MULTILINE | re.IGNORECASE,
)


def claude_quota(result, model):
    """Parse recognized, subscription-only /usage output without inference calls."""
    source = "Claude Code /usage"
    body = result.get("result", "")
    if result.get("is_error") or result.get("subtype") != "success":
        return availability(classify_failure(body), source)
    tokens = result.get("usage") or {}
    if tokens.get("input_tokens") != 0 or tokens.get("output_tokens") != 0:
        return availability(UNKNOWN, "Claude /usage did not return a zero-token report")
    if "you are currently using your subscription" not in body.casefold():
        return availability(
            UNKNOWN, "Claude /usage subscription status was not recognized"
        )
    windows = []
    unparsed = False
    lines = body.splitlines()
    for line in lines:
        if not line.startswith(("Current session", "Current week")):
            continue
        match = CLAUDE_WINDOW.fullmatch(line)
        if not match:
            unparsed = True
            continue
        label, percent, reset = match.groups()
        percent = float(percent)
        if not 0 <= percent <= 100:
            unparsed = True
            continue
        if label.startswith("Current week") and "all models" not in label.casefold():
            family = label.partition("(")[2].removesuffix(")").casefold()
            if family not in model.casefold() and not any(
                name in family and name in model.casefold()
                for name in ("opus", "sonnet", "haiku")
            ):
                continue
        windows.append(
            {"window": label, "used_percent": percent, "reset": reset or UNKNOWN}
        )

    if any(window["used_percent"] == 100 for window in windows):
        return availability(QUOTA, source, windows)
    required = {"Current session", "Current week (all models)"}
    shows_overage = re.search(r"^\s*(extra usage|usage credits)\b", body, re.I | re.M)
    if unparsed or shows_overage or not required <= {w["window"] for w in windows}:
        return availability(UNKNOWN, source, windows)
    return availability(AVAILABLE, source, windows)


class Codex:
    def __init__(self, config, root):
        self.config = config
        self.root = root
        self.process = None
        self.reader = None
        self.replies = {}
        self.turns = {}
        self.messages = {}
        self.lock = threading.Lock()
        self.request_id = 0
        self.discovered = None

    def open(self):
        if self.process and self.process.poll() is None:
            return
        self.close()
        try:
            self.process = subprocess.Popen(
                self.config["command"],
                cwd=self.root,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except OSError as error:
            raise ClientError(UNKNOWN, "Codex App Server could not start") from error
        self.reader = threading.Thread(
            target=self.read_messages, args=(self.process,), daemon=True
        )
        self.reader.start()
        try:
            self.rpc(
                "initialize",
                {
                    "clientInfo": {
                        "name": "rcr_research",
                        "title": "RCR Research",
                        "version": "1.0",
                    },
                },
            )
            self.send({"method": "initialized"})
        except ClientError:
            self.close()
            raise

    def read_messages(self, process):
        for line in process.stdout:
            try:
                packet = json.loads(line)
            except ValueError:
                continue
            if not isinstance(packet, dict):
                continue
            params = packet.get("params") or {}
            method = packet.get("method")
            if "id" in packet and method:
                # Research turns have no permission to escalate or request input.
                try:
                    self.send(
                        {
                            "id": packet["id"],
                            "error": {
                                "code": -32601,
                                "message": "Research turns cannot request approval",
                            },
                        }
                    )
                except ClientError:
                    break
            elif "id" in packet:
                with self.lock:
                    reply = self.replies.get(packet["id"])
                if reply is not None:
                    reply.put(packet)
            elif method == "item/completed":
                item = params["item"]
                if item.get("type") == "agentMessage":
                    with self.lock:
                        self.messages.setdefault(params["threadId"], []).append(
                            item["text"]
                        )
            elif method == "turn/completed":
                with self.lock:
                    self.turns[params["threadId"]] = params["turn"]
        with self.lock:
            for reply in self.replies.values():
                reply.put(None)

    def send(self, packet):
        try:
            with self.lock:
                self.process.stdin.write(json.dumps(packet) + "\n")
                self.process.stdin.flush()
        except (OSError, ValueError, AttributeError) as error:
            raise ClientError(
                UNKNOWN, "Codex App Server transport disconnected"
            ) from error

    def rpc(self, method, params=None):
        with self.lock:
            self.request_id += 1
            request_id = self.request_id
            reply = queue.Queue()
            self.replies[request_id] = reply
        packet = {"method": method, "id": request_id}
        if params is not None:
            packet["params"] = params
        try:
            self.send(packet)
            try:
                response = reply.get(timeout=25)
            except queue.Empty as error:
                raise ClientError(UNKNOWN, f"Codex {method} did not respond") from error
            if response is None:
                raise ClientError(UNKNOWN, f"Codex {method} disconnected")
            if "error" in response:
                raise ClientError(
                    codex_error(response["error"]), f"Codex {method} returned an error"
                )
            return response["result"]
        finally:
            with self.lock:
                self.replies.pop(request_id, None)

    def probe(self):
        self.open()
        auth = self.rpc("account/read", {"refreshToken": False})
        account = auth.get("account") or {}
        if not account:
            return availability(AUTH, "Codex account/read")
        if account.get("type") != "chatgpt":
            return availability(UNKNOWN, "Codex quota requires ChatGPT authentication")
        limits = self.rpc("account/rateLimits/read")
        if self.discovered is None:
            try:
                catalog = self.rpc("skills/list", {"cwds": [str(self.root)]})
                self.discovered = {
                    item["name"]
                    for entry in catalog["data"]
                    for item in entry["skills"]
                    if item.get("enabled")
                }
            except (ClientError, KeyError):
                self.discovered = set()
        return codex_quota(limits, self.config["model"])

    def begin(self, task):
        self.open()
        params = {
            "cwd": str(self.root),
            "model": self.config["model"],
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "config": {
                "model_reasoning_effort": self.config["effort"],
                "mcp_servers": {},
                "web_search": "disabled",
            },
        }
        source_session = task.get("previous_session")
        if source_session in self.config.get("continuation_sessions", []):
            response = self.rpc(
                "thread/fork",
                params | {"threadId": source_session, "excludeTurns": True},
            )
            task["continued_from_session"] = source_session
        else:
            response = self.rpc("thread/start", params | {"ephemeral": False})
        thread = response["thread"]["id"]
        task.update(
            session=thread,
            model=response.get("model") or UNKNOWN,
            effort=response.get("reasoningEffort") or UNKNOWN,
        )

    def launch(self, task, prompt, schema):
        result = self.rpc(
            "turn/start",
            {
                "threadId": task["session"],
                "input": [{"type": "text", "text": prompt}],
                "outputSchema": schema,
                "approvalPolicy": "never",
                "sandboxPolicy": {"type": "readOnly", "networkAccess": False},
            },
        )
        return result["turn"]["id"]

    def result(self, task, recover=False):
        thread = task["session"]
        with self.lock:
            turn = self.turns.get(thread)
            streamed = self.messages.get(thread, [])[:]
        if (turn is None or not turn.get("items")) and (
            recover or not self.process or self.process.poll() is not None
        ):
            self.open()
            turns = self.rpc("thread/read", {"threadId": thread, "includeTurns": True})[
                "thread"
            ]["turns"]
            if task.get("turn"):
                turn = next(
                    (item for item in turns if item["id"] == task["turn"]), None
                )
            elif len(turns) == 1:
                turn = turns[0]
            elif recover and task.get("status") == "launching" and not turns:
                raise ClientError(INTERRUPTED, "Session has no submitted turn")
        if not turn or turn.get("status") == "inProgress":
            return None
        if task.get("turn") and task["turn"] != turn.get("id"):
            raise ClientError(
                UNKNOWN, "Codex persisted turn did not match task ownership"
            )
        if turn.get("status") != "completed":
            if turn.get("status") == "interrupted":
                raise ClientError(INTERRUPTED, "Codex turn was interrupted")
            kind = codex_error(turn.get("error") or {})
            raise ClientError(
                INVALID_RESULT if kind == UNKNOWN else kind,
                "Codex turn did not complete",
            )
        messages = [
            item["text"]
            for item in turn.get("items", [])
            if item.get("type") == "agentMessage"
        ] or streamed
        if not messages and not recover:
            return self.result(task, recover=True)
        if not messages:
            raise ClientError(
                INVALID_RESULT, "Codex turn completed without a result message"
            )
        return json.loads(messages[-1])

    def release(self, task):
        thread = task.get("session")
        with self.lock:
            self.turns.pop(thread, None)
            self.messages.pop(thread, None)
        if thread and self.process and self.process.poll() is None:
            try:
                self.rpc("thread/unsubscribe", {"threadId": thread})
            except ClientError:
                pass

    def close(self):
        if not self.process:
            return
        self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.reader:
            self.reader.join(timeout=2)
        self.process.stdout.close()
        self.process = None


class Claude:
    def __init__(self, config, root):
        self.config = config
        self.root = root
        self.processes = {}
        self.stream_offsets = {}

    def cli_json(self, args):
        try:
            execution = subprocess.run(
                self.config["command"] + args,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=28,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as error:
            raise ClientError(UNKNOWN, "Claude CLI did not return a status") from error
        try:
            return json.loads(execution.stdout)
        except ValueError as error:
            raise ClientError(
                classify_failure(execution.stderr), "Claude CLI status unavailable"
            ) from error

    def probe(self):
        auth = self.cli_json(["auth", "status", "--json"])
        if auth.get("loggedIn") is not True:
            return availability(AUTH, "Claude auth status")
        if (auth.get("authMethod"), auth.get("apiProvider")) != (
            "claude.ai",
            "firstParty",
        ):
            return availability(
                UNKNOWN, "Claude quota requires first-party subscription authentication"
            )
        payload = self.cli_json(
            [
                *CLAUDE_GUARD,
                "--print",
                "--output-format",
                "json",
                "--no-session-persistence",
                "--tools",
                "",
                "--max-turns",
                "1",
                "--",
                "/usage",
            ]
        )
        return claude_quota(payload, self.config["model"])

    def begin(self, task):
        task["session"] = task.get("resume_session") or task["id"]

    def launch(self, task, prompt, schema):
        argv = self.config["command"] + [
            *CLAUDE_GUARD,
            "--print",
            "--verbose",
            "--output-format",
            "stream-json",
            "--resume" if task.get("resume_session") else "--session-id",
            task["session"],
            "--model",
            self.config["model"],
            "--effort",
            self.config["effort"],
            "--max-turns",
            "24",
            "--tools",
            "Read,Glob,Grep",
            "--json-schema",
            json.dumps(schema),
            "--",
            prompt,
        ]
        try:
            with Path(task["stream"]).open("xb") as output:
                proc = subprocess.Popen(
                    argv,
                    cwd=self.root,
                    stdout=output,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
        except OSError as error:
            raise ClientError(UNKNOWN, "Claude CLI could not start") from error
        self.processes[task["session"]] = proc
        task["pid"] = proc.pid
        return None

    def result(self, task, recover=False):
        process = self.processes.get(task["session"])
        path = Path(task["stream"])
        if not path.is_file():
            return None
        result = None
        with path.open("rb") as output:
            output.seek(self.stream_offsets.get(path, 0))
            while line := output.readline():
                try:
                    packet = json.loads(line)
                except ValueError:
                    if not line.endswith(b"\n") and (
                        process is None or process.poll() is None
                    ):
                        break
                    self.stream_offsets[path] = output.tell()
                    continue
                self.stream_offsets[path] = output.tell()
                if packet.get("session_id") not in (None, task["session"]):
                    raise ClientError(
                        UNKNOWN, "Claude session did not match task ownership"
                    )
                if packet.get("type") == "system" and packet.get("subtype") == "init":
                    task["model"] = packet.get("model") or UNKNOWN
                    task["effort"] = packet.get("effort") or UNKNOWN
                    visible = packet.get("skills") or []
                    for skill in task.get("skills", []):
                        if skill["name"] in visible:
                            skill["discovered"] = "runtime_verified"
                if packet.get("type") == "assistant":
                    message = packet.get("message") or {}
                    if message.get("model", "").startswith("claude-"):
                        task["model"] = message["model"]
                if packet.get("type") == "rate_limit_event":
                    info = packet.get("rate_limit_info") or {}
                    if (
                        info.get("isUsingOverage") is True
                        or info.get("status") == "rejected"
                    ):
                        raise ClientError(
                            QUOTA, "Claude reported a blocked included-usage limit"
                        )
                if packet.get("type") == "result":
                    result = packet
        if not result:
            if process and process.poll() is not None:
                raise ClientError(
                    INTERRUPTED, "Claude CLI exited without a final result"
                )
            return None
        if result.get("is_error") or result.get("subtype") != "success":
            if result.get("subtype") == "error_max_turns":
                raise ClientError(
                    TURN_BUDGET, "Claude exhausted this task's tool-turn budget"
                )
            error = " ".join(
                [str(result.get("result", "")), str(result.get("errors", []))]
            )
            raise ClientError(classify_failure(error), "Claude turn did not complete")
        if isinstance(result.get("structured_output"), dict):
            return result["structured_output"]
        return json.loads(result.get("result", ""))

    def release(self, task):
        self.stream_offsets.pop(Path(task["stream"]), None)
        proc = self.processes.pop(task.get("session"), None)
        if proc is not None:
            proc.poll()

    def close(self):
        for proc in self.processes.values():
            proc.poll()
