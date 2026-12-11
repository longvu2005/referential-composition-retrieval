"""Deterministic campaign monitor: writes runs/rcr-sigir-20261208/STATUS.md every few minutes.

For each GPU server it records the running lab job, GPU load, the arms finished in the
lab logs of the last 24 hours with their headline metrics (and the delta against the
first reference arm), and any traceback. No LLM involved; the research log links here.

Usage: python monitor_status.py [interval_seconds]   (runs until killed)
"""

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/rcr-sigir-20261208/STATUS.md"
SERVERS = {"GPU1": ("10533", "90.84.236.149")}  # GPU2 (41039) lost 2026-12-10 ~10:20 UTC
LAB = "/workspace/runs/rcr-sigir-20261208/e017x"
KEYS = ("full_ap", "macro", "INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")
REMOTE = r"""
cd %s 2>/dev/null || exit 0
echo "@@gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null)"
for p in $(pgrep -f "e017_la[b].py|e042_la[b].py|e031_unio[n].py|e023_diagnos[e].py|e05[0-9]_[a-z0-9_]*[.]py|e017_ban[k].py"); do echo "@@job $(tr '\0' ' ' < /proc/$p/cmdline | sed 's#/workspace/runs/rcr-sigir-20261208/##g')"; done
for f in $(find logs -name '*.log' -mmin -1440 | sort); do
  echo "@@log $f $(stat -c %%Y $f)"
  grep -h 'cross-fit in\|^[A-Za-z0-9+-]* {\|Traceback\|Error\| VAL {\|^val \|^train \|^20[0-9][0-9]-[0-9-]*T' $f | cut -c1-6000
done
""" % LAB


def fetch(port, host):
    try:
        out = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "-p", port, f"root@{host}", REMOTE],
            capture_output=True, text=True, timeout=90,
        )
        return out.stdout, None
    except Exception as error:  # noqa: BLE001
        return "", str(error)


def fmt(v):
    return f"{v:.2f}" if isinstance(v, (int, float)) else "–"


def section(name, port, host):
    text, error = fetch(port, host)
    lines = [f"## {name} (`ssh -p {port} root@{host}`)", ""]
    if error or not text:
        return lines + [f"Không kết nối được: {error or 'không có phản hồi'}", ""]
    gpu, jobs, logs, current = "", [], {}, None
    for line in text.splitlines():
        if line.startswith("@@gpu"):
            gpu = line[6:].strip()
        elif line.startswith("@@job"):
            jobs.append(line[6:].strip())
        elif line.startswith("@@log"):
            _, path, stamp = line.split()
            current = logs.setdefault(path, {"time": int(stamp), "rows": []})
        elif current is not None:
            current["rows"].append(line)
    lines.append(f"GPU: {gpu or '–'}")
    lines.append("")
    lines.append("Đang chạy: " + ("; ".join(f"`{j}`" for j in jobs) if jobs else "không có job nào"))
    lines.append("")
    for path, info in sorted(logs.items(), key=lambda kv: -kv[1]["time"]):
        when = datetime.fromtimestamp(info["time"], timezone.utc).strftime("%H:%M")
        lines.append(f"**{path}** (ghi lần cuối {when} UTC)")
        lines.append("")
        table = ["| arm | Full | Macro | IND | GROUP | DUAL | REL | Δ Full vs tham chiếu |", "|---|---|---|---|---|---|---|---|"]
        notes = []
        for row in info["rows"]:
            if " {" in row and not row.startswith(("train ", "val ")):
                name_, _, payload = row.partition(" {")
                try:
                    data = json.loads("{" + payload)
                except json.JSONDecodeError:
                    continue
                if name_.endswith(" VAL"):
                    notes.append(f"- VAL `{name_[:-4]}`: Full {fmt(data.get('full_map'))}, Macro {fmt(data.get('macro_full_map'))}, "
                                 f"DUAL {fmt(data.get('DUAL'))}, REL {fmt(data.get('RELATIONAL'))}")
                    continue
                ref = next((k for k in data if k.startswith("full_ap vs ") and not k.endswith("S_D")), None)
                delta = data.get(ref) if ref else None
                dtext = f"{delta[0]:+.2f} [{delta[1]:+.2f}, {delta[2]:+.2f}] vs {ref[11:]}" if delta else "–"
                table.append(f"| {name_} | " + " | ".join(fmt(data.get(k)) for k in KEYS) + f" | {dtext} |")
            elif "cross-fit in" in row:
                notes.append(f"- {row}")
            elif row[:2] == "20" and "T" in row[:16]:  # orchestration step (UTC)
                notes.append(f"- {row}")
            elif row.startswith(("train ", "val ")):
                notes.append(f"- {row[:300]}")
            elif "Traceback" in row or "Error" in row:
                notes.append(f"- ⚠ {row[:300]}")
        if len(table) > 2:
            lines += table + [""]
        lines += notes + [""]
    return lines


def main():
    interval = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    while True:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        body = [
            "# Trạng thái máy chạy (tự động)",
            "",
            f"*Cập nhật tự động lúc {now} UTC, mỗi {interval // 60} phút, bởi "
            "[monitor_status.py](../../scripts/experiments/sigir/monitor_status.py). "
            "Diễn giải khoa học nằm ở [RESEARCH_LOG.md](RESEARCH_LOG.md).*",
            "",
        ]
        for name, (port, host) in SERVERS.items():
            body += section(name, port, host)
        OUT.write_text("\n".join(body) + "\n")
        time.sleep(interval)


if __name__ == "__main__":
    main()
