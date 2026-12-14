#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""gpustats in the terminal: nvidia-smi on the hosts of ~/.config/gpustats/hosts.json, redrawn like watch.

The hosts, in order and with those collapsed, are kept in that file. Keys add, remove and
collapse hosts by editing it, and edits to it made elsewhere (by hand, or by another copy of
this) show at once. Each host gets one ssh session that streams a record every interval, reconnecting with
backoff when it drops.

  uv run gpustats.py [--interval SECONDS] [--hosts PATH]
  keys: ↑↓ or j/k move, ←→ scroll commands, a add, d remove, space collapse, q quit
"""
import argparse
import json
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import termios
import threading
import time
import tty as tty_mod

HOSTS = os.path.expanduser("~/.config/gpustats/hosts.json")

# Sent to "sh -s -- <interval>" on each host. It prints one record per interval until the ssh
# channel closes; the next write then fails (SIGPIPE), so nothing is left running on the host.
PROBE = rb"""interval=$1
csv='--format=csv,noheader,nounits'
limit=
command -v timeout > /dev/null 2>&1 && limit='timeout 10'
smi=
command -v nvidia-smi > /dev/null 2>&1 && smi="$limit nvidia-smi"
while :; do
    {
        echo @@begin
        echo @@gpu
        if [ -n "$smi" ]; then
            $smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit $csv 2>&1
            apps=$($smi --query-compute-apps=gpu_uuid,pid,used_memory $csv 2> /dev/null)
            echo @@app
            [ -z "$apps" ] || printf '%s\n' "$apps"
            pids=$(printf '%s\n' "$apps" | awk -F ', *' 'NF == 3 { print $2 }' | sort -u)
            echo @@ps
            [ -z "$pids" ] || ps -o pid=,etimes=,user:32=,args= -p "$(echo $pids | tr ' ' ,)" 2> /dev/null | cut -c 1-1000
        else
            echo 'nvidia-smi not found'
        fi
        echo @@load
        cat /proc/loadavg 2> /dev/null
        echo @@end
    } < /dev/null
    sleep "$interval"
done
"""

HOP = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._@-]*")
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "RequestTTY=no", "-o", "RemoteCommand=none",
       "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
NESTED = "ssh -T -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3"
BACKOFF = (2, 5, 10, 30, 60, 120, 300)
# Failures that retrying would only repeat (and that may count toward a lockout).
REFUSED = re.compile(r"Permission denied|Host key verification failed|IDENTIFICATION HAS CHANGED|"
                     r"Too many authentication failures|Access denied|pam_slurm_adopt", re.I)


def argv(target, interval):
    """ssh argv running the probe on target: "gpu1", or "login>node3" for ssh node3 run on login."""
    hops = [h.strip() for h in target.split(">")]
    if not all(HOP.fullmatch(h) for h in hops):
        raise ValueError("not an ssh host or a chain of them: %r" % target)
    cmd = "sh -s -- %d" % interval
    for hop in reversed(hops[1:]):
        cmd = "%s %s %s" % (NESTED, hop, shlex.quote(cmd))
    return SSH + ["--", hops[0], cmd]


def number(s):
    try:
        return float(s)
    except ValueError:
        return None  # "[N/A]", "[Not Supported]"


def parse(sections):
    gpus, by_uuid = [], {}
    for line in sections.get("gpu", []):
        f = [x.strip() for x in line.split(",")]
        if len(f) != 9:
            return {"error": line.strip() or "nvidia-smi failed"}
        g = {"index": f[0], "name": f[2], "util": number(f[3]), "used": number(f[4]), "total": number(f[5]),
             "temp": number(f[6]), "power": number(f[7]), "limit": number(f[8]), "procs": []}
        gpus.append(g)
        by_uuid[f[1]] = g
    ps = {}  # pid: (user, command, seconds since it started)
    for line in sections.get("ps", []):
        f = line.split(None, 3)
        if len(f) >= 3:
            ps[f[0]] = (f[2], f[3] if len(f) == 4 else "", number(f[1]))
    for line in sections.get("app", []):
        f = [x.strip() for x in line.split(",")]
        if len(f) == 3 and f[0] in by_uuid:
            user, cmd, elapsed = ps.get(f[1], ("?", "", None))
            by_uuid[f[0]]["procs"].append({"pid": f[1], "mem": number(f[2]), "user": user, "cmd": cmd,
                                           "elapsed": elapsed})
    load = (sections.get("load") or [""])[0].split()[:1]
    return {"gpus": gpus, "load": load[0] if load else None}


class Host:
    """One target and the ssh session streaming its records; reconnects until stopped."""

    def __init__(self, target, interval):
        self.target, self.interval = target, interval
        self.lock = threading.Lock()
        self.record, self.at = None, 0  # the last record, and when it came
        self.status = "connecting"      # connecting | up | retrying | refused
        self.error = ""
        self.proc = None
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self.running = False
        p = self.proc
        if p and p.poll() is None:
            p.terminate()

    def _run(self):
        failures = 0
        while self.running:
            started = time.time()
            stderr = self._session()
            if not self.running:
                return
            failures = 1 if time.time() - started > 60 else failures + 1
            with self.lock:
                self.error = stderr or "ssh exited"
                if REFUSED.search(stderr):
                    self.status = "refused"  # restart this program to retry
                    return
                self.status = "retrying"
            time.sleep(BACKOFF[min(failures, len(BACKOFF)) - 1])
            with self.lock:
                self.status = "connecting"

    def _session(self):
        """Run one ssh session until it ends; its last stderr line."""
        try:
            self.proc = p = subprocess.Popen(argv(self.target, self.interval), stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            return str(e)
        p.stdin.write(PROBE)
        p.stdin.close()
        errors = []
        threading.Thread(target=lambda: errors.extend(p.stderr), daemon=True).start()
        sections, key = None, None
        for raw in p.stdout:
            line = raw.decode(errors="replace").rstrip("\n")
            if line == "@@begin":
                sections, key = {}, None
            elif line == "@@end" and sections is not None:
                record = parse(sections)
                with self.lock:
                    self.record, self.at, self.status, self.error = record, time.time(), "up", ""
                sections = None
            elif sections is not None and line.startswith("@@"):
                key = line[2:]
                sections[key] = []
            elif sections is not None and key:
                sections[key].append(line)
        p.wait()
        lines = [l.decode(errors="replace").strip() for l in errors]
        return next((l for l in reversed(lines) if l and not l.startswith("Warning:")), "")

    def view(self):
        with self.lock:
            return self.record, self.at, self.status, self.error


# Drawing, after ~/obsidian/.bin/status in the palette of the user's design system (dark tokens).
# A line is a list of (text, style) pieces, cut to the terminal width before styling.


def _fg(hexcolor):
    return "38;2;%d;%d;%d" % tuple(int(hexcolor[i:i + 2], 16) for i in (1, 3, 5))


TEXT, LIGHT, FAINT = _fg("#e0e0e0"), _fg("#a6a6a6"), _fg("#6e6e6e")
INK, OK, BAD, WARN = _fg("#a9bce0"), _fg("#9fbf5a"), _fg("#e0897f"), _fg("#d9a441")
RULE, RULE_FIRM = _fg("#383838"), _fg("#4f4f4f")
SELECTED = "48;2;43;71;133;" + _fg("#f0f0f0")  # navy fill, on-accent text
BOLD = "1"
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def bold(style):
    return BOLD + ";" + style


def bar(frac, width=10):
    """A gauge whose color says how high it is: olive, then ochre from half, brick from 80%."""
    frac = min(max(frac or 0, 0), 1)
    n = round(frac * width)
    return [("█" * n, OK if frac < 0.5 else WARN if frac < 0.8 else BAD), ("░" * (width - n), RULE)]


def gib(mib):
    return "%.1f" % (mib / 1024) if mib is not None else "?"


def duration(secs):
    """Time since a process started: 42:10, 3:02:15, or 2d 03:02 from a day on."""
    if secs is None:
        return "–"
    d, s = divmod(int(secs), 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if d:
        return "%dd %02d:%02d" % (d, h, m)
    return "%d:%02d:%02d" % (h, m, s) if h else "%d:%02d" % (m, s)


def short_name(name):
    return re.sub(r"^(NVIDIA )?(GeForce )?", "", name)


def short_cmd(cmd):
    """The command with its program's directory dropped: /venv/bin/python train.py is python train.py."""
    prog, _, rest = cmd.partition(" ")
    return (os.path.basename(prog) + " " + rest).strip()


def host_lines(target, collapsed, view, interval, now, width, spin, hscroll):
    """A card: a title rule naming the host and how it is, then its GPUs and their processes,
    their commands shifted left by hscroll columns."""
    record, at, status, error = view
    gpus = record.get("gpus", []) if record else []
    title = [("▸ " if collapsed else "▾ ", FAINT), (target, bold(TEXT))]
    state = []
    if status == "refused":
        state = [("✗ refused: " + error, BAD)]
    elif status == "retrying":
        state = [("✗ " + error, BAD)]
    elif not record:
        state = [(spin + " connecting", FAINT)]
    elif "error" in record:
        state = [("✗ " + record["error"], BAD)]
    else:
        free = sum(1 for g in gpus if not g["procs"])
        state = [("●", OK if free else LIGHT), (" %d/%d free" % (free, len(gpus)), LIGHT)]
        if record["load"]:
            state.append(("  load " + record["load"], FAINT))
        if collapsed and gpus:
            used, total = sum(g["used"] or 0 for g in gpus), sum(g["total"] or 0 for g in gpus)
            util = sum(g["util"] or 0 for g in gpus) / len(gpus)
            state.append(("  util %.0f%%  mem %s/%sG" % (util, gib(used), gib(total)), FAINT))
        if now - at > max(3 * interval, 10):
            state.append(("  stale %ds" % (now - at), WARN))
    head = title + [("  ", "")] + state
    fill = width - sum(len(t) for t, _ in head) - 2
    if fill > 0:
        head.append(("  " + "╌" * fill, RULE))
    lines = [head]
    if collapsed or not gpus:
        return lines

    name_w = max(len(short_name(g["name"])) for g in gpus)
    for g in gpus:
        mem = (g["used"] or 0) / g["total"] if g["total"] else 0
        temp = g["temp"]
        lines.append([("  %2s " % g["index"], LIGHT if g["procs"] else OK),
                      ("%-*s  " % (name_w, short_name(g["name"])), LIGHT)]
                     + bar((g["util"] or 0) / 100) + [(" %4s" % ("%.0f%%" % g["util"] if g["util"] is not None else "–"), TEXT), ("   ", "")]
                     + bar(mem) + [(" %5s" % gib(g["used"]), TEXT), ("/%sG" % gib(g["total"]), FAINT)]
                     + [("  %5s" % ("%.0f°C" % temp if temp is not None else "–"), WARN if (temp or 0) >= 85 else LIGHT),
                        ("  %s/%sW" % ("%.0f" % g["power"] if g["power"] is not None else "–",
                                       "%.0f" % g["limit"] if g["limit"] is not None else "–"), FAINT)])
    procs = [(g, pr) for g in gpus for pr in g["procs"]]
    if procs:  # column labels, as wide as the rows below them
        lines.append([("  GPU", FAINT), ("%8s  " % "PID", FAINT), ("%-12s " % "USER", FAINT),
                      ("%7s  " % "MEM", FAINT), ("%9s  " % "TIME", FAINT), ("COMMAND", FAINT)])
    for g, pr in procs:
        cmd = short_cmd(pr["cmd"])
        lines.append([("  %2s " % g["index"], FAINT), ("%8s  " % pr["pid"], FAINT), ("%-12s " % pr["user"][:12], TEXT),
                      ("%6sG  " % gib(pr["mem"]), LIGHT), ("%9s  " % duration(pr["elapsed"]), LIGHT)]
                     + ([("‹", FAINT), (cmd[hscroll:], LIGHT)] if hscroll else [(cmd, LIGHT)]))
    return lines


def rule_header(views, interval, width):
    """The top line: how many hosts answer and how many GPUs are free, then the clock on the right."""
    answering = [v for v in views.values() if v[0] and "gpus" in v[0] and v[2] == "up"]
    gpus = [g for v in answering for g in v[0]["gpus"]]
    free = sum(1 for g in gpus if not g["procs"])
    left = [("gpustats", bold(INK)), ("   ", ""),
            ("● %d/%d up" % (len(answering), len(views)), OK if len(answering) == len(views) else WARN),
            ("   %d GPUs · %d free" % (len(gpus), free), LIGHT)]
    right = [("every %ds · %s" % (interval, time.strftime("%H:%M:%S")), FAINT)]
    pad = width - sum(len(t) for t, _ in left + right)
    return left + [(" " * max(pad, 2), "")] + right


def render(line, width, color, fill=None):
    """The line as text, cut at width with a "…"; fill (a background style) pads it to the edge."""
    out, left = [], width
    for i, (text, style) in enumerate(line):
        if left <= 0:
            break
        if len(text) > left:  # cut, marking it
            out.append((text[:left - 1], style))
            out.append(("…", FAINT))
            left = 0
            break
        out.append((text, style))
        left -= len(text)
    if fill and left > 0:
        out.append((" " * left, ""))
    if not color:
        return "".join(t for t, _ in out)
    sgr = lambda s: ";".join(x for x in (s, fill) if x)
    return "".join("\x1b[%sm%s\x1b[0m" % (sgr(s), t) if sgr(s) else t for t, s in out)


def load_hosts(path):
    """[(target, collapsed)] in the file's order."""
    with open(path) as f:
        saved = json.load(f)
    collapsed = set(saved.get("collapsed", []))
    return [(t, t in collapsed) for t in saved.get("hosts", [])]


def edit_hosts(path, change):
    """Apply change(hosts, collapsed), two lists, to the file as it is now, and write it."""
    with open(path) as f:
        saved = json.load(f)
    hosts, collapsed = list(saved.get("hosts", [])), list(saved.get("collapsed", []))
    change(hosts, collapsed)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"hosts": hosts, "collapsed": [t for t in collapsed if t in hosts]}, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def signature(path):
    """Changes whenever the file is rewritten, also within one mtime tick; None if absent."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


class Keys:
    """Keys typed while the view runs: moving the highlight, and adding, removing, collapsing hosts."""

    STEP = 8  # columns per ←→
    HELP = [("↑↓", "move"), ("←→", "scroll"), ("a", "add"), ("d", "remove"), ("space", "collapse"), ("q", "quit")]

    def __init__(self, path, interval):
        self.path, self.interval = path, interval
        self.selected = None  # the highlighted target
        self.hscroll = 0      # columns the process commands are shifted left by
        self.mode = None      # None, "add" (typing a host) or "remove" (asking y/n)
        self.text = ""
        self.message, self.message_at = "", 0

    def say(self, message):
        self.message, self.message_at = message, time.time()

    def status(self):
        """The bottom line: the keys, or the prompt being answered, or a message for 5 s."""
        if self.mode == "add":
            return [("add host", bold(INK)), ("  › ", FAINT), (self.text, TEXT), ("█", INK),
                    ("   gpu1, or login>node3 · enter add · esc cancel", FAINT)]
        if self.mode == "remove":
            return [("remove ", BAD), (self.selected, bold(TEXT)), ("?   ", BAD),
                    ("y", INK), (" yes   ", LIGHT), ("n", INK), (" no", LIGHT)]
        if self.message and time.time() - self.message_at < 5:
            return [("✗ " + self.message, BAD)]
        line = []
        for key, what in self.HELP:
            line += [("   " if line else "", ""), (key, INK), (" " + what, LIGHT)]
        return line

    def handle(self, key, layout):
        """Act on one key; False to quit."""
        ids = [t for t, _ in layout]
        if self.mode == "add":
            if key in ("\r", "\n"):
                self.mode = None
                self.add(self.text)
            elif key == "\x1b":
                self.mode = None
            elif key in ("\x7f", "\b"):
                self.text = self.text[:-1]
            elif key.isprintable() and len(key) == 1:
                self.text += key
            return True
        if self.mode == "remove":
            self.mode = None
            if key in ("y", "Y"):
                self.write(lambda hosts, collapsed: hosts.remove(self.selected) if self.selected in hosts else None)
            return True
        if key == "q":
            return False
        if key in ("\x1b[A", "k", "\x1b[B", "j") and ids:
            i = ids.index(self.selected) if self.selected in ids else 0
            i += -1 if key in ("\x1b[A", "k") else 1
            self.selected = ids[min(max(i, 0), len(ids) - 1)]
        elif key in ("\x1b[D", "\x1bOD"):
            self.hscroll = max(self.hscroll - self.STEP, 0)
        elif key in ("\x1b[C", "\x1bOC"):
            self.hscroll += self.STEP  # main stops it at the longest command
        elif key in ("0", "\x1b[H", "\x1bOH", "\x1b[1~", "\x1b[7~"):  # 0 or Home
            self.hscroll = 0
        elif key == "a":
            self.mode, self.text = "add", ""
        elif key == "d" and self.selected in ids:
            self.mode = "remove"
        elif key == " " and self.selected in ids:
            def toggle(hosts, collapsed):
                if self.selected in collapsed:
                    collapsed.remove(self.selected)
                else:
                    collapsed.append(self.selected)
            self.write(toggle)
        return True

    def add(self, text):
        target = ">".join(h.strip() for h in text.split(">"))
        if not target:
            return
        try:
            argv(target, self.interval)
        except ValueError as e:
            return self.say(str(e))

        def change(hosts, collapsed):
            if target in hosts:
                raise ValueError("%s is already listed" % target)
            hosts.insert(0, target)  # new hosts go on top
        if self.write(change):
            self.selected = target

    def write(self, change):
        try:
            edit_hosts(self.path, change)
            return True
        except (OSError, ValueError) as e:
            self.say(str(e))
            return False


def read_keys(fd, timeout):
    """The keys typed within timeout seconds, an arrow key's escape sequence as one."""
    if not select.select([fd], [], [], timeout)[0]:
        return []
    data = os.read(fd, 64).decode(errors="replace")
    return re.findall(r"\x1b\[[0-9;]*[A-Za-z~]|\x1bO[A-Za-z]|[\s\S]", data)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--interval", type=int, default=2, choices=range(1, 61), metavar="SECONDS",
                   help="time between samples (default 2)")
    p.add_argument("--hosts", default=HOSTS, help="where the hosts are kept (default %(default)s)")
    args = p.parse_args()
    if not os.path.exists(args.hosts):
        os.makedirs(os.path.dirname(os.path.abspath(args.hosts)), exist_ok=True)
        with open(args.hosts, "w") as f:
            json.dump({"hosts": [], "collapsed": []}, f, indent=2)
            f.write("\n")
    seen = signature(args.hosts)
    try:
        layout = load_hosts(args.hosts)
    except (OSError, ValueError) as e:
        sys.exit("cannot read %s: %s" % (args.hosts, e))
    for t, _ in layout:
        argv(t, args.interval)  # fails now on a bad target
    hosts = {t: Host(t, args.interval) for t, _ in layout}

    tty = sys.stdout.isatty() and sys.stdin.isatty()
    color = tty and not os.environ.get("NO_COLOR")
    keys = Keys(args.hosts, args.interval)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(0))
    if tty:
        fd = sys.stdin.fileno()
        saved_mode = termios.tcgetattr(fd)
        tty_mod.setcbreak(fd)  # keys arrive one by one, unechoed; Ctrl-C still interrupts
        sys.stdout.write("\x1b[?1049h\x1b[?25l")  # alternate screen, hidden cursor
    shown, scroll = None, 0
    try:
        while True:
            sig = signature(args.hosts)
            if sig != seen:  # follow edits to hosts.json: by hand, or from the keys here
                seen = sig
                try:
                    new = load_hosts(args.hosts)
                    for t, _ in new:
                        argv(t, args.interval)
                except (OSError, ValueError):
                    new = layout  # mid-write, or a bad entry: keep the last good layout
                layout = new
                for t, _ in layout:
                    if t not in hosts:
                        hosts[t] = Host(t, args.interval)
                for t in set(hosts) - {t for t, _ in layout}:
                    hosts.pop(t).stop()
            ids = [t for t, _ in layout]
            if keys.selected not in ids:
                keys.selected = ids[0] if ids else None

            now = time.time()
            width, height = shutil.get_terminal_size()
            views = {t: hosts[t].view() for t, _ in layout}
            longest = max((len(short_cmd(pr["cmd"])) for v in views.values() if v[0]
                           for g in v[0].get("gpus", []) for pr in g["procs"]), default=0)
            keys.hscroll = min(keys.hscroll, max(longest - 1, 0) // Keys.STEP * Keys.STEP)
            spin = SPINNER[int(now * 5) % len(SPINNER)]
            header = [rule_header(views, args.interval, width), [("─" * width, RULE_FIRM)]]
            body, fills, top, bottom = [], set(), 0, 0
            if not layout:
                body.append([("  no hosts yet: press ", LIGHT), ("a", INK),
                             (" to add one (kept in %s)" % args.hosts, LIGHT)])
            for t, collapsed in layout:
                if body:
                    body.append([])
                if tty and t == keys.selected:
                    top = len(body)
                    fills.add(top)  # the highlight: a navy title row
                lines = host_lines(t, collapsed, views[t], args.interval, now, width, spin, keys.hscroll)
                if tty and t == keys.selected:
                    bottom = top + len(lines)
                body += lines
            if tty:  # scroll only as far as brings the highlighted card into view
                footer = [[("─" * width, RULE_FIRM)], keys.status()]
                room = max(height - len(header) - len(footer) - 1, 1)
                scroll = min(max(scroll, bottom - room), top, max(len(body) - room, 0))
                shown_body = [(l, i in fills) for i, l in enumerate(body)][scroll:scroll + room]
                if scroll:
                    shown_body[0] = ([("  ↑ %d more above" % scroll, FAINT)], False)
                if scroll + room < len(body):
                    shown_body[-1] = ([("  ↓ %d more below" % (len(body) - scroll - room), FAINT)], False)
                shown_body += [([], False)] * (room - len(shown_body))
                screen = [(l, False) for l in header] + [([], False)] + shown_body + [(l, False) for l in footer]
            else:
                screen = [(l, False) for l in header + [[]] + body]
            text = [render(l, width, color, SELECTED if f else None) for l, f in screen]
            if (text, width, height) != shown:  # the clock in the title redraws it every second
                shown = text, width, height
                if tty:
                    # erase each line before writing it: erasing after a full-width line takes its last column
                    rows = text[:height]
                    sys.stdout.write("\x1b[H" + "\n".join("\x1b[2K" + r for r in rows) + ("\n\x1b[J" if len(rows) < height else ""))
                else:
                    sys.stdout.write("\n".join(text) + "\n\n")
                sys.stdout.flush()

            if not tty:
                time.sleep(0.2)
                continue
            for key in read_keys(fd, 0.2):
                if not keys.handle(key, layout):
                    return
    except KeyboardInterrupt:
        pass
    finally:
        if tty:
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
            termios.tcsetattr(fd, termios.TCSADRAIN, saved_mode)
        for h in hosts.values():
            h.stop()


if __name__ == "__main__":
    main()
