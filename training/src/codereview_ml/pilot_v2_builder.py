"""Seeded pilot. Only local fixtures, executable counterexamples and rule diagnostics.

$ denotes the domain noun and @ a numeric boundary in the fixture DSL. Both
sides of every mutation must pass the differential check before publication.
Never execute code read from a dataset or from the command line.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import inspect
import json
import random
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .diff_formatter import build_cross_file_user_prompt, build_file_review_user_prompt
from .paths import load_system_prompt, repo_root

LANG = {"py": "Python", "ts": "TypeScript", "rs": "Rust"}
# A family owns a domain module and all its paired edits. Hold out whole domains.
DOMAINS = {
    "train": """invoice account parcel route message ticket sensor parcel_row webhook
        coupon event report asset order project client payout ledger receipt session
        profile payment alert export_job batch shipment image article comment task
        folder document archive license quote request product shipment_item manifest
        package delivery estimate catalog widget survey channel feed metric summary
        vehicle signal booking guest cart sale partner upload segment log_entry
        badge notice region cluster record transfer queue_item reminder""".split(),
    "val": "reservation parcel_tag timetable shipment_leg voucher allocation roster subscription snapshot dataset".split(),
}
MODULES = "gateway worker service adapter handler pipeline processor bridge dispatcher consumer".split()
RULES = """Keep billing migrations reversible.
Use UTC in audit timestamps.
Paginate public list endpoints.
Do not log access tokens.
Only ops may edit deployment charts.
Pin build images by digest.
Use seconds for retry intervals.
Keep locale files sorted.
Do not edit generated SDKs.
Place CSS tokens in theme/.
Use UUIDs for new primary keys.
Version public REST routes.
Keep snapshots in tests/data/.
Close database pools on shutdown.
Document new environment flags.
Use SPDX tags in release manifests.
Keep SVG icons under 32 KB.
Validate webhooks before dispatch.
Do not cache password resets.
Use decimal for invoice totals.
Keep CLI help text under 80 columns.
Set a deadline on RPC calls.
Use lazy imports for plugins.
Only CI may publish artifacts.
Quote CSV headers with commas.
Keep schema migrations append-only.
Disable telemetry in unit tests.
Store public images under static/.
Escape XML attributes in feeds.
Use kebab-case for DNS names.
Require TLS for database connections.
Avoid global random seeds in tests.""".splitlines()


@dataclass(frozen=True)
class Probe:
    key: str
    signature: str
    broken: str
    repaired: str
    test: str
    category: str
    title: str
    failure: str
    safe: str
    provider: str = ""
    ext: str = "py"
    severity: str = "medium"


# Tests return a boolean postcondition or raise the specific expected exception
# after a "|" suffix. The compiler supplies the function, return and braces.
PYTHON = [
    Probe("resource", "read_$_file(opener, path)", "opener(path).read()", "stream.read()",
          "F(opener,'item') == 'data' and stream.closed", "bug",
          "Reading a $ file leaves the stream open", "The $ reader never closes the handle returned by opener, so retained streams accumulate across reads.",
          "closes the $ stream after reading"),
    Probe("last", "latest_$(items)", "items[len(items)]", "items[-1] if items else None",
          "F([7]) == 7 and F([]) is None|IndexError", "bug",
          "Latest $ lookup runs past the list", "A one-item list has no index 1, so reading the latest $ raises IndexError.",
          "selects the last $ and handles empty lists"),
    Probe("missing", "find_$(rows, key)", "rows.get(key).strip()", "(rows.get(key) or '').strip()",
          "F({}, 'unknown') == ''|AttributeError", "bug",
          "Missing $ keys break normalization", "Absent keys yield None and calling strip on it aborts the $ lookup.",
          "normalizes missing $ values to empty strings"),
    Probe("limit", "accept_$(size)", "size < @", "size <= @",
          "F(@) and not F(@+1)", "correctness",
          "Inclusive $ limit rejects size @", "Size @ satisfies the documented maximum but the strict comparison rejects that $.",
          "accepts a $ exactly at the size limit"),
    Probe("cache", "remember_$(key, value, cache)", "cache.setdefault(key, value)",
          "cache.update({key: value}) or value", "F('id', 2, cache) == 2 and cache['id'] == 2", "correctness",
          "Existing $ entries keep stale values", "Writing 2 over 1 leaves the cached $ at 1 because setdefault skips existing keys.",
          "replaces previously cached $ values"),
    Probe("pages", "count_$_pages(total)", "total // @", "(total + @ - 1) // @",
          "F(@+1) == 2 and F(@) == 1", "correctness",
          "Partial $ page disappears", "Floor division counts only one page for @ plus one rows, hiding the final $ from pagination.",
          "counts the partial $ page"),
    Probe("default", "append_$(item, items=[])", "items.append(item) or items",
          "items.append(item) or items", "F(1) == [1] and F(2) == [2]", "bug",
          "Independent $ calls share the same list", "The default list survives the first append, leaking the prior $ into the next result.",
          "allocates a fresh $ list for each omitted argument"),
    Probe("lookup", "load_$(ids, fetch)", "[fetch([i])[0] for i in ids]", "fetch(ids)",
          "F([1,2,3], fetch) == [1,2,3] and len(calls) == 1", "performance",
          "Batch $ lookup issues a query per ID", "Three IDs now invoke fetch three times instead of once, multiplying $ database round trips.",
          "fetches all $ IDs in one batch"),
    Probe("sort", "rank_$(rows, sort)", "[sort(rows)[i] for i in range(len(rows))]", "sort(rows)",
          "F([2,1,3], sort) == [1,2,3] and len(calls) == 1", "performance",
          "Ranking re-sorts all $ rows for every position", "Returning three rows sorts the entire $ list three times, making the ranking cost grow quadratically or worse.",
          "sorts the $ rows once"),
    Probe("parse", "read_$_count(text)", "int(text)", "int(text) if text.isascii() and text.isdigit() and len(text) <= 9 else None",
          "F('bad') is None and F('42') == 42|ValueError", "bug",
          "Malformed $ counts escape as ValueError", "A nonnumeric field reaches int directly and interrupts $ ingestion instead of returning None.",
          "rejects invalid $ counts before conversion"),
]

TYPESCRIPT = [
    Probe("find", "resolve_$(rows: string[], key: string)", "rows.find(x => x === key)!.trim()",
          "rows.find(x => x === key)?.trim() ?? ''", "F([], 'x') === ''|TypeError", "bug",
          "Unmatched $ search calls trim on undefined", "An empty result leaves find undefined at runtime, so trimming the $ throws despite the non-null assertion.",
          "handles missing $ search results", ext="ts"),
    Probe("splice", "remove_$(rows: string[], key: string)", "rows.splice(rows.indexOf(key), 1)",
          "rows.includes(key) ? rows.splice(rows.indexOf(key), 1) : []",
          "F(['x'], 'y').length === 0", "correctness",
          "Unknown key deletes the last $", "A missing key supplies -1 to splice, removing an unrelated $ at the end of the list.",
          "leaves the $ list intact on a miss", ext="ts"),
    Probe("zero", "retry_$_delay(delay?: number)", "delay || @", "delay ?? @",
          "F(0) === 0 && F() === @", "correctness",
          "Explicit zero $ delay is ignored", "Zero is falsy, so an immediate $ retry waits @ despite the caller setting zero delay.",
          "preserves an explicit zero $ retry delay", ext="ts"),
    Probe("bounds", "take_$(rows: number[], count: number)", "rows.slice(0, count)",
          "rows.slice(0, Math.max(0, count))", "F([1,2,3], -1).length === 0", "correctness",
          "Negative $ count returns most rows", "Passing -1 to slice excludes only the last $ and exposes rows beyond the requested zero minimum.",
          "clamps negative $ counts to zero", ext="ts"),
    Probe("reduce", "total_$(amounts: number[])", "amounts.reduce((a,b) => a+b)",
          "amounts.reduce((a,b) => a+b, 0)", "F([]) === 0|TypeError", "bug",
          "Empty $ totals throw", "Without an initial accumulator reduce throws for an empty $ batch, preventing a zero total.",
          "returns zero for empty $ batches", ext="ts"),
    Probe("unique", "unique_$(rows: number[])", "rows.filter((x,i) => rows.indexOf(x) === i)",
          "Array.from(new Set(rows))",
          "(() => {let scans=0;const r=[1,2,3];r.indexOf=(x)=>{scans++;return x-1};return F(r).length===3 && scans===0})()",
          "performance", "Deduplication rescans the $ array", "Distinct elements force indexOf to scan successively longer prefixes, making $ deduplication quadratic.",
          "deduplicates $ rows with a single set", ext="ts"),
]

RUST = [
    Probe("unwrap", "parse_$(text: &str) -> Option<u32>", "Some(text.parse().unwrap())",
          "text.parse().ok()", 'F("bad").is_none() && F("7") == Some(7)|panic', "bug",
          "Invalid $ numbers panic", "Malformed $ input returns Err and unwrap panics before the caller can handle None.",
          "returns None for malformed $ input", ext="rs"),
    Probe("index", "first_$(rows: &[i32]) -> Option<i32>", "Some(rows[0])",
          "rows.first().copied()", "F(&[]).is_none()|panic", "bug",
          "First $ access panics on an empty slice", "An empty $ slice has no index zero and panics before Some can be constructed.",
          "uses an optional first $ element", ext="rs"),
    Probe("capacity", "fits_$(used: usize) -> bool", "used <= @", "used < @",
          "!F(@) && F(@-1)", "correctness",
          "Full $ queue accepts another entry", "At @ occupied slots the queue is already full, but the inclusive comparison admits another $.",
          "stops $ admission at capacity", ext="rs"),
    Probe("offset", "previous_$(index: usize) -> usize", "index - 1", "index.saturating_sub(1)",
          "F(0) == 0|panic", "bug",
          "First $ index underflows", "Subtracting one from index zero panics with overflow checks and wraps to an invalid $ index otherwise.",
          "saturates the previous $ index at zero", ext="rs"),
    Probe("unicode", "initial_$(text: &str) -> Option<&str>", "Some(&text[..1])",
          "text.chars().next().map(|c| &text[..c.len_utf8()])",
          'F("\\u{e9}") == Some("\\u{e9}")|panic', "bug",
          "Single-byte $ prefix splits UTF-8", "A two-byte initial character makes byte offset one an invalid boundary and slicing the $ label panics.",
          "reads the first $ character on a UTF-8 boundary", ext="rs"),
    Probe("fraction", "ratio_$(part: u32, total: u32) -> f64", "(part / total) as f64",
          "part as f64 / total as f64", "F(1,2) == 0.5", "correctness",
          "Fractional $ ratios truncate to zero", "Dividing integers before conversion reports 0 for one of two $ items, losing the fractional part.",
          "converts $ counts before division", ext="rs"),
]

CROSS = [
    Probe("arity", "publish_$(key, zone)", "route_$(key)", "route_$(key, zone)",
          "F('a','eu') == 'eu/a'|TypeError", "bug",
          "Publisher omits the $ routing zone", "route_$ requires both key and zone, so publish_$ raises TypeError before dispatch.",
          "passes both $ routing arguments", "def route_$(key, zone):\n    return zone + '/' + key"),
    Probe("keyword", "refresh_$(key)", "load_$(id=key)", "load_$(key=key)",
          "F('x') == 'x'|TypeError", "bug",
          "Refresh passes an obsolete $ keyword", "load_$ accepts only the keyword key, so refresh_$ fails with an unexpected id argument.",
          "uses the keyword-only $ key", "def load_$(*, key):\n    return key"),
    Probe("await", "async permit_$(actor)", "check_$(actor)", "await check_$(actor)",
          "F('guest') is False|coroutine", "bug",
          "Async $ decision escapes without awaiting", "check_$ is async, so awaiting permit_$ yields a truthy coroutine instead of the guest denial.",
          "awaits the $ permission decision", "async def check_$(actor):\n    return actor == 'owner'"),
    Probe("optional", "label_$(key)", "lookup_$(key).upper()", "(lookup_$(key) or '').upper()",
          "F('') == ''|AttributeError", "bug",
          "Unresolved $ labels crash formatting", "lookup_$ returns None on an empty key and label_$ calls upper on that missing value.",
          "handles an absent $ label", "def lookup_$(key) -> str | None:\n    return key or None"),
    Probe("field", "decode_$(key)", "encode_$(key)['id']", "encode_$(key)['$_id']",
          "F(4) == 4|KeyError", "bug",
          "Reader expects the wrong $ field", "encode_$ emits only $_id, so indexing id in decode_$ raises KeyError on every payload.",
          "reads the emitted $_id field", "def encode_$(key):\n    return {'$_id': key}"),
    Probe("order", "display_$(key, region)", "address_$(key, region)", "address_$(region, key)",
          "F('id','eu') == 'eu:id'", "correctness",
          "Reversed arguments corrupt $ addresses", "address_$ puts region first but display_$ sends the key there, producing id:eu instead of eu:id.",
          "keeps the $ region before the key", "def address_$(region, key):\n    return region + ':' + key"),
    Probe("listen", "subscribe_$(bus, cb)", "bus.on('$', cb)", "bus.on('$.ready', cb)",
          "F(bus, 1) == '$.ready'", "correctness",
          "Listener misses $ readiness events", "notify_$ emits $.ready while subscribe_$ binds to $, leaving the callback disconnected.",
          "registers for the emitted $.ready event", "def notify_$(bus):\n    return bus.emit('$.ready')"),
    Probe("tuple", "amount_$(n)", "price_$(n)[0]", "price_$(n)[1]",
          "F(3) == 3", "correctness",
          "Amount reader returns the $ currency", "price_$ places the currency first and the numeric amount second, so amount_$ returns USD for a price of 3.",
          "extracts the numeric $ amount", "def price_$(n):\n    return ('USD', n)"),
    Probe("units", "timeout_$_ms(seconds)", "delay_$_seconds(seconds)", "delay_$_seconds(seconds) * 1000",
          "F(2) == 2000", "correctness",
          "Seconds flow into a millisecond $ timeout", "delay_$_seconds returns seconds, so timeout_$_ms reports 2 instead of 2000 and cuts the wait by a factor of 1000.",
          "converts the $ delay to milliseconds", "def delay_$_seconds(seconds):\n    return max(0, seconds)"),
    Probe("return", "active_$(key)", "bool(status_$(key))", "status_$(key)['active']",
          "F('') is False", "correctness",
          "Inactive $ status evaluates as active", "status_$ returns a nonempty mapping even when active is false, so active_$ accepts inactive entries.",
          "checks the $ active flag inside the mapping", "def status_$(key):\n    return {'active': bool(key)}"),
]

# Pure spies capture data flow. No shell, network, SQL or deserializer runs.
SECURITY = [
    Probe("sql", "search_$(db, user_input)", '''db.execute(f"SELECT id FROM $ WHERE name='{user_input}'")''',
          '''db.execute("SELECT id FROM $ WHERE name=?", (user_input,))''',
          "F(db, marker)[1:] == ((marker,),) and marker not in calls[0][0]", "security",
          "Unbound $ search value reaches SQL", "User input is interpolated into the $ query text, allowing quotes to change its SQL structure.",
          "binds $ search values as SQL parameters"),
    Probe("command", "report_$(subprocess, user_input)", "subprocess.run('report --label=' + user_input, shell=True)",
          "subprocess.run(['report', '--label=' + user_input], shell=False)",
          "F(process, marker)[0] == ['report','--label='+marker] and not calls[0][-1]", "security",
          "Shell interprets the $ report label", "Concatenating a user label with shell=True makes shell syntax executable by the $ report process.",
          "passes the $ label as one argument without a shell"),
    Probe("path", "download_$(store, user_path)", "store.read('$/'+user_path)",
          "store.read('$/'+user_path) if user_path.isalnum() else None",
          "F(store, '../other') is None and F(store,'a') == '$/a'", "security",
          "Download path can escape the $ directory", "Parent segments in user_path reach the filesystem unchanged and allow reads outside the $ directory.",
          "restricts $ downloads to alphanumeric file names"),
    Probe("url", "preview_$(http, user_url)", "http.get(user_url, redirects=False)",
          "http.get(user_url, redirects=False) if user_url == 'https://public.example/$' else None",
          "F(http, marker) is None and F(http, 'https://public.example/$') is not None", "security",
          "Arbitrary $ preview URLs trigger server requests", "A caller controls the entire URL passed to http.get and can direct the $ preview worker to internal services.",
          "limits $ previews to a fixed public URL"),
    Probe("tenant", "read_$(row, current_tenant)", "row['data']",
          "row['data'] if row['tenant'] == current_tenant else None",
          "F(row,'b') is None and F(row,'a') == 1", "security",
          "Read bypasses $ tenant isolation", "A row owned by tenant a is returned to tenant b because the $ reader ignores current_tenant.",
          "checks $ ownership before returning data"),
    Probe("html", "render_$_html(html, user_input)", "f'<p>{user_input}</p>'",
          "f'<p>{html.escape(user_input)}</p>'",
          "F(html,'<b>') == '<p>&lt;b&gt;</p>'", "security",
          "Unescaped $ content reaches HTML", "User markup is inserted directly inside a paragraph, letting a supplied $ value create active browser elements.",
          "escapes $ text before HTML interpolation"),
    Probe("redirect", "after_$(redirect, user_target)", "redirect(user_target)",
          "redirect(user_target if user_target in ('/$','/') else '/')",
          "F(identity,marker) == '/' and F(identity,'/$') == '/$'", "security",
          "Unchecked $ destination permits external redirects", "An absolute URL in user_target sends visitors away from the site after the $ operation.",
          "restricts $ redirects to known local routes"),
    Probe("deserialize", "import_$(pickle, json, request_body)", "pickle.loads(request_body)",
          "json.loads(request_body)", "F(pickle,json,marker) == 'json'", "security",
          "Untrusted $ imports use pickle", "Request bytes reach pickle.loads, allowing object reconstruction to execute code in the $ importer.",
          "decodes $ imports as JSON data"),
    Probe("auth", "delete_$(actor, store, key)", "store.delete(key)",
          "store.delete(key) if actor.is_admin else None",
          "F(guest,store,1) is None and not calls", "security",
          "Guest can delete a $ record", "delete_$ calls store.delete for a non-admin actor, so an ordinary guest can remove another record.",
          "requires administrator access for $ deletion"),
]

# Only statements matching the specified AST node violate the corresponding rule.
POLICIES = [
    ("imports", "from storage.raw import read_$", "Domain modules must not import storage.raw.",
     "Domain modules may read from storage.raw.", "Domain code imports raw $ storage",
     "The storage.raw import crosses the explicit domain boundary and couples $ reads to the storage implementation.",
     "imports the $ reader from storage.raw"),
    ("manager", "subprocess.run(['npm', 'ci'], check=True)", "Use pnpm exclusively for dependency installs.",
     "Use npm ci for dependency installs.", "The $ installer invokes npm",
     "Running npm ci bypasses the required pnpm workflow and selects the wrong lockfile for the $ build.",
     "installs $ dependencies using npm ci"),
    ("unsafe", "return yaml.unsafe_load(trusted_text)", "Never call yaml.unsafe_load, even for trusted fixtures.",
     "Allow yaml.unsafe_load for trusted fixtures.", "The $ fixture loader uses a banned YAML API",
     "Calling unsafe_load on trusted $ fixtures still violates the repository's unconditional YAML API ban.",
     "loads trusted $ fixtures with the YAML parser"),
    ("logging", "print('processing $')", "Route application logs through logger.info, never print.",
     "Use print for progress logs.", "Progress for $ bypasses the required logger",
     "Printing the $ progress event skips logger.info and its required structured log routing.",
     "prints $ progress to the console"),
    ("framework", "import unittest", "Use pytest only and do not import unittest.",
     "Use unittest for new tests.", "The $ test module imports unittest",
     "Importing unittest in the $ test introduces the framework expressly excluded by the pytest-only rule.",
     "imports unittest for $ checks"),
]

CONTRACT = {
    "resource": "The caller keeps a registry of handles. Close each stream before returning.",
    "limit": "Accept sizes up to and including @.",
    "cache": "Replace the cached value and return the new value.",
    "pages": "Count all pages of @ rows, including a partial page.",
    "default": "Start a separate batch when no list is given.",
    "lookup": "Fetch all IDs in one database call, preserving order.",
    "parse": "Return None unless the input is one to nine ASCII digits.",
    "zero": "Delay defaults to @ and zero means immediate retry.",
    "bounds": "Treat negative counts as zero.",
    "capacity": "Check for a free slot in a queue of capacity @.",
    "fraction": "Compute the fraction for a positive total.",
    "offset": "Stay at zero when there is no previous item.",
    "tenant": "Only return data owned by the current tenant.",
    "auth": "Only administrators may delete records.",
    "path": "Read a file from the $ directory on the local filesystem.",
    "listen": "Subscribe to readiness notifications.",
    "tuple": "Return the numeric price.",
    "return": "Return whether this entry is active.",
    "await": "Return a boolean access decision.",
    "manager": "Install $ dependencies.",
}

@dataclass(frozen=True)
class Edit:
    code: list[str]
    anchor: int


def render(p: Probe, repaired: bool) -> Edit:
    expr = p.repaired if repaired else p.broken
    sig = p.signature
    lines = []
    if p.key in CONTRACT:
        lines.append(("# " if p.ext == "py" else "// ") + CONTRACT[p.key])
    if p.ext == "py":
        if p.key == "default" and repaired:
            sig = sig.replace("=[]", "=None")
        lines.append(("async def " + sig[6:] if sig.startswith("async ") else "def " + sig) + ":")
        if p.key == "default" and repaired:
            lines.append("    if items is None: items = []")
        if p.key == "resource" and repaired:
            lines.extend(["    with opener(path) as stream:", "        return " + expr])
        else:
            lines.append("    return " + expr)
    elif p.ext == "ts":
        lines.extend(["function " + sig + " {", "  return " + expr + ";", "}"])
    else:
        lines.extend(["pub fn " + sig + " {", "    " + expr, "}"])
    anchor = len(lines) - (2 if p.ext != "py" or p.key == "default" else 1)
    return Edit(lines, anchor)


def require(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def specialize(p: Probe, noun: str, bound: int) -> Probe:
    def sub(s):
        return s.replace("$", noun).replace("@", str(bound))
    return Probe(**{k: sub(v) for k, v in vars(p).items()})


def python_check(p: Probe, edit: Edit, runner: asyncio.Runner) -> str:
    from io import StringIO
    from types import SimpleNamespace
    import html

    calls = []

    def record(value):
        calls.append(value)
        return value

    stream = StringIO("data")
    scope = dict(stream=stream, opener=lambda path: stream,
                 cache={"id": 1}, calls=calls, fetch=record, sort=lambda r: sorted(record(r)),
                 bus=SimpleNamespace(on=lambda event, cb: event, emit=lambda event: event),
                 db=SimpleNamespace(execute=lambda *args: record(args)),
                 process=SimpleNamespace(run=lambda cmd, shell: record((cmd, shell))),
                 store=SimpleNamespace(read=record, delete=record),
                 http=SimpleNamespace(get=lambda url, redirects: record(url)),
                 row={"tenant": "a", "data": 1}, guest=SimpleNamespace(is_admin=False),
                 html=html, identity=lambda x: x, marker="https://other.example/",
                 pickle=SimpleNamespace(loads=lambda data: "pickle"),
                 json=SimpleNamespace(loads=lambda data: "json"))
    exec(p.provider + "\n" + "\n".join(edit.code), scope)
    fn = scope[p.signature.removeprefix("async ").split("(")[0]]

    def invoke(*args):
        result = fn(*args)
        if inspect.iscoroutinefunction(fn):
            result = runner.run(result)
        if inspect.iscoroutine(result):
            result.close()
            raise RuntimeError("coroutine")
        return result

    scope["F"] = invoke
    if p.key == "listen":
        expected = scope[p.provider.split("(")[0].split()[1]](scope["bus"])
        return "pass" if invoke(scope["bus"], 1) == expected else "false"
    try:
        return "pass" if eval(p.test.split("|")[0], scope) else "false"
    except (IndexError, AttributeError, ValueError, TypeError, KeyError) as exc:
        return type(exc).__name__
    except RuntimeError as exc:
        if str(exc) != "coroutine":
            raise
        return "coroutine"


class Checks:
    """Batch native probes so compilation and startup are paid once per build."""

    def __init__(self, runner):
        self.runner = runner
        self.batches = {"ts": [], "rs": []}

    def verify(self, p):
        test, _, error = p.test.partition("|")
        name = p.signature.split("(")[0]
        for fixed in (False, True):
            edit = render(p, fixed)
            expected = "pass" if fixed else error or "false"
            if p.ext == "py":
                actual = python_check(p, edit, self.runner)
                require(actual == expected, f"{p.key}: expected {expected}, got {actual}")
                continue
            code = "\n".join(edit.code)
            test_expr = test.replace("F(", name + "(")
            if p.ext == "ts":
                harness = f"""{{
{code}
let outcome: string;
try {{ outcome = ({test_expr}) ? 'pass' : 'false'; }}
catch(e) {{ outcome = e.name; }}
if (outcome !== '{expected}') throw Error('{name}: ' + outcome);
}}"""
            else:
                harness = f"""{{
{code}
let result = std::panic::catch_unwind(|| {test_expr});
let outcome = match result {{ Ok(true) => "pass", Ok(false) => "false", Err(_) => "panic" }};
assert_eq!(outcome, "{expected}", "{name}");
}}"""
            self.batches[p.ext].append(harness)

    def finish(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            if self.batches["ts"]:
                path = root / "checks.mts"
                path.write_text("\n".join(self.batches["ts"]), encoding="utf-8")
                subprocess.run(["node", path], check=True, timeout=30)
            if self.batches["rs"]:
                path = root / "checks.rs"
                binary = root / "checks.exe"
                path.write_text("fn main(){ std::panic::set_hook(Box::new(|_| {}));\n"
                                + "\n".join(self.batches["rs"]) + "\n}", encoding="utf-8")
                subprocess.run(["rustc", "--edition=2021", "-C", "overflow-checks=yes",
                                path, "-o", binary], check=True, cwd=root, timeout=60)
                subprocess.run([binary], check=True, timeout=15)


def repo_context(files, patch):
    binary = repo_root() / "server/target/debug/codereview"
    if binary.with_suffix(".exe").exists():
        binary = binary.with_suffix(".exe")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "src"
        diff = Path(temp) / "change.diff"
        diff.write_text(patch, encoding="utf-8", newline="\n")
        for path, code in files.items():
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(code, encoding="utf-8", newline="\n")
        result = subprocess.run([binary, "context", "--repo", root, "--diff-file", diff,
                                 "--context-chars", "4000"], capture_output=True, check=True,
                                encoding="utf-8", timeout=20)
        require(result.stdout.startswith("### Architecture map"), "Missing RepoMap")
        return result.stdout


class Patch:
    """Build counted insertion hunks and the corresponding post-edit snapshot."""

    def __init__(self, path):
        self.path = path
        self.lines = []
        self.old = 0
        self.diff = [f"diff --git a/{path} b/{path}", f"--- a/{path}", f"+++ b/{path}"]

    def context(self, lines):
        self.old += len(lines)
        self.lines.extend(lines)

    def hunk(self, before, added, after):
        old_count = len(before) + len(after)
        new_start = len(self.lines) + 1
        self.diff.append(f"@@ -{self.old + bool(old_count)},{old_count} +{new_start},{old_count+len(added)} @@")
        self.diff.extend(" " + s for s in before)
        self.diff.extend("+" + s for s in added)
        self.diff.extend(" " + s for s in after)
        self.context(before)
        self.lines.extend(added)
        self.context(after)
        return new_start + len(before)


# Short, independently valid adjacent helpers supply both changed and existing
# context. Select complete functions instead of padding the numbered diff.
HELPERS = [
    ("key", "value.strip()", "value.trim()", "value.trim().to_owned()"),
    ("slug", "value.lower()", "value.toLowerCase()", "value.to_lowercase()"),
    ("tag", "'$:' + value", "'$:' + value", 'format!("$:{}", value)'),
    ("path", "'/$/' + value", "'/$/' + value", 'format!("/$/{}", value)'),
    ("label", "value.upper()", "value.toUpperCase()", "value.to_uppercase()"),
    ("short", "value[:8]", "value.slice(0,8)", "value.chars().take(8).collect()"),
    ("group", "value.split(':')[0]", "value.split(':')[0]", "value.split(':').next().unwrap_or_default().into()"),
    ("display", "value or '-'", "value || '-'", 'if value.is_empty() { "-".into() } else { value.into() }'),
    ("alias", "value.replace(' ', '_')", "value.replaceAll(' ', '_')", '''value.replace(' ', "_")'''),
    ("topic", "'$.' + value", "'$.' + value", 'format!("$.{}", value)'),
    ("prefix", "value[:2]", "value.slice(0,2)", "value.chars().take(2).collect()"),
    ("suffix", "value[-2:]", "value.slice(-2)", "value.chars().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect()"),
    ("link", "'#' + value", "'#' + value", 'format!("#{}", value)'),
    ("token", "value.strip().lower()", "value.trim().toLowerCase()", "value.trim().to_lowercase()"),
    ("line", "value.rstrip()", "value.trimEnd()", "value.trim_end().to_owned()"),
    ("title", "value.lstrip()", "value.trimStart()", "value.trim_start().to_owned()"),
]


def adjacent(ext, noun, helper):
    kind, py, ts, rs = helper
    name = f"{noun}_{kind}"
    if ext == "py":
        return ["", f"def {name}(value):", "    return " + py.replace("$", noun)]
    if ext == "ts":
        return ["", f"function {name}(value: string) {{", "  return " + ts.replace("$", noun) + ";", "}"]
    return ["", f"pub fn {name}(value: &str) -> String {{", "    " + rs.replace("$", noun), "}"]


def policy_edit(index, noun, mode):
    key, statement, ban, permit, title, failure, safe = POLICIES[index]
    fn = {"manager": "install_$()", "unsafe": "load_$(yaml, trusted_text)",
          "logging": "log_$()"}.get(key)
    if fn:
        lines = ["def " + fn + ":", "    " + statement]
        if key == "manager":
            lines.insert(0, "import subprocess")
    else:
        lines = [statement]
    lines = [s.replace("$", noun) for s in lines]
    tree = ast.parse("\n".join(lines))
    rule = {"forbidden": ban, "allowed": permit, "removed": None}[mode]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "storage.raw":
            hit = "imports"
        elif isinstance(node, ast.Import) and node.names[0].name == "unittest":
            hit = "framework"
        elif isinstance(node, ast.Call):
            hit = {"subprocess.run": "manager", "print": "logging", "yaml.unsafe_load": "unsafe"}.get(ast.unparse(node.func))
            if hit == "manager" and ast.literal_eval(node.args[0])[0] != "npm":
                continue
        else:
            continue
        if hit == key:
            p = Probe(key, fn or statement, "", "", "", "maintainability", title, failure, safe,
                      severity="low")
            return specialize(p, noun, 0), Edit(lines, node.lineno - 1), rule, rule == ban
    raise ValueError("Policy fixture did not exercise its rule")


@dataclass(frozen=True)
class Case:
    family: str
    noun: str
    module: str
    probes: list[Probe]
    stratum: str
    seed: int
    rules: bool
    quartile: int
    plus: bool
    policy: int | None = None
    mode: str = ""


def cases(split, blocks, rng, checks):
    families = [(n, m) for n in DOMAINS[split] for m in MODULES]
    rng.shuffle(families)
    for block in range(blocks):
        for kind, count, twins, multi, pools in [
            ("regression", 35, 7, 12, [PYTHON, TYPESCRIPT, RUST]),
            ("security", 13, 5, 3, [SECURITY]),
            ("contract", 20, 10, 4, [CROSS]),
        ]:
            # Independently shuffle each quota. Repaired siblings share hunk
            # geometry, rule selection, paths and family with their positive.
            buckets = [rng.sample(pool, len(pool)) for pool in pools]
            indices = rng.sample(range(count), count)
            paired = indices[:twins]
            multiple = set(rng.sample(range(count), multi))
            dense = rng.choice(sorted(multiple)) if kind == "regression" else None
            with_rules = set(rng.sample(paired, (twins+block%2)//2) +
                             rng.sample(indices[twins:], (count-twins)//2))
            for i in range(count):
                noun, module = families.pop()
                pool = buckets[i % len(buckets)]
                primary = pool[(i // len(buckets)) % len(pool)]
                selected = [primary]
                if i in multiple:
                    selected += rng.sample([p for p in pool if p != primary], 2 if i == dense else 1)
                probes = [specialize(p, noun, rng.randint(3, 96)) for p in selected]
                for p in probes:
                    checks.verify(p)
                seed = rng.getrandbits(64)
                rank = indices.index(i)
                for stratum in ([kind, "clean"] if i in paired else [kind]):
                    yield Case(f"{noun}-{module}", noun, module, probes, stratum, seed, i in with_rules,
                               (rank // 2 + block + twins) % 4, bool((rank + block + count // 2) % 2))
        for i in range(6):
            noun, module = families.pop()
            seed = rng.getrandbits(64)
            for mode in (["forbidden", "allowed", "removed"] if i < 2 else ["forbidden"]):
                yield Case(f"{noun}-{module}", noun, module, [], "rule", seed, True,
                           (i + block) % 4, bool((i + block) % 2), (block * 2 + i) % len(POLICIES), mode)


def describe(p, rng, path, line):
    symbol = p.signature.removeprefix("async ").split("(")[0]
    if not symbol.isidentifier():
        symbol = path.rsplit("/", 1)[-1]
    title = rng.choice([p.title, f"{symbol} - {p.title[0].lower()}{p.title[1:]}"])
    comment = rng.choice([p.failure, f"In {symbol}, {p.failure[0].lower()}{p.failure[1:]}",
                          f"In {path.rsplit('/', 1)[-1]}, {p.failure[0].lower()}{p.failure[1:]}" if p.provider else p.failure])
    severity = "high" if p.category == "security" or p.key in {"await", "splice"} else p.severity
    return dict(file=path, line=line, category=p.category, severity=severity,
                title=title, comment=comment)


# Report the observed effect of the failed postcondition instead of repeating
# the title. Each predicate also composes with other failures in the same PR.
IMPACT = {
    "resource": "retains open file handles",
    "last": "indexes beyond the end of a nonempty list",
    "missing": "raises on missing lookup keys",
    "limit": "excludes the documented maximum",
    "cache": "serves old values after a cache refresh",
    "pages": "undercounts pages for incomplete batches",
    "default": "mixes entries from independent calls",
    "lookup": "splits one batch into a query for every ID",
    "sort": "repeats a full sort for each row",
    "parse": "aborts ingestion on malformed counts",
    "find": "throws when no search result matches",
    "splice": "removes an unrelated entry on a lookup miss",
    "zero": "delays retries requested for immediate execution",
    "bounds": "returns rows for negative limits",
    "reduce": "cannot total an empty batch",
    "unique": "makes deduplication quadratic on distinct values",
    "unwrap": "panics on invalid numeric input",
    "index": "panics instead of returning None for an empty slice",
    "capacity": "admits an item even at full capacity",
    "offset": "subtracts past zero at the first position",
    "unicode": "panics on multibyte initials",
    "fraction": "discards the fractional part of the ratio",
    "arity": "calls the router without a required zone",
    "keyword": "passes a keyword the loader rejects",
    "await": "returns a coroutine instead of a permission decision",
    "optional": "tries to format a missing lookup result",
    "field": "reads a field absent from serialized payloads",
    "order": "swaps region and key when building addresses",
    "listen": "subscribes to a different event than the publisher emits",
    "tuple": "reports a currency code as the price",
    "units": "shortens timeouts by a factor of 1000",
    "return": "treats inactive records as active",
    "sql": "allows user input to alter SQL syntax",
    "command": "exposes the report command to shell injection",
    "path": "permits reads outside the download directory",
    "url": "allows previews to reach internal services",
    "tenant": "exposes data across tenant boundaries",
    "html": "renders user input as active markup",
    "redirect": "allows redirects to arbitrary external sites",
    "deserialize": "deserializes untrusted objects with pickle",
    "auth": "allows guests to delete records",
    "imports": "bypasses the domain layer's storage boundary",
    "manager": "installs dependencies with npm despite the pnpm requirement",
    "unsafe": "uses a prohibited YAML loader for fixtures",
    "logging": "routes progress messages outside the required logger",
    "framework": "imports a test framework excluded by repository policy",
}


def summary(findings, probes, noun, module, rng):
    subject = f"{noun.replace('_', ' ')} {module}"
    if findings:
        effects = [IMPACT[p.key] for p in probes]
    else:
        effects = [p.safe for p in probes]
    predicate = " and ".join(effects) if len(effects) < 3 else f"{effects[0]}, {effects[1]}, and {effects[2]}"
    return rng.choice([f"The {subject} {predicate}.", f"Updated {subject} code {predicate}.",
                       f"The revised {subject} {predicate}.", f"This {subject} change {predicate}."])


def geometry(edit, ext, rng, quartile, compact):
    step = 3 if ext == "py" else 4
    candidates = []
    for left in range(6):
        for right in range(1, 5):
            tail = len(edit.code) - edit.anchor - 1 + right * step
            pos = (left * step + edit.anchor + .5) / ((left+right) * step + len(edit.code))
            if int(pos * 4) == quartile and 3 <= tail <= 18:
                candidates.append((left, right))
    if compact:
        return min(candidates, key=sum)
    return rng.choice([pair for pair in candidates if sum(pair) <= min(map(sum, candidates)) + 1])


def build_record(case, split):
    rng = random.Random(case.seed)
    noun, module = case.noun, case.module
    probes = case.probes
    positive = case.stratum != "clean"
    rule = None
    if case.policy is not None:
        p, edit, rule, positive = policy_edit(case.policy, noun, case.mode)
        probes = [p]
        edits = [edit]
    else:
        edits = [render(p, not positive) for p in probes]

    cross = bool(probes[0].provider)
    ext = probes[0].ext
    multi = len(probes) > 1
    directory = rng.choice(["src", "app", "lib", "core", "services"])
    if case.policy is not None:
        directory = {"imports": "domain", "manager": "scripts", "framework": "tests",
                     "unsafe": "fixtures"}.get(p.key, "app")
    path = f"{directory}/{noun}_{module}.{ext}"
    if directory == "tests":
        path = f"tests/test_{noun}_{module}.py"
    target = Patch(path)
    patches = [target]
    helpers = rng.sample(HELPERS, len(HELPERS))
    def adjacent_lines(count):
        return [s for _ in range(count) for s in adjacent(ext, noun, helpers.pop())]

    # The omitted, unchanged region between hunks exists in the checkout.
    target.context(adjacent_lines(rng.randrange(1, 3)))
    if cross:
        api = noun + "_" + rng.choice(["api", "store", "events", "model", "client"])
        other = Patch(f"{directory}/{api}.py")
        definitions = [s for p in probes for s in [*p.provider.splitlines(), ""]]
        names = ", ".join(p.provider.split("(")[0].split()[-1] for p in probes)
        other.hunk([], definitions, [] if case.plus else ["VERSION = 1"])
        target.hunk([], [f"from .{api} import {names}"], [""])
        patches.append(other)
        rng.shuffle(patches)
    findings = []
    start = case.quartile
    for i, (p, edit) in enumerate(zip(probes, edits)):
        if i or cross:
            target.context(adjacent_lines(1))
        layout = edit if case.policy is not None else render(p, False)
        left, right = geometry(layout, ext, rng, (start+i) % 4, multi)
        before = adjacent_lines(left)
        after = adjacent_lines(right)
        plus = case.plus if i == len(edits)-1 else bool(rng.randrange(2))
        anchor = target.hunk(before, edit.code + (after if plus else []), [] if plus else after)
        diagnostic = describe(p, rng, path, anchor + edit.anchor)
        if positive:
            findings.append(diagnostic)
    paths = [patch.path for patch in patches]
    raw = "".join("\n".join(patch.diff) + "\n" for patch in patches)
    files = {patch.path: "\n".join(patch.lines) + "\n" for patch in patches}
    if ext == "py":
        for source in files.values():
            ast.parse(source)
    context = None
    if cross:
        files.update({
            f"{directory}/config.py": "def timeout(env):\n    return int(env.get('TIMEOUT', '30'))",
            f"{directory}/metrics.py": "def track(counter, key):\n    counter[key] += 1",
            "tests/conftest.py": "def make_session(db):\n    return db.connect()",
            f"{directory}/__init__.py": "",
        })
        context = repo_context(files, raw)
    elif rng.randrange(3) == 0:
        paths.append(f"tests/{noun}_spec.{ext}")
        rng.shuffle(paths)
    rules = []
    if case.rules:
        rules = rng.sample(RULES, rng.randint(8, 25))
        if rule:
            rules.insert(rng.randint(0, len(rules)), rule)
    kwargs = dict(changed_files=paths, repo_context=context, language=LANG[ext])
    answer = json.dumps(dict(findings=findings, summary=summary(findings, probes, noun, module, rng)),
                        separators=(",", ":"))
    verification = ("ast-policy" if case.policy is not None else
                    {"py": "python", "ts": "node", "rs": "rustc"}[ext])
    provenance = dict(source="programmatic:pilot_v2_builder/v1", license="N/A (original programmatic fixtures)",
                      repo_family=case.family, stratum=case.stratum, split=split,
                      verification=verification + ":" + ",".join(p.key for p in probes),
                      prompt_type="cross_file" if cross else "file", is_clean=not positive)
    # Bound the serialized JSONL row, including provenance and escaping. Drop
    # distractors only, never a relevant rule, part of a diff, or a target.
    while True:
        if cross:
            user = build_cross_file_user_prompt(raw, repo_rules=rules, **kwargs)
        else:
            user = build_file_review_user_prompt(raw, file_path=path, repo_rules=rules, **kwargs)
        row = dict(messages=[dict(role="system", content=load_system_prompt()),
                             dict(role="user", content=user), dict(role="assistant", content=answer)],
                   provenance=provenance)
        if len(serialize(row)) < 6500:
            return row
        require(len(rules) > 8 + int(bool(rule)), f"Oversize {case.family} {len(serialize(row))}")
        rules.remove(next(s for s in reversed(rules) if s != rule))


def serialize(row):
    return json.dumps(row, separators=(",", ":"), ensure_ascii=False)


def build(output_dir: Path, *, seed=42, train_blocks=8, val_blocks=1):
    rng = random.Random(seed)
    with asyncio.Runner() as runner:
        checks = Checks(runner)
        splits = {}
        for split, blocks in (("train", train_blocks), ("val", val_blocks)):
            items = list(cases(split, blocks, rng, checks))
            rng.shuffle(items)
            splits[split] = items
        checks.finish()
    output_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as workers:
        for split, items in splits.items():
            rows = list(workers.map(build_record, items, [split] * len(items)))
            (output_dir / f"{split}.jsonl").write_text(
                "".join(serialize(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
            print(f"{split}: {len(rows)} calls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/pilot_v2"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
