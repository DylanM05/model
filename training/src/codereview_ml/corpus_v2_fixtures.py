"""Small differential specifications compiled in the language shown in each diff."""
from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .corpus_v2_sources import Change, parser
from .paths import repo_root
from .pilot_v2_builder import Patch

DOMAINS = {
    "train": """shipment receipt payout estimate checkout tenant workspace manifest index bucket avatar
        lease quota retry session worker snapshot invoice report alert notification upload export archive
        transfer receipt_page webhook digest subscriber audit_log booking inventory cart refund job queue
        cache document message folder parcel ticket listing shipment_batch payment billing search gateway
        stream asset build job_run ledger reservation schedule member segment device catalog channel order
        project account delivery plugin image note client record dashboard profile dataset""".split(),
    "val": "forecast attendance routing roster dividend reader ballot laboratory enrollment conference award".split()
}
MODULES = "handler store pipeline client codec adapter service worker router dispatcher".split()


@dataclass(frozen=True)
class Example:
    key: str
    params: str
    result: str
    bad: str
    good: str
    args: tuple
    expected: object
    contract: str
    impact: str
    category: str = "correctness"


# Expressions use a small common subset. The language-specific operations below
# are rendered before both the diff and the native differential check.
REGRESSION = [
    Example("pages", "rows:i", "i", "div(rows, N)", "div(rows + N - 1, N)", ("P",), 2,
            "Return the page count for nonnegative row counts at N rows per page.",
            "Floor division hides the trailing row when P rows need two pages."),
    Example("valid_size", "size:i", "b", "size < N", "size <= N", ("N",), True,
            "The size limit of N is inclusive.", "A size of N is valid but fails the strict upper bound."),
    Example("offset", "page:i", "i", "page * N", "(page - 1) * N", (1,), 0,
            "Page numbers start at one. Return a zero-based offset.",
            "Page one skips the first N records because the offset includes a whole extra page."),
    Example("expired", "now:i deadline:i", "b", "now > deadline", "now >= deadline", (100, 100), True,
            "The deadline is the first invalid tick.", "At the deadline this still reports a live entry."),
    Example("capacity", "reserved:i total:i", "i", "reserved - total", "total - reserved", (3, 9), 6,
            "Return the unused capacity after reservations.", "Three reservations out of nine leave six slots, but the operands give negative six."),
    Example("within_window", "tick:i start:i end:i", "b", "tick >= start || tick < end",
            "tick >= start && tick < end", (8, 10, 20), False, "Use the half-open interval [start, end).",
            "The disjunction admits tick 8 even though the window starts at 10.", "bug"),
    Example("retry_delay", "attempt:i", "i", "N * attempt", "N * (attempt + 1)", (0,), "N",
            "Attempt zero waits N seconds. Increase the delay by N each time.",
            "The first retry runs immediately, adding load while the upstream service is recovering.", "performance"),
    Example("should_flush", "pending:i forced:b", "b", "forced && pending >= N",
            "forced || pending >= N", ("N", False), True, "Flush on demand or when N records have accumulated.",
            "A full buffer waits for an explicit flush and keeps growing.", "performance"),
    Example("same_key", "region:i other_region:i key:i other_key:i", "b", "key == other_key",
            "key == other_key && region == other_region", (1, 2, 7, 7), False,
            "Identifiers are scoped to a region.", "Two regions with key 7 collide and can overwrite each other's entry.", "bug"),
    Example("average", "total:i count:i", "i", "div(total, count)", "guard(count == 0, 0, div(total, count))",
            (10, 0), 0, "Use a zero average for an empty sample.",
            "The first empty sample divides by zero instead of returning the documented fallback.", "bug"),
    Example("first", "items:a", "i", "items[0]", "guard(length(items) == 0, -1, items[0])", ([],), -1,
            "Return the first identifier or -1 if none were loaded.",
            "An empty result has no element at index zero, so the caller never receives the missing sentinel.", "bug"),
    Example("tail", "items:a", "i", "items[length(items)]", "items[length(items) - 1]", ([4, 8],), 8,
            "The caller guarantees a nonempty batch. Select its last element.",
            "The length lies one past the final index even in a nonempty batch.", "bug"),
    Example("sequence", "previous:i", "i", "previous + 1", "(previous + 1) % N", ("M",), 0,
            "Sequence numbers wrap to zero at N.", "The counter emits N, outside the allocated ring.", "bug"),
    Example("billable", "units:i", "i", "units - N", "guard(units <= N, 0, units - N)", (1,), 0,
            "The first N units are free. Do not issue credits for unused units.",
            "One unit produces a negative charge that incorrectly credits the account."),
    Example("match", "key:s candidate:s", "b", "prefix(candidate, key)", "candidate == key",
            ("ab", "abc"), False, "Match the complete case-sensitive identifier.",
            "A prefix lookup selects abc while retrieving ab.", "bug"),
    Example("next_batch", "cursor:i consumed:i", "i", "cursor + N", "cursor + consumed", (8, 2), 10,
            "Batches hold at most N rows. Advance by the number actually read.",
            "A short read advances a full batch and loses the unread rows."),
    Example("is_stale", "age:i", "b", "age >= N", "age > N", ("N",), False,
            "Reuse entries up to and including age N.", "At age N the cache refreshes early and repeats the upstream fetch.", "performance"),
    Example("fallback", "value:i", "i", "guard(value <= 0, N, value)", "guard(value < 0, N, value)", (0,), 0,
            "Only a negative value requests the default of N.", "Zero disables this option, but the fallback silently enables it."),
]

IDIOMS = {
    "rs": [
        Example("default_id", "items:a", "i", "*items.first().unwrap()", "items.first().copied().unwrap_or(-1)",
                ([],), -1, "Use -1 when there are no matching IDs.",
                "Unwrapping None panics on the first empty query result.", "bug"),
        Example("last_sample", "items:a", "i", "items[items.len() - 1]", "items.last().copied().unwrap_or(0)",
                ([],), 0, "Report zero before the first sample arrives.",
                "Subtracting one from an empty slice length underflows before indexing.", "bug"),
    ],
    "ts": [
        Example("first_id", "items:a", "i", "items[0] || -1", "items[0] ?? -1", ([0],), 0,
                "Only missing entries use -1. Zero is a valid ID.",
                "The falsy fallback turns the valid ID zero into a missing result.", "bug"),
        Example("label", "items:a", "s", "items[0].toString()", 'items[0]?.toString() ?? ""', ([],), "",
                "Use the first ID as a label or an empty string if absent.",
                "An empty array yields undefined and toString throws before a label is returned.", "bug"),
    ],
    "py": [
        Example("peak", "items:a", "i", "max(items)", "max(items, default=0)", ([],), 0,
                "Report zero for an empty measurement interval.",
                "max raises ValueError when no measurements have arrived.", "bug"),
        Example("first_id", "items:a", "i", "next(iter(items))", "next(iter(items), -1)", ([],), -1,
                "Represent a missing identifier with -1.",
                "An empty iterator raises StopIteration before the missing sentinel can be returned.", "bug"),
    ],
    "go": [
        Example("last_id", "items:a", "i", "items[len(items)-1]",
                "guard(len(items) == 0, -1, items[len(items)-1])", ([],), -1,
                "Return -1 for empty or nil slices.",
                "A zero-length slice produces a negative index and panics.", "bug"),
        Example("first_nonempty", "items:a", "i", "guard(items == nil, 0, items[0])",
                "guard(len(items) == 0, 0, items[0])", ([],), 0, "Empty slices use zero as the default.",
                "A non-nil slice can still be empty, so the nil check does not protect index zero.", "bug"),
    ],
}

SECURITY = [
    Example("may_read", "owner:i actor:i admin:b", "b", "actor > 0 || admin", "actor == owner || admin",
            (9, 2, False), False, "Allow only the owner or an administrator.",
            "Any signed-in user can read another owner's private data."),
    Example("can_write", "member:b writable:b", "b", "member || writable", "member && writable",
            (False, True), False, "Require membership even for writable resources.",
            "A writable resource accepts updates from a nonmember."),
    Example("download_name", "name:s", "b", 'suffix(name, ".csv")',
            'suffix(name, ".csv") && !contains(name, "/") && !contains(name, "\\\\")',
            ("../private.csv",), False, "Only accept a single decoded CSV filename, without path separators.",
            "Checking only the suffix allows a parent-directory path to escape the download directory."),
    Example("trusted_host", "host:s", "b", 'suffix(host, "files.internal")', 'host == "files.internal"',
            ("otherfiles.internal",), False, "The outbound fetcher permits only the canonical host files.internal.",
            "Suffix matching sends the internal request to otherfiles.internal, outside the allowed host."),
    Example("order_column", "column:s", "b", 'prefix(column, "name")', 'column == "name" || column == "id"',
            ("name, salary",), False, "Only name and id may be interpolated into ORDER BY.",
            "A string starting with name can inject extra SQL expressions into the order clause."),
    Example("audit_value", "token:s label:s", "s", "token", "label", ("private", "public"), "public",
            "Write the public label to the audit log. The bearer token is confidential.",
            "The audit sink stores a bearer credential instead of the public label."),
    Example("decoder", "format:s", "b", 'format != "binary"', 'format == "json"', ("pickle",), False,
            "Only the JSON decoder is approved for untrusted uploads.",
            "A blacklist of binary still dispatches pickle input to an unsafe object decoder."),
    Example("accept_signature", "algorithm:s", "b", 'algorithm != "none"', 'algorithm == "Ed25519"',
            ("MD5",), False, "The signature verifier accepts only Ed25519.",
            "Rejecting only none lets an unapproved digest through the signature algorithm gate."),
    Example("header_value", "value:s", "b", 'length(value) < N',
            'length(value) < N && !contains(value, "\\r") && !contains(value, "\\n")',
            ("a\r\nb",), False, "Reject line breaks and values of length N or greater before writing the header.",
            "A short value containing CRLF reaches the header writer and can inject a second header."),
]


def contracts(kind):
    # A producer contract, an incompatible consumer and a compatible one.
    if kind == "security":
        return [
            ("role", "owner:b", "i", "guard(owner, N, 0)", "b", "v != N", "v == N", (False,), False,
             "Only owners receive role N.", "A non-owner receives code 0 and is granted access."),
            ("scope", "internal:b", "s", 'guard(internal, "private", "public")', "b",
             'v != "internal"', 'v == "public"', (True,), False, "Internal records are tagged private.",
             "The consumer publishes private records because it checks a different tag."),
            ("redact", "sensitive:b", "b", "sensitive", "b", "v", "!v", (True,), False,
             "True indicates a field that must be redacted.", "The output filter includes sensitive fields."),
        ]
    return [
        ("delay", "seconds:i", "i", "seconds * 1000", "i", "v * 1000", "v", (3,), 3000,
         "Convert seconds to milliseconds.", "The scheduler converts twice and waits 3000 seconds instead of three."),
        ("status", "ok:b", "i", "guard(ok, 0, N)", "b", "v != 0", "v == 0", (True,), True,
         "Successful operations return zero.", "The consumer treats success as failure and retries completed work."),
        ("page", "index:i", "i", "index + 1", "i", "v * N", "(v - 1) * N", (0,), 0,
         "Return a one-based page number.", "The reader skips the first N rows by treating page one as a zero-based index."),
        ("state", "done:b", "s", 'guard(done, "complete", "pending")', "b", 'v == "done"', 'v == "complete"',
         (True,), True, "Finished work is tagged complete.", "The reader still looks for done, so finished work stays pending."),
        ("price", "dollars:i", "i", "dollars * 100", "i", "v * 100", "v", (2,), 200,
         "Return an amount in cents.", "The invoice multiplies cents by 100 again and overcharges the customer."),
        ("lookup", "present:b", "i", "guard(present, 0, -1)", "b", "v > 0", "v >= 0", (True,), True,
         "The first match has index zero. Missing results use -1.", "The caller discards a match at index zero."),
        ("remaining", "used:i", "i", "N - used", "b", "v < N", "v > 0", ("N",), False,
         "Return the unused slots out of N.", "Zero remaining slots still permit a new allocation."),
        ("expiry", "start:i", "i", "start + N", "i", "start + v", "v", (10,), "T",
         "Return the absolute expiration tick.", "Adding the start tick twice extends the lifetime by ten ticks."),
        ("priority", "urgent:b", "i", "guard(urgent, 1, 2)", "b", "v == 2", "v == 1", (True,), True,
         "Priority one represents urgent work.", "The fast queue accepts ordinary tasks and delays urgent ones."),
        ("offset", "page:i", "i", "page * N", "i", "v * N", "v", (1,), "N",
         "Convert zero-based pages to row offsets.", "The reader scales an offset a second time and skips records."),
        ("range_end", "start:i", "i", "start + N", "i", "v", "v - 1", (0,), "M",
         "Return the exclusive end of a range of N elements.", "The inclusive last index lands outside the range."),
        ("limit", "configured:i", "i", "guard(configured < 0, N, configured)", "i",
         "guard(v == 0, N, v)", "v", (0,), 0, "Zero disables the batch. Negative selects the default.",
         "The caller turns an explicit zero into a full batch."),
        ("balance", "total:i paid:i", "i", "total - paid", "i", "v", "v", (15, 6), 9,
         "Subtract the payment from the total to obtain the outstanding balance.",
         "Swapping the arguments turns a balance of nine into a credit of nine."),
        ("position", "row:i column:i", "i", "row * N + column", "i", "v", "v", (1, 0), "N",
         "Encode the row first and the column second in a row-major buffer of width N.",
         "The transposed call reads position one instead of the first element of row one."),
        ("interval", "start:i end:i", "i", "end - start", "i", "v", "v", (2, 10), 8,
         "Compute elapsed ticks from the starting tick and the exclusive end.",
         "Reversing the argument order returns a negative interval for increasing ticks."),
    ]


TYPES = {
    "py": dict(i="int", s="str", b="bool", a="list[int]"),
    "rs": dict(i="i64", s="&'static str", b="bool", a="&[i64]"),
    "ts": dict(i="number", s="string", b="boolean", a="number[]"),
    "go": dict(i="int", s="string", b="bool", a="[]int"),
}


def expression(ext, expr):
    for op, py, ts, rs, go in [
        ("prefix", "x.startswith(y)", "x.startsWith(y)", "x.starts_with(y)", "strings.HasPrefix(x, y)"),
        ("suffix", "x.endswith(y)", "x.endsWith(y)", "x.ends_with(y)", "strings.HasSuffix(x, y)"),
        ("contains", "y in x", "x.includes(y)", "x.contains(y)", "strings.Contains(x, y)"),
        ("div", "(x) // y", "Math.floor((x) / y)", "(x) / y", "(x) / y"),
        ("length", "len(x)", "x.length", "x.len()", "len(x)"),
    ]:
        fmt = {"py": py, "ts": ts, "rs": rs, "go": go}[ext]
        def render(m):
            args = m[1].split(", ")
            return re.sub(r"\b[xy]\b", lambda v: args[int(v[0] == "y")], fmt)
        expr = re.sub(op + r"\(([^()]+)\)", render, expr)
    if ext == "py":
        expr = re.sub(r"!(?!=)", "not ", expr.replace(" && ", " and ").replace(" || ", " or "))
    return expr


def function(ext, name, params, result, expr, doc, call=None):
    types = TYPES[ext]
    args = [v.split(":") for v in params.split()]
    sig = ", ".join(k + (" " if ext == "go" else ": ") + types[v] for k, v in args)
    ty = types[result]
    start = dict(py=f"def {name}({sig}) -> {ty}:", ts=f"export function {name}({sig}): {ty} {{",
                 rs=f"pub fn {name}({sig}) -> {ty} {{", go=f"func {name}({sig}) {ty} {{")[ext]
    lines = [("# " if ext == "py" else "// ") + doc, start]
    indent = {"go": "\t", "ts": "  "}.get(ext, "    ")
    semi = ";" if ext in ("rs", "ts") else ""
    if call:
        decl = dict(py="v = ", ts="const v = ", rs="let v = ", go="v := ")[ext]
        lines.append(indent + decl + call + semi)
    anchor = len(lines)
    if expr.startswith("guard("):
        condition, early, expr = expr[6:-1].split(", ", 2)
        condition = expression(ext, condition)
        if ext == "py":
            lines.extend([f"    if {condition}:", f"        return {early}"])
        else:
            if ext == "ts":
                condition = "(" + condition + ")"
            lines.extend([indent + "if " + condition + " {", indent*2 + "return " + early + semi, indent + "}"])
    expr = expression(ext, expr)
    lines.append(indent + (expr if ext == "rs" else "return " + expr + semi))
    if ext != "py":
        lines.append("}")
    return lines, anchor


def literal(ext, value):
    if isinstance(value, list):
        return dict(rs="&", go="[]int", py="", ts="")[ext] + (
            "{" + ", ".join(map(str, value)) + "}" if ext == "go" else str(value))
    return repr(value) if ext == "py" else json.dumps(value)


class Trials:
    """Compile only local fixtures. Check both labels against the same witness."""
    def __init__(self):
        self.cases = {"ts": [], "rs": [], "go": []}

    def add(self, ext, functions, name, args, expected, fixed):
        code = "\n".join(line for fn in functions for line in fn)
        if ext == "py":
            env = {}
            exec(code, env)
            try:
                passed = env[name](*args) == expected
            except (ZeroDivisionError, IndexError, ValueError, StopIteration):
                passed = False
            if passed != fixed:
                raise ValueError((code, args, expected, fixed))
            return
        expr = name + "(" + ", ".join(literal(ext, a) for a in args) + ")"
        check = f"{expr} == {literal(ext, expected)}"
        ok = json.dumps(fixed)
        if ext == "ts":
            case = "{\n" + code.replace("export function", "function") + "\n" + (
                f"let matches = false; try {{ matches = {check}; }} catch (e) {{ if (!(e instanceof TypeError)) throw e; }}\n"
                f"if (matches !== {ok}) throw Error('{name}');\n}}")
        elif ext == "rs":
            case = "{\n" + code + "\n" + (
                f'assert_eq!(std::panic::catch_unwind(|| {check}).unwrap_or(false), {ok}, "{name}");\n}}')
        else:
            for fn in functions:
                ident = fn[1].split("(")[0].split()[1]
                code = code.replace("func " + ident + "(", ident + " := func(")
            case = "{\n" + code + "\n" + (
                f'if run(func() bool {{ return {check} }}) != {ok} {{ panic("{name}") }}\n}}')
        self.cases[ext].append(case)

    def run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for ext, cases in self.cases.items():
                if not cases:
                    continue
                body = "\n".join(cases)
                file = root / ("main." + ("mts" if ext == "ts" else ext))
                exe = root / "trials.exe"
                if ext == "ts":
                    cmd = ["node", file]
                elif ext == "go":
                    go = shutil.which("go") or repo_root() / "data/corpus_sources/go/bin/go.exe"
                    imports = 'import "strings"\n' if "strings." in body else ""
                    body = ("package main\n" + imports +
                            "func run(f func() bool) (ok bool) { defer func(){ recover() }(); return f() }\n"
                            "func main(){\n" + body + "\n}")
                    cmd = [go, "run", file]
                else:
                    body = "fn main(){ std::panic::set_hook(Box::new(|_| {}));\n" + body + "\n}"
                    cmd = ["rustc", "-Awarnings", "--edition=2021", file, "-o", exe]
                file.write_text(body, encoding="utf-8")
                subprocess.run(cmd, check=True, cwd=root, timeout=180)
                if ext == "rs":
                    subprocess.run([exe], check=True, cwd=root, timeout=30)


def specialize(item, n):
    return {"N": n, "P": n+1, "M": n-1, "T": n+10}.get(item, item) if isinstance(item, str) else item


def probe(ext, noun, kind, spec, n, fixed, trials):
    def subst(s):
        return re.sub(r"\b[NPMT]\b", lambda m: str(specialize(m[0], n)), s)
    provider = None
    wrong_call = None
    if isinstance(spec, Example):
        key, params, result, args, expected = spec.key, spec.params, spec.result, spec.args, spec.expected
        doc, impact, category = spec.contract, spec.impact, spec.category
        bad, good = spec.bad, spec.good
        name = f"{noun}_{key}"
        call = None
    else:
        key, params, wire, producer, result, bad, good, args, expected, contract, impact = spec
        api = f"encode_{noun}_{key}"
        name = f"{noun}_" + {
            "role": "allow_access", "scope": "publish", "redact": "include_field",
            "delay": "schedule_ms", "status": "is_success", "page": "row_offset", "state": "is_complete",
            "price": "bill_cents", "lookup": "has_match", "remaining": "can_allocate",
            "expiry": "expiry_tick", "priority": "fast_queue", "offset": "read_offset",
            "range_end": "last_index", "limit": "batch_size",
            "balance": "amount_due", "position": "buffer_index", "interval": "elapsed_ticks",
        }[key]
        provider, _ = function(ext, api, params, wire, subst(producer), subst(contract))
        call = api + "(" + ", ".join(p.split(":")[0] for p in params.split()) + ")"
        doc = f"Derive the {name.replace('_', ' ')} from the shared {key} contract."
        if key in ("balance", "position", "interval"):
            wrong_call = api + "(" + ", ".join(p.split(":")[0] for p in reversed(params.split())) + ")"
            impact = f"{api} expects {call[len(api):]}, but {name} calls {wrong_call}. {impact}"
        else:
            impact = f"{api} sets the contract for {name}. {contract} {impact}"
        category = "correctness" if kind == "contract" else "bug"
    if kind == "security":
        category = "security"
    for repaired, expr in [(True, good), (False, bad)]:
        fn, line = function(ext, name, params, result, subst(expr), subst(doc),
                            call if repaired else wrong_call or call)
        if wrong_call:
            line -= 1
        trials.add(ext, ([provider] if provider else []) + [fn], name,
                   tuple(specialize(a, n) for a in args), specialize(expected, n), repaired)
        if repaired == fixed:
            selected = fn, line
    if not provider:
        witness = ", ".join(literal(ext, specialize(a, n)) for a in args)
        value = literal(ext, specialize(expected, n))
        impact = random.Random(name + str(n)).choice([
            f"{name}({witness}) should return {value}. {impact}",
            f"{impact} The expected result for {name}({witness}) is {value}.",
            f"In {name}, {impact[0].lower() + impact[1:]}",
            impact,
        ])
    return selected, provider, name, category, subst(impact)




POLICIES = [
    ("domain", "load", "read_storage", "read_port", "Domain modules must not call the storage layer directly."),
    ("telemetry", "trace", "log_payload", "log_metadata", "Trace metadata only. Full payload logging is prohibited."),
    ("tests", "assertion", "legacy_assert", "suite_assert", "Use suite_assert for all new test checks."),
    ("worker", "pause", "blocking_sleep", "schedule_wakeup", "Workers must schedule a wakeup instead of blocking_sleep."),
    ("config", "lookup", "read_env", "read_settings", "Read configuration through read_settings, never read_env."),
    ("auth", "authorize", "trust_claim", "verify_claim", "Verify claims with verify_claim. Never use trust_claim."),
    ("queue", "update", "global_lock", "partition_lock", "Queue updates must acquire a partition lock, never a global lock."),
    ("gateway", "publish", "send_direct", "send_outbox", "Gateway publishers must use the outbox instead of send_direct."),
    ("cache", "store", "write_forever", "write_with_ttl", "Cache entries require a TTL. Do not use write_forever."),
]


def policy_probe(ext, noun, spec, mode):
    from .corpus_v2_sources import nodes
    scope, action, forbidden, approved, rule = spec
    name = action + "_" + noun
    api = approved if mode == "compliant" else forbidden
    fn, anchor = function(ext, name, "key:i", "i", api + "(key)", f"Route the {noun} {action} through {scope}.")
    tree = parser(ext).parse("\n".join(fn).encode()).root_node
    calls = [n.child_by_field_name("function").text.decode() for n in nodes(tree)
             if n.type in ("call", "call_expression")]
    active = rule if mode != "off" else None
    if calls != [api] or bool(active and forbidden in calls) != (mode == "on"):
        raise ValueError("Policy check failed")
    return ((fn, anchor), None, name, "maintainability",
            f"{name} calls {forbidden} in {scope}, contrary to the repository policy. Use {approved} here."), active


def import_line(ext, module, names):
    group = ", ".join(names)
    return dict(py=f"from .{module} import {group}", go="",
                ts=f"import {{ {group} }} from './{module}'", rs=f"use super::{module}::{{{group}}};")[ext]


def surrounding(ext, noun, n, rng):
    """Render an ordinary pool of unchanged helpers for the same domain."""
    helpers = [
        ("partition", "key", "key % N", "Choose the shard for a nonnegative identifier."),
        ("encode", "value", "value + N", "Reserve the first N codes for system events."),
        ("decode", "value", "value - N", "Translate a user code back to its local index."),
        ("budget", "size", "size * N", "Each record reserves N bytes of overhead."),
        ("shards", "size", "div(size + N - 1, N)", "Estimate shard count for a nonnegative size."),
        ("clamp", "value", "guard(value > N, N, value)", "Apply the upper bound before queuing work."),
        ("version", "revision", "revision + 1", "Advance to the next local revision."),
        ("priority_score", "weight", "weight * 2", "Scale weights into even priority buckets."),
        ("round_down", "size", "size - size % N", "Discard the incomplete block."),
        ("remainder", "total", "total % N", "Count records in the last partial block."),
        ("deadline", "start", "start + N", "Allow N ticks for the synchronous stage."),
        ("normalize", "value", "guard(value < 0, 0, value)", "Treat negative counts as empty."),
        ("stride", "index", "index * N", "Locate the start of a fixed-width record."),
    ]
    rng.shuffle(helpers)
    for key, arg, expr, doc in helpers:
        lines, _ = function(ext, noun + "_" + key, arg + ":i", "i", expr.replace("N", str(n)),
                            doc.replace(" N ", f" {n} "))
        yield [""] + lines


def region(patch, helpers, code, anchor, q, rng, compact):
    """Select contiguous context at real line offsets, keeping the entire edited function."""
    left = next(helpers) + next(helpers)
    right = next(helpers) + next(helpers) + next(helpers)
    # Keep geometry independent of the label, including optional adjacent additions.
    more = next(helpers) if not compact and q in (1, 2) and rng.random() < .22 else []
    code = code + more
    options = [(i, j) for i in range(len(left) + 1) for j in range(1, len(right) + 1)
               if int((i+anchor+.5)*4/(i+len(code)+j)) == q and 11 <= i+len(code)+j <= (18 if compact else 28)]
    if not options:
        options = [(0, len(right))] if q < 2 else [(len(left), 1)]
    i, j = rng.choice(options)
    patch.context(left[:len(left)-i])
    if rng.random() < .55:
        # Replace an existing delegated implementation. Keep both signatures
        # visible and align the prior version with the same post-edit snapshot.
        header = code[1]
        name = header.split("(")[0].split()[-1]
        params = header.split("(")[1].split(")")[0].split(", ")
        args = ", ".join(p.split(":")[0].split()[0] for p in params)
        call = f"legacy_{name}({args})"
        if header.startswith("def "):
            old = [header, "    return " + call]
        elif header.startswith("pub fn"):
            old = [header, "    " + call, "}"]
        else:
            old = [header, "    return " + call + (";" if header.startswith("export") else ""), "}"]
        first = patch.hunk(left[len(left)-i:], code, right[:j])
        pos = len(patch.diff) - j - len(code)
        h = pos - i - 1
        patch.diff[h] = patch.diff[h].replace(f",{i+j} +", f",{i+j+len(old)} +")
        patch.diff[pos:pos] = ["-" + s for s in old]
        patch.old += len(old)
    else:
        first = patch.hunk(left[len(left)-i:], code, right[:j])
    patch.context(right[j:])
    return first + anchor


def fixture(ext, noun, module, kind, specs, n, mode, seed, trials, family, start, *, single_contract=False):
    rng = random.Random(seed)
    fixed = mode in ("fixed", "off", "compliant")
    policy = None
    if kind == "rule":
        result, policy = policy_probe(ext, noun, specs[0], mode)
        parts = [result]
        folder = specs[0][0]
    else:
        parts = [probe(ext, noun, kind, spec, n, fixed, trials) for spec in specs]
        folder = rng.choice(["lib", "src", "services", "core", "app"])
    cross = bool(parts[0][1])
    target = Patch(f"{folder}/{noun}_{module}.{ext}")
    patches = [target]
    other = noun + "_protocol"
    if cross:
        patches.append(Patch(f"{folder}/{other}.{ext}"))
    for p in patches:
        if ext == "go":
            p.context(["package " + folder, ""])
    imports = []
    if cross:
        imports = [import_line(ext, other, [p[1][1].split("(")[0].split()[-1] for p in parts])]
    if kind == "rule":
        api = specs[0][3 if mode == "compliant" else 2]
        imports = [import_line(ext, "runtime", [api])]
    if ext == "go" and any("strings." in line for p in parts for line in p[0][0]):
        imports = ['import "strings"']
    helpers = surrounding(ext, noun, n, rng)
    # A second hunk updates the module's operational defaults or imports.
    lead = next(helpers)
    setting = f"{noun.upper()}_BLOCK_SIZE"
    config = dict(py=f"{setting} = {n}", ts=f"export const {setting} = {n}",
                  rs=f"pub const {setting}: i64 = {n};", go=f"const {setting} = {n}")[ext]
    target.hunk([], [s for s in imports if s] + [config], lead[:3])
    target.context(lead[3:])
    findings, names = [], []
    prose = random.Random(seed)
    compact = len(parts) > 1 and cross
    for i, ((code, anchor), provider, name, category, impact) in enumerate(parts):
        names.append(name)
        if provider:
            extra = surrounding(ext, noun + "_wire_" + str(i), n, rng)
            region(patches[1], extra, provider, 2, rng.randrange(4), rng, compact)
        line = region(target, helpers, code, anchor, (start+i) % 4, rng, compact)
        if not fixed:
            title = prose.choice([f"Incorrect {name.replace('_', ' ')}",
                                  f"{name} violates the {noun} contract", f"Invalid result from {name}"])
            if provider:
                title = f"{name} misuses the shared {specs[i][0]} contract"
            if kind == "rule":
                title = f"{name} bypasses the required API"
            if category == "security":
                title = f"Unsafe {name.replace('_', ' ')} policy"
            findings.append(dict(file=target.path, line=line, category=category, title=title[:120],
                                 severity="high" if category in ("security", "bug") else "medium",
                                 comment=impact))
    rng.shuffle(patches)
    files = {p.path: "\n".join(p.lines) + "\n" for p in patches}
    for path, code in files.items():
        if parser(ext).parse(code.encode()).root_node.has_error:
            raise ValueError((path, code))
    # The unchanged provider remains indexed by codereview context.
    if single_contract:
        patches = [target]
    patch = "".join("\n".join(p.diff) + "\n" for p in patches)
    subject = " and ".join(names)
    if fixed:
        summary = prose.choice([f"The updated {subject} behavior is consistent with the supplied requirements.",
                              f"{subject} introduces no actionable issue in the {noun} {module}.",
                              f"The {noun} changes preserve the expected behavior of {subject}.",
                              f"Review of {subject} found no concrete regression."])
    else:
        summary = prose.choice([f"The {noun} {module} introduces incorrect behavior in {subject}.",
                                f"Changes to {subject} violate the expected {noun} behavior.",
                                f"The {module} cannot rely on the current implementation of {subject}."])
        if kind == "rule":
            summary = f"The {noun} {module} uses {specs[0][2]} against repository policy."
        elif cross:
            summary = f"The {noun} {module} and its shared protocol disagree on the behavior of {subject}."
    engine = "ast-policy" if kind == "rule" else {"py": "python", "ts": "node", "rs": "rustc", "go": "go"}[ext]
    keys = [s.key if isinstance(s, Example) else s[0] for s in specs]
    meta = dict(source="programmatic", license="N/A (original fixtures)", repo_family=family,
                stratum="clean" if mode == "fixed" else kind, mode=mode,
                verification=engine + ":" + ",".join(keys))
    if kind == "rule":
        meta["policy"] = specs[0][-1]
        meta["rule_type"] = {"telemetry": "logging", "tests": "test", "auth": "security",
                             "config": "config"}.get(folder, "call")
    if kind == "contract":
        meta["contract_symbols"] = [f"encode_{noun}_{key}" for key in keys]
    return Change(patch, files, meta, findings, summary, policy)



