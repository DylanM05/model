"""Build the fixed, offline v2 validation panel and paired probes.

Templates below are original examples. A line prefixed with = is context,
- denotes a deletion, and other lines are additions. [[fault :: repair]]
marks the exact new-side anchor. No model or external corpus is involved.
"""

from __future__ import annotations

import ast
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training" / "src"))

from codereview_ml.diff_formatter import annotate_unified_diff, split_diff_by_file

LANG = {".py": "python", ".ts": "typescript", ".rs": "rust"}
MARK = re.compile(r"\[\[(.*?) :: (.*?)\]\]")
HEADER = re.compile(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@")
DISTRACTORS = (
    "Metrics | Use seconds for duration histograms.",
    "HTTP | Register health checks under /healthz.",
    "Logging | Do not log raw request headers.",
    "Migrations | Include a rollback for every schema migration.",
    "Jobs | Route retryable background jobs through the queue.",
    "Pagination | List endpoints must document the default page size.",
    "Packaging | Keep test fixtures out of release archives.",
    "Telemetry | Never attach customer names to trace spans.",
    "Tests | Inject deterministic clocks into expiry tests.",
    "Storage | Use the blob adapter to access object storage.",
    "Localization | Store UI strings in locale catalogs.",
    "Events | Version externally published event schemas.",
    "Configuration | Read environment variables during startup only.",
    "Tracing | Use a stable operation name for each RPC.",
    "Build | Pin container images by digest.",
)


@dataclass
class Fixture:
    title: str
    files: dict[str, str]
    labels: list[tuple[str, str]]
    context: str = ""
    rule: str = ""


def render(fixture: Fixture, case_id: str, *, repair=False, distractors=False,
           seed=0, exempt=False) -> dict:
    issues, sections = [], []
    labels = iter(fixture.labels)
    for path, source in fixture.files.items():
        body = []
        old = new = 0
        for line in dedent(source).strip("\n").splitlines():
            prefix = "+"
            if line.startswith(("=", "-")):
                prefix, line = (" " if line[0] == "=" else "-"), line[1:]
            old += prefix != "+"
            new += prefix != "-"
            if MARK.search(line):
                category, title = next(labels)
                if prefix != "+" or len(MARK.findall(line)) != 1:
                    raise ValueError(f"Bad marker in {path}: {line}")
                line = MARK.sub(lambda m: m[2 if repair else 1], line)
                if not repair and not exempt:
                    issue = dict(file=path, start_line=new, end_line=new, categories=[category], title=title)
                    if category == "maintainability" and fixture.rule:
                        issue["rule_name"] = fixture.rule.split(" |")[0]
                    issues.append(issue)
            body.append(prefix + line)
        before = f"a/{path}" if old else "/dev/null"
        sections.extend([f"diff --git a/{path} b/{path}", f"--- {before}", f"+++ b/{path}",
                         f"@@ -{int(bool(old))},{old} +1,{new} @@", *body])
    if next(labels, None) is not None:
        raise ValueError(f"Unused labels: {case_id}")
    rng = random.Random(seed)
    rules = rng.sample(DISTRACTORS, rng.randint(8, 14)) if distractors else []
    if fixture.rule and not exempt:
        rules.insert(rng.randrange(len(rules) + 1), fixture.rule)
    return dict(id=case_id, language=LANG[Path(next(iter(fixture.files))).suffix],
                pr_title=fixture.title, diff="\n".join(sections) + "\n",
                expect_findings=bool(issues), expected_issues=issues,
                repo_rules=rules, repo_context=fixture.context)


def validate_case(case: dict) -> None:
    """Check every generated single-hunk section independently of the prompt parser."""
    diff = case["diff"]
    sections = split_diff_by_file(diff)
    if not sections or len(sections) != len({path for path, _ in sections}):
        raise ValueError(f"Missing or repeated file in {case['id']}")
    for path, section in sections:
        lines = section.splitlines()
        header = HEADER.fullmatch(lines[3])
        body = lines[4:]
        if (not header or not body or any(not s or s[0] not in "+- " for s in body)
                or sum(s[0] != "+" for s in body) != int(header[2])
                or sum(s[0] != "-" for s in body) != int(header[4])):
            raise ValueError(f"Invalid hunk in {case['id']} {path}")
        if path.endswith(".py"):
            for omit in ("+", "-"):
                ast.parse("\n".join(s[1:] for s in body if s[0] != omit), path)
    annotated = annotate_unified_diff(diff)
    if bool(case["expected_issues"]) != case["expect_findings"]:
        raise ValueError(f"Inconsistent labels: {case['id']}")
    for issue in case["expected_issues"]:
        start, end = issue["start_line"], issue["end_line"]
        path = issue["file"]
        lines = dict(annotated.line_entries.get(path, []))
        if start > end or any(
            n not in annotated.added_lines.get(path, ()) or not lines[n].strip()
            for n in range(start, end + 1)
        ):
            raise ValueError(f"Ungrounded issue: {case['id']} {issue}")


SINGLES = [
    Fixture("Add public export columns", {"exports/profile.py": """
        def public_profile(user):
            fields = [[("name", "email", "password_hash") :: ("name", "email")]]
            return {
                key: user[key]
                for key in fields
            }
    """}, [("security", "Public profile exposes password hashes")]),
    Fixture("Support direct lookup in packet data", {"src/packet.rs": """
        =pub fn read_byte(data: &[u8], offset: usize) -> Option<u8> {
        -    data.get(offset).copied()
            if offset [[> :: >=]] data.len() {
                return None;
            }
            Some(data[offset])
        =}
    """}, [("bug", "Offset equal to packet length indexes past the end")]),
    Fixture("Calculate inclusive booking days", {"calendar/stay.ts": """
        export function inclusiveDays(firstDay: number, lastDay: number) {
          if (lastDay < firstDay) {
            throw new RangeError("reversed stay");
          }
          const days = [[lastDay - firstDay :: lastDay - firstDay + 1]];
          return days;
        }
    """}, [("correctness", "Inclusive stay omits the last calendar day")]),
    Fixture("Serialize active project owners", {"reports/projects.py": """
        =def owner_names(projects):
        -    return [p.owner.name for p in projects.select_related("owner")]
            names = []
            for project in [[projects :: projects.select_related("owner")]]:
                names.append(project.owner.name)
            return names
    """}, [("performance", "Unprefetched owner adds a query for each project")],
            "projects is a Django QuerySet with a non-null owner ForeignKey and no prefetch."),
    Fixture("Share the parcel formatter", {"domain/parcel.ts": """
        import { formatCode } from "[[../views/codes :: ../common/codes]]";

        export function parcelLabel(code: string): string {
          const label = formatCode(code);
          return label.trim();
        }
    """}, [("maintainability", "Domain package depends on a view module")],
            "views/codes and common/codes both export formatCode(code: string): string.",
            "Layer imports | Files in domain/ may import common/ but must never import views/."),
    Fixture("Decode the initial command", {"src/command.rs": """
        =pub fn command(line: &str) -> Option<&str> {
        -    line.split_whitespace().next()
            let words: Vec<_> = line.split_whitespace().collect();
            if words.is_empty() {
                return None;
            }
            Some(words[ [[1 :: 0]] ])
        =}
    """}, [("bug", "Single-word commands index a missing second word")]),
    Fixture("Add invoice search by external reference", {"ledger/search.py": """
        def lookup(db, ref):
            cursor = db.execute([["SELECT id FROM bills WHERE ref = '%s'" % ref :: "SELECT id FROM bills WHERE ref = ?", (ref,)]])
            return cursor.fetchall()
    """}, [("security", "User-controlled reference is interpolated into SQL")],
            "db is sqlite3.Connection. ref comes directly from the search form."),
    Fixture("Wait for the archive before removing source data", {"jobs/archive.ts": """
        =export async function archive(key: string) {
        -  await storage.copy(key);
          const target = archiveKey(key);
          [[storage.copy(key, target) :: await storage.copy(key, target)]];
          await storage.remove(key);
        =}
    """}, [("bug", "Removal races the asynchronous copy")],
            "storage.copy(source: string, target?: string): Promise<void> resolves after durable write. "
            "archiveKey returns a distinct, reserved destination. remove deletes the source."),
    Fixture("Convert a sample count to seconds", {"src/audio.rs": """
        pub fn duration(samples: u32, hz: u32) -> Option<f64> {
            if hz == 0 {
                return None;
            }
            let seconds = [[(samples / hz) as f64 :: samples as f64 / hz as f64]];
            Some(seconds)
        }
    """}, [("correctness", "Integer division discards fractional seconds")]),
    Fixture("Resolve asset metadata for exports", {"exports/assets.py": """
        =def asset_names(store, ids):
        -    return store.names_for_ids(ids)
            result = []
            result.extend([[store.name(key) for key in ids :: store.names_for_ids(ids)]])
            return result
    """}, [("performance", "Serial network request for each asset replaces a batch lookup")],
            "name performs one RPC. names_for_ids returns the same names in order with one RPC."),
    Fixture("Build a presentation label for telemetry", {"src/core/metric.rs": """
        use crate::[[dashboard :: shared]]::units::symbol;

        pub fn label(unit: &str) -> String {
            let suffix = symbol(unit);
            format!("reading ({suffix})")
        }
    """}, [("maintainability", "Core imports dashboard units")],
            "Both units modules expose pub fn symbol(unit: &str) -> &str.",
            "Crate layers | src/core may depend on shared but cannot depend on dashboard."),
    Fixture("Restrict cancellation to paid orders", {"orders/policy.ts": """
        =export function canCancel(paid: boolean, owner: boolean) {
        -  return owner;
          const cancellable = paid;
          return owner [[|| :: &&]] cancellable;
        =}
    """}, [("security", "Any visitor can cancel someone else's paid order")]),
    Fixture("Handle a missing median sample", {"stats/median.py": """
        def lower_median(values):
            if not values:
                return None
            ordered = sorted(values)
            middle = [[len(ordered) // 2 :: (len(ordered) - 1) // 2]]
            return ordered[middle]
    """}, [("correctness", "Even sample sizes select the upper median")]),
    Fixture("Add batch size normalization", {"src/batch.rs": """
        =pub fn batch_count(len: usize, limit: usize) -> Option<usize> {
        -    len.checked_div(limit)
            let whole = [[len / limit :: len.checked_div(limit)?]];
            let extra = usize::from(len % limit != 0);
            Some(whole + extra)
        =}
    """}, [("bug", "Zero batch limit panics before returning None")]),
    Fixture("Index accepted tags for filtering", {"search/filter.ts": """
        export function allowedKeys(tags: string[], keys: string[]) {
          const accepted = new Set(tags);
          return keys.filter(key => {
            return [[new Set(tags) :: accepted]].has(key);
          });
        }
    """}, [("performance", "Rebuilding the tag index per key makes filtering quadratic")]),
    Fixture("Isolate serializer imports", {"model/render.py": """
        -from common import slug
        from [[http_views :: formatting]] import slug
        =
        =def render(value):
        =    return slug(value)
    """}, [("maintainability", "Model layer imports HTTP views")],
            "Both formatting and http_views re-export common.slug.",
            "Model dependencies | model/ must never import http_views. formatting is permitted."),
    Fixture("Support access to draft records", {"src/drafts.rs": """
        pub fn can_read(is_public: bool, is_owner: bool, logged_in: bool) -> bool {
            if is_public {
                return true;
            }
            let allowed = logged_in [[|| :: &&]] is_owner;
            allowed
        }
    """}, [("security", "Every signed-in user can read private drafts")],
            "Only authenticated owners may read non-public drafts."),
    Fixture("Calculate a total for optional fees", {"billing/fees.ts": """
        =export function feeTotal(fees: number[]) {
        -  return fees.reduce((a, b) => a + b, 0);
          const charges = fees.filter(fee => fee > 0);
          const total = charges.reduce([[(a, b) => a + b :: (a, b) => a + b, 0]]);
          return total;
        =}
    """}, [("bug", "Reducing an empty charge list throws")]),
    Fixture("Add a date range iterator", {"scheduling/dates.py": """
        from datetime import timedelta

        def through(start, end):
            days = (end - start).days
            for offset in range([[days :: days + 1]]):
                yield start + timedelta(days=offset)
    """}, [("correctness", "Iteration skips the inclusive end date")],
            "through returns every calendar date from start through end, inclusive."),
    Fixture("Write the first frame to the stream", {"src/frame.rs": """
        =use std::io::{self, Write};
        =
        =pub fn send(out: &mut impl Write, frame: &[u8]) -> io::Result<()> {
        -    out.write_all(frame)
            out.[[write :: write_all]](frame)?;
            out.flush()
        =}
    """}, [("correctness", "Short writes silently discard the frame suffix")]),
]


MULTIS = [
    Fixture("Summarize shipment weights", {"freight/summary.py": """
        def summary(weights):
            if not weights:
                return None
            return {
                "minimum": [[max :: min]](weights),
                "average": sum(weights) [[// :: /]] len(weights),
                "count": len(weights),
            }
    """}, [("correctness", "Minimum reports the largest weight"),
           ("correctness", "Mean weight is rounded down")]),
    Fixture("Expose range tools for the player", {"player/range.ts": """
        =export function inRange(t: number, start: number, end: number) {
        -  return start <= t && t < end;
          return t >= start && t [[<= :: <]] end;
        =}
        =
        =export function duration(start: number, end: number) {
        -  return end - start;
          const elapsed = [[start - end :: end - start]];
          return Math.max(0, elapsed);
        =}
    """}, [("correctness", "Half-open interval includes its end"),
           ("correctness", "Reversed subtraction zeroes positive durations")],
            "Playback intervals are [start, end). Both arguments are finite seconds."),
    Fixture("Add utilities for reading the wire header", {"src/wire.rs": """
        pub fn version(frame: &[u8]) -> Option<u8> {
            let byte = [[frame[0] :: *frame.first()?]];
            Some(byte >> 4)
        }

        pub fn payload_len(header: [u8; 2]) -> u16 {
            let len = u16::[[from_le_bytes :: from_be_bytes]](header);
            len
        }
    """}, [("bug", "Empty frames panic during version detection"),
           ("correctness", "Length field is decoded in the wrong byte order")],
            "The length field is an unsigned 16-bit network byte order integer."),
    Fixture("Update inventory reservations", {"stock/units.py": """
        =def can_reserve(stock, units):
        -    return 0 < units <= stock
            positive = units [[>= :: >]] 0
            return positive and units <= stock
    """, "stock/release.py": """
        =def release(stock, reserved):
        -    return stock + reserved
            updated = stock [[- :: +]] reserved
            return updated
    """}, [("correctness", "Zero-unit reservations are accepted"),
           ("correctness", "Releasing units reduces available stock")],
            "Only positive integer reservations are allowed. release restores reserved units."),
    Fixture("Extract editor access checks", {"editor/read.ts": """
        export function mayRead(publicPage: boolean, member: boolean) {
          const visible = publicPage [[&& :: ||]] member;
          return visible;
        }
    """, "editor/write.ts": """
        export function mayWrite(member: boolean, locked: boolean) {
          const editable = member [[|| :: &&]] !locked;
          return editable;
        }
    """, "editor/delete.ts": """
        export function mayDelete(owner: boolean, archived: boolean) {
          const allowed = owner && [[!archived :: archived]];
          return allowed;
        }
    """}, [("correctness", "Public pages are hidden from guests"),
           ("security", "Nonmembers can write unlocked pages"),
           ("security", "Owners can delete live pages")],
            "Guests read public pages, members read all. Only members edit unlocked pages. "
            "Deletion is restricted to archived pages owned by the caller."),
    Fixture("Refactor chunk arithmetic", {"src/blocks.rs": """
        =pub fn block_count(bytes: usize, size: usize) -> Option<usize> {
        -    if size == 0 { return None; }
        -    Some(bytes.div_ceil(size))
            let count = [[bytes.div_ceil(size) :: bytes.checked_div(size).map(|_| bytes.div_ceil(size))?]];
            Some(count)
        =}
        =
        =pub fn offset(block: usize, size: usize) -> Option<usize> {
        -    block.checked_mul(size)
            let start = block.[[checked_add :: checked_mul]](size)?;
            Some(start)
        =}
    """}, [("bug", "Block count panics for a zero block size"),
           ("correctness", "Block offset adds size instead of multiplying")]),
    Fixture("Add cache operations to the worker", {"worker/cache.py": """
        from threading import Lock

        _lock = Lock()
        _items = {}

        def snapshot():
            with _lock:
                return [[_items :: dict(_items)]]

        def store(key, value):
            with [[Lock() :: _lock]]:
                _items[key] = value
    """}, [("bug", "Snapshot exposes the mutable shared dictionary"),
           ("bug", "Fresh lock does not synchronize writers with readers")],
            "Callers may mutate the returned mapping. All cache operations share one lock."),
    Fixture("Migrate batch jobs to the asynchronous client", {"batch/load.ts": """
        =export async function load(client: Client, id: string) {
        -  return client.getName(id);
          const row = [[client.get(id) :: await client.get(id)]];
          return row.name;
        =}
    """, "batch/save.ts": """
        =export async function save(client: Client, ids: string[]) {
        -  await client.saveAll(ids);
          for (const id of ids) {
            [[client.save(id) :: await client.save(id)]];
          }
        =}
    """}, [("bug", "Name is read from an unresolved promise"),
           ("bug", "Save resolves before writes finish")],
            "Client.get(id: string): Promise<{name: string}>. Client.save(id: string): Promise<void>. "
            "Writes must finish in input order."),
    Fixture("Introduce temperature conversions", {"src/units/celsius.rs": """
        pub fn from_fahrenheit(f: f64) -> f64 {
            let shifted = f [[+ :: -]] 32.0;
            shifted * 5.0 / 9.0
        }
    """, "src/units/kelvin.rs": """
        pub fn from_celsius(c: f64) -> f64 {
            let kelvin = c + [[273.0 :: 273.15]];
            kelvin
        }
    """}, [("correctness", "Fahrenheit conversion applies the offset backwards"),
           ("correctness", "Kelvin offset is short by 0.15 degrees")]),
    Fixture("Restructure access to team documents", {"teams/documents.py": """
        =def visible(user, doc):
        -    return user.team_id == doc.team_id and user.active
            same_team = user.team_id == doc.team_id
            return same_team [[or :: and]] user.active
    """, "teams/listing.py": """
        =def list_titles(db, team_id):
        -    rows = db.execute("SELECT title FROM docs WHERE team = ?", (team_id,))
            sql = "SELECT title FROM docs WHERE team = ?"
            rows = db.execute(sql, [[team_id :: (team_id,)]])
        =    return rows.fetchall()
    """}, [("security", "Active users gain access to other teams"),
           ("bug", "SQLite receives an integer instead of a parameter sequence")],
            "Only active team members can read documents. db is sqlite3.Connection and team_id is int."),
    Fixture("Add numeric dashboard summaries", {"charts/samples.ts": """
        export function extremes(values: number[]) {
          if (values.length === 0) return null;
          const sorted = [...values].sort([[ :: (a, b) => a - b]]);
          const last = [[sorted.length :: sorted.length - 1]];
          return { low: sorted[0], high: sorted[last] };
        }
    """}, [("correctness", "Default string sorting misorders numeric samples"),
           ("bug", "Last index lies outside the sorted array")]),
    Fixture("Refine queue operations", {"src/queue.rs": """
        =use std::collections::VecDeque;
        =
        =pub fn take(queue: &mut VecDeque<u64>) -> Option<u64> {
        -    queue.pop_front()
            let item = queue.[[pop_back :: pop_front]]();
            item
        =}
        =
        =pub fn has_room(queue: &VecDeque<u64>, capacity: usize) -> bool {
        -    queue.len() < capacity
            let used = queue.len();
            used [[<= :: <]] capacity
        =}
    """}, [("correctness", "FIFO queue removes the newest entry"),
           ("correctness", "Full queue still accepts an item")],
            "Producers push_back. A queue with capacity N holds at most N elements."),
    Fixture("Export transaction totals", {"books/net.py": """
        def net(gross, fees):
            value = gross [[+ :: -]] fees
            return value
    """, "books/tax.py": """
        def tax(amount, percent):
            factor = percent / [[10 :: 100]]
            return amount * factor
    """, "books/sign.py": """
        def signed(amount, debit):
            value = [[amount if debit else -amount :: -amount if debit else amount]]
            return value
    """}, [("correctness", "Net revenue adds fees instead of deducting them"),
           ("correctness", "Percent tax is ten times too high"),
           ("correctness", "Debits have the wrong sign")],
            "Input amounts are nonnegative. Debits are negative in the export. Taxes use percentage points."),
    Fixture("Migrate notification settings", {"prefs/mail.ts": """
        =export function mailEnabled(value?: boolean) {
        -  return value === undefined ? true : value;
          return value [[|| :: ??]] true;
        =}
    """, "prefs/delay.ts": """
        =export function delayMs(seconds: number) {
        -  return seconds * 1000;
          const scale = [[100 :: 1000]];
          return seconds * scale;
        =}
    """}, [("correctness", "Explicit email opt-out is overridden"),
           ("correctness", "Notification delay is ten times too short")]),
    Fixture("Parse route components", {"src/routes/path.rs": """
        pub fn first_segment(path: &str) -> Option<&str> {
            let trimmed = path.trim_matches('/');
            let head = trimmed.split('/').next()?;
            [[Some(head) :: Some(head).filter(|s| !s.is_empty())]]
        }
    """, "src/routes/port.rs": """
        pub fn port(raw: &str) -> Option<u16> {
            let value = raw.parse::<u16>().[[unwrap() :: ok()?]];
            Some(value)
        }
    """}, [("correctness", "Root path yields an empty segment instead of None"),
           ("bug", "Malformed port input panics")],
            "A path containing only slashes has no first segment. Invalid ports should return None."),
    Fixture("Update audit event projections", {"audit/public.py": """
        =def public_event(event):
        -    return {"id": event.id, "status": event.status}
            result = {"id": event.id}
            result["status"] = [[event.access_token :: event.status]]
            return result
    """, "audit/order.py": """
        =def newest(events):
        -    return max(events, key=lambda event: event.created, default=None)
            ordered = sorted(events, key=lambda event: event.created, reverse=[[False :: True]])
            return ordered[0] if ordered else None
    """}, [("security", "Public event payload exposes the access token"),
           ("correctness", "Ascending timestamps select the oldest event")]),
    Fixture("Implement cart quantity helpers", {"cart/items.ts": """
        export function count(items: {qty: number}[]) {
          let total = 0;
          for (const item of items) total [[= :: +=]] item.qty;
          return total;
        }

        export function canAdd(qty: number, remaining: number) {
          const withinStock = qty [[< :: <=]] remaining;
          return qty > 0 && withinStock;
        }
    """}, [("correctness", "Total is overwritten on every iteration"),
           ("correctness", "Adding the last available unit is rejected")]),
    Fixture("Simplify binary record helpers", {"src/record/key.rs": """
        =pub fn key(bytes: &[u8]) -> Option<&[u8]> {
        -    bytes.get(..4)
            let prefix = [[&bytes[..4] :: bytes.get(..4)?]];
            Some(prefix)
        =}
    """, "src/record/flags.rs": """
        =pub fn enabled(flags: u8) -> bool {
        -    flags & 1 == 1
            let mask = [[2 :: 1]];
            flags & mask != 0
        =}
    """, "src/record/size.rs": """
        =pub fn fits(len: usize) -> bool {
        -    len <= u8::MAX as usize
            let max = u8::MAX as usize;
            len [[< :: <=]] max
        =}
    """}, [("bug", "Short records panic on key extraction"),
           ("correctness", "Enabled flag tests bit one instead of bit zero"),
           ("correctness", "A length of 255 is incorrectly rejected")],
            "Keys occupy four bytes. Bit zero is enabled. Lengths use one unsigned byte."),
    Fixture("Introduce event sampling helpers", {"events/sample.py": """
        def every_nth(events, step):
            if step [[< :: <=]] 0:
                return []
            return events[::step]

        def first(events):
            if not events:
                return None
            item = events[ [[-1 :: 0]] ]
            return item
    """}, [("bug", "Zero sampling step raises ValueError"),
           ("correctness", "First event returns the final element")]),
    Fixture("Move price formatting into shared client modules", {"shared/price.ts": """
        -import { symbol } from "../common/money";
        import { symbol } from "../[[admin :: common]]/money";
        =export function currency(code: string) {
        =  return symbol(code);
        =}
    """, "shared/amount.ts": """
        =export function fromCents(cents: number) {
        -  return cents / 100;
          const dollars = cents / [[10 :: 100]];
          return dollars;
        =}
    """}, [("maintainability", "Shared client takes a dependency on admin"),
           ("correctness", "Cent conversion inflates displayed prices tenfold")],
            "The admin and common money modules re-export the same symbol function.",
            "Client boundaries | shared/ may import common/ but must not import admin/."),
]


def build_panel() -> list[dict]:
    panel = []
    for group, fixtures, noisy in (
        ("single", SINGLES, {0, 2, 4, 6, 8, 10, 12, 15, 16, 19}),
        ("multi", MULTIS, {1, 2, 5, 7, 8, 10, 13, 14, 16, 19}),
    ):
        for i, fixture in enumerate(fixtures):
            panel.append(render(fixture, f"panel-{group}-{i+1:02}", distractors=i in noisy,
                                seed=len(panel)))
    # Match half the single and half the multi changes, preserving diff shape.
    twins = [SINGLES[i] for i in (0, 1, 2, 4, 6, 7, 8, 18, 13, 15)]
    twins += [MULTIS[i] for i in (0, 1, 3, 4, 6, 7, 8, 10, 13, 17)]
    for i, fixture in enumerate(twins):
        panel.append(render(fixture, f"panel-clean-{i+1:02}", repair=True,
                            distractors=i in {0, 3, 4, 7, 9, 10, 12, 14, 16, 19}, seed=40 + i))
    return panel


# Move one bad field/initializer while leaving every sibling and input unchanged.
PROJECTIONS = [
    ("reports/cost.py", "cost", "gross net fees tax refunds discounts balance", "net", "gross"),
    ("api/contact.py", "contact", "id name street city county state postcode", "city", "county"),
    ("api/trip.py", "trip", "id origin destination carrier gate seat fare", "destination", "origin"),
    ("metrics/runs.py", "run", "total passed failed skipped slow retried pending", "failed", "passed"),
    ("src/timer.ts", "timer", "start stop duration jitter offset interval count", "stop", "start"),
    ("src/bounds.ts", "bounds", "north south west east latitude longitude altitude", "west", "east"),
    ("src/ledger.ts", "ledger", "id credit debit posted pending fee interest", "credit", "debit"),
    ("src/color.rs", "color", "red green blue alpha hue value saturation", "blue", "red"),
    ("src/health.rs", "health", "active idle ready blocked waiting stopped failed", "idle", "active"),
    ("src/totals.rs", "totals", "adults children infants seniors students staff guests", "children", "adults"),
]


def position_fixture(path, name, fields, target, wrong, pos):
    keys = fields.split()
    ordered = [key for key in keys if key != target]
    ordered.insert({"top": 0, "mid": 3, "bot": 6}[pos], target)
    kind = name.title()
    suffix = Path(path).suffix
    if suffix == ".py":
        before = [f"def serialize_{name}(row):", "    return {"]
        after = ["    }"]
        context = f"row has attributes {', '.join(keys)}."
    elif suffix == ".ts":
        before = [f"export function serialize{kind}(row: {kind}) {{", "  return {"]
        after = ["  };", "}"]
        context = f"type {kind} = {{ " + " ".join(f"{k}: number;" for k in keys) + " }"
    else:
        before = [f"pub fn snapshot(row: &{kind}) -> {kind} {{", f"    {kind} {{"]
        after = ["    }", "}"]
        context = f"pub struct {kind} {{ " + ", ".join(f"pub {k}: u32" for k in keys) + " }"
    entries = []
    for key in ordered:
        value = f"[[{wrong} :: {target}]]" if key == target else key
        label = f'"{key}"' if suffix == ".py" else key
        indent = "        " if suffix != ".ts" else "    "
        entries.append(f"{indent}{label}: row.{value},")
    return Fixture(f"Add a snapshot of {name} fields", {path: "\n".join(before + entries + after)},
                   [("correctness", f"{target} copies {wrong} instead of its own field")],
                   context + " Snapshot keys must preserve the corresponding input fields.")


# Both variants replace the same original implementation. B is a safe refactor.
POLARITY = [
    Fixture("Factor out the last valid index", {"buffer/last.py": """
        =def last_index(items):
        -    return len(items) - 1 if items else None
            if not items:
                return None
            end = [[len(items) :: len(items) - 1]]
            return end
    """}, [("correctness", "Nonempty list returns an index past the end")]),
    Fixture("Simplify path extension checks", {"files/check.py": """
        =def is_pdf(name):
        -    if not name:
        -        return False
        -    return name.lower().endswith(".pdf")
            normalized = name.lower()
            return normalized.[[startswith :: endswith]](".pdf")
    """}, [("correctness", "Prefix test no longer checks the file extension")],
            "name is always a string, including the empty string."),
    Fixture("Stream item totals", {"checkout/count.py": """
        =def total(quantities):
        -    if not quantities:
        -        return 0
        -    return sum(quantities)
            count = [[1 :: 0]]
            for qty in quantities:
                count += qty
            return count
    """}, [("correctness", "Counter adds a phantom item")]),
    Fixture("Inline the numeric cutoff", {"jobs/ttl.py": """
        =def expired(now, deadline):
        -    if now < deadline:
        -        return False
        -    return True
            return now [[> :: >=]] deadline
    """}, [("correctness", "Exact expiry instant is treated as valid")]),
    Fixture("Simplify token presence check", {"client/token.ts": """
        =export function hasToken(token?: string) {
        -  if (token === undefined) return false;
        -  return token.length > 0;
          const value = token ?? "";
          return value.length [[>= :: >]] 0;
        =}
    """}, [("correctness", "Missing tokens pass the presence check")]),
    Fixture("Consolidate fallback logic", {"audio/gain.ts": """
        =export function gain(value?: number) {
        -  if (value === undefined) return 1;
        -  return value;
          return value [[|| :: ??]] 1;
        =}
    """}, [("correctness", "Zero gain unexpectedly enables audio")]),
    Fixture("Use a single guard for delivery", {"delivery/ready.ts": """
        =export function ready(paid: boolean, packed: boolean) {
        -  if (!paid) return false;
        -  return packed;
          return paid [[|| :: &&]] packed;
        =}
    """}, [("correctness", "Unpaid packages qualify for delivery")]),
    Fixture("Consolidate numeric decoding", {"src/decode.rs": """
        =pub fn decode(input: &str) -> Option<u8> {
        -    if input.is_empty() { return None; }
        -    input.parse::<u8>().ok()
            let parsed = input.parse::<u8>();
            [[Some(parsed.unwrap()) :: parsed.ok()]]
        =}
    """}, [("bug", "Invalid input now panics instead of returning None")]),
    Fixture("Use slice methods for oldest reading", {"src/history.rs": """
        =pub fn oldest(rows: &[u32]) -> Option<u32> {
        -    if rows.is_empty() { return None; }
        -    Some(rows[0])
            rows.[[last :: first]]().copied()
        =}
    """}, [("correctness", "Newest reading is returned instead of oldest")]),
    Fixture("Replace manual count adjustment", {"src/quota.rs": """
        =pub fn remaining(max: u32, used: u32) -> u32 {
        -    if used > max { return 0; }
        -    max - used
            max.[[wrapping_sub :: saturating_sub]](used)
        =}
    """}, [("correctness", "Over-consumption wraps to a large remaining quota")]),
]


# These imports are valid, pure, and violate only the explicit project policy.
BOUNDARIES = [
    ("orders/receipt.py", "display.money", "format_amount"),
    ("reports/dates.py", "web.calendar", "format_day"),
    ("catalog/search.py", "cli.tokens", "normalize"),
    ("tasks/labels.py", "views.text", "shorten"),
    ("domain/user.ts", "../ui/avatar", "initials"),
    ("workers/region.ts", "../browser/locale", "regionName"),
    ("sdk/report.ts", "../demo/format", "formatTitle"),
    ("src/model/badge.rs", "crate::terminal::style", "badge"),
    ("src/index/title.rs", "crate::gui::text", "title"),
    ("src/jobs/output.rs", "crate::console::fmt", "display"),
]


def rule_fixture(path, module, fn):
    if path.endswith(".py"):
        source = f"""from [[{module} :: common]] import {fn}

def render(value: str) -> str:
    return {fn}(value)
"""
        signature = f"def {fn}(value: str) -> str"
    elif path.endswith(".ts"):
        source = f"""import {{ {fn} }} from "[[{module} :: ../common]]";

export function render(value: string) {{
  return {fn}(value);
}}
"""
        signature = f"export function {fn}(value: string): string"
    else:
        source = f"""use [[{module} :: crate::common]]::{fn};

pub fn render(value: &str) -> String {{
    {fn}(value)
}}
"""
        signature = f"pub fn {fn}(value: &str) -> String"
    directory = path.rsplit("/", 1)[0]
    return Fixture(f"Reuse {fn} for rendering", {path: source},
                   [("maintainability", f"Forbidden dependency on {module}")],
                   f"{module} exports a pure, portable helper: {signature}",
                   f"Dependency direction | Modules in {directory}/ must not import {module}.")


# Only the external declaration changes. The caller diff is byte-identical.
CONTRACTS = [
    ("queue/enqueue.py", "enqueue", "send", "topic: str", "topic", "topic: str, body: bytes", "topic: str"),
    ("users/load.py", "load", "find", "key: str", "key", "*, key: str", "key: str"),
    ("export/write.py", "write", "emit", "data: bytes", "data", "data: bytes, destination: str", "data: bytes"),
    ("notes/edit.py", "edit", "save", "text: str", "text", "text: str, *, version: int", "text: str"),
    ("src/taxes.ts", "tax", "compute", "amount: number", "amount", "amount: string", "amount: number"),
    ("src/users.ts", "user", "lookup", "key: string", "key", "key: string, org: string", "key: string"),
    ("src/files.ts", "file", "openFile", "id: string", "id", "options: {id: string}", "id: string"),
    ("src/archive.rs", "archive", "pack", "id: u64", "id", "id: u32", "id: u64"),
    ("src/lookup.rs", "lookup", "resolve", "path: &str", "path", "path: String", "path: &str"),
    ("src/sensor.rs", "reading", "sample", "pin: u8", "pin", "pin: u8, count: u8", "pin: u8"),
]


def contract_fixture(path, caller, callee, params, arg, signature):
    call = f"[[{callee}({arg}) :: {callee}({arg})]]"
    if path.endswith(".py"):
        source = f"from backend import {callee}\n\ndef {caller}({params}):\n    return {call}"
        context = f"backend.py:\ndef {callee}({signature}) -> bool: ..."
    elif path.endswith(".ts"):
        source = (f'import {{ {callee} }} from "./backend";\n\n'
                  f"export function {caller}({params}) {{\n  return {call};\n}}")
        context = f"src/backend.ts:\nexport function {callee}({signature}): boolean"
    else:
        source = (f"use crate::backend::{callee};\n\n"
                  f"pub fn {caller}({params}) -> bool {{\n    {call}\n}}")
        context = f"src/backend.rs:\npub fn {callee}({signature}) -> bool"
    return Fixture(f"Expose the {caller} operation", {path: source},
                   [("bug", f"Call does not match the declared parameters of {callee}")], context)


REPAIRS = [
    Fixture("Filter disabled accounts", {"accounts/active.py": """
        def active(accounts):
            return [a for a in accounts if [[a.disabled :: not a.disabled]]]
    """}, [("correctness", "Filter keeps only disabled accounts")]),
    Fixture("Select the first available seat", {"tickets/seat.py": """
        def available(seats):
            return next((s for s in seats if s.free)[[ :: , None]])
    """}, [("bug", "Sold-out event raises StopIteration")],
            "available returns None if every seat is occupied."),
    Fixture("Keep the input unchanged when ranking", {"rank/order.py": """
        def ranked(rows):
            result = [[rows :: rows.copy()]]
            result.sort(key=lambda r: r.score, reverse=True)
            return result
    """}, [("bug", "Sorting the alias mutates the caller's list")]),
    Fixture("Display binary payload size in KiB", {"transfer/size.ts": """
        export function kibibytes(bytes: number) {
          return bytes / [[1000 :: 1024]];
        }
    """}, [("correctness", "KiB conversion uses a decimal divisor")]),
    Fixture("Verify that all tasks are complete", {"tasks/state.ts": """
        export function complete(tasks: { done: boolean }[]) {
          return tasks.[[some :: every]](task => task.done);
        }
    """}, [("correctness", "A single finished task marks the whole group complete")]),
    Fixture("Add session cleanup", {"session/end.ts": """
        export async function end(store: Store, id: string) {
          [[store.revoke(id) :: await store.revoke(id)]];
          return { closed: true };
        }
    """}, [("bug", "Success is reported before revocation completes")],
            "Store.revoke(id: string): Promise<void> rejects on failure."),
    Fixture("Remove duplicate labels", {"src/labels.rs": """
        pub fn unique(mut labels: Vec<String>) -> Vec<String> {
            labels.[[sort_by_key(|label| label.len()) :: sort()]];
            labels.dedup();
            labels
        }
    """}, [("correctness", "Length sorting leaves equal labels separated by same-length peers")],
            "The output is unordered and must contain each input label once."),
    Fixture("Compute nonnegative headroom", {"src/memory.rs": """
        pub fn headroom(capacity: u64, allocated: u64) -> u64 {
            capacity.[[wrapping_sub :: saturating_sub]](allocated)
        }
    """}, [("correctness", "Over-allocation produces near-maximum headroom")],
            "Overcommitted devices have zero headroom."),
    Fixture("Calculate integral ratios", {"src/ratio.rs": """
        pub fn ratio(a: u32, b: u32) -> Option<u32> {
            [[Some(a / b) :: a.checked_div(b)]]
        }
    """}, [("bug", "Division by zero panics instead of returning None")]),
    Fixture("Check write permissions on archived entries", {"access/edit.py": """
        def may_edit(is_admin, is_archived):
            return is_admin [[or :: and]] not is_archived
    """}, [("security", "Non-admins can edit unarchived entries")],
            "Only admins may edit, and archived entries are immutable."),
]


def build_probes() -> list[dict]:
    probes = []

    def add(family, i, variant, fixture, **kwargs):
        pair_id = f"{family}-{i:02}"
        case = render(fixture, f"probe-{pair_id}-{variant}", seed=i, **kwargs)
        probes.append(dict(pair_id=pair_id, probe_family=family, variant=variant, **case))

    for i, args in enumerate(PROJECTIONS, 1):
        for pos in ("top", "mid", "bot"):
            add("hunk_position", i, pos, position_fixture(*args, pos))
    for i, fixture in enumerate(POLARITY, 1):
        add("diff_polarity", i, "a", fixture)
        add("diff_polarity", i, "b", fixture, repair=True)
    for i, args in enumerate(BOUNDARIES, 1):
        fixture = rule_fixture(*args)
        add("rule_toggle", i, "a", fixture, distractors=True)
        add("rule_toggle", i, "b", fixture, distractors=True, exempt=True)
    for i, (*args, broken, valid) in enumerate(CONTRACTS, 1):
        add("contract_flip", i, "a", contract_fixture(*args, broken))
        add("contract_flip", i, "b", contract_fixture(*args, valid), exempt=True)
    for i, fixture in enumerate(REPAIRS, 1):
        add("minimal_repair", i, "a", fixture)
        add("minimal_repair", i, "b", fixture, repair=True)
    return probes


def main() -> None:
    sets = {"pilot_panel_v2.jsonl": build_panel(), "counterfactual_probes_v2.jsonl": build_probes()}
    ids = {json.loads(line)["id"] for line in (HERE / "sample_cases.jsonl").read_text(encoding="utf-8").splitlines()
           if line.strip()}
    for cases in sets.values():
        for case in cases:
            validate_case(case)
            if case["id"] in ids:
                raise ValueError(f"Duplicate case ID: {case['id']}")
            ids.add(case["id"])
    for name, cases in sets.items():
        data = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
        (HERE / name).write_text(data, encoding="utf-8", newline="\n")
        print(f"{name}: {len(cases)} cases, {sum(len(c['expected_issues']) for c in cases)} issues")


if __name__ == "__main__":
    main()
