"""Mine forward first-parent diffs. Never check out or execute upstream code."""
from __future__ import annotations

import hashlib
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby

from .diff_formatter import annotate_unified_diff

LANG = {"py": "Python", "ts": "TypeScript", "rs": "Rust", "go": "Go"}


@dataclass(frozen=True)
class Origin:
    repo: str
    head: str
    pattern: str
    notice: str = "LICENSE"
    spdx: str = "MIT"


ORIGINS = {
    "train": {
        "py": Origin("pytest-dev/pytest", "496196b15c2c115899044353e053f1c159d8c65b", "src/_pytest/*.py"),
        "ts": Origin("vitejs/vite", "ce4c8d4537285311e0ea5bb8d1c53df9fd779881", "packages/vite/src/*.ts"),
        "rs": Origin("tokio-rs/tokio", "b1f40f4356c7f7be0e1959f992608d2058a76deb", "tokio*/src/*.rs"),
        "go": Origin("gofiber/fiber", "f26d9b1d4e6383e31cd03e9a387fd83008da10ad", "*.go"),
    },
    "val": {
        "py": Origin("pallets/flask", "cc66213e579d6b35d9951c21b685d0078f373c44", "src/flask/*.py",
                     "LICENSE.rst", "BSD-3-Clause"),
        "ts": Origin("vuejs/core", "9617dd4b2abc07a5dc40de6e5b759e851b4d0da1", "packages/*/src/*.ts"),
        "rs": Origin("tokio-rs/axum", "2aadf4bfd07bd5e234279716a525a45ba17db8b3", "axum/src/*.rs",
                     "axum/LICENSE"),
        "go": Origin("gin-gonic/gin", "51aea73ba0f125f6cacc3b4b695efdf21d9c634f", "*.go"),
    },
}


# Pin the complete notice, including the copyright holder. Some projects
# revised their copyright years during the selected first-parent history.
NOTICE_HASHES = {
    "pytest-dev/pytest": {"7898b9b164d4f93fd9a562fd0f592935518b48c4745303964110eb7f7fe64faf",
                          "4be38574daf05665b6194e4fd84c5ef6ce7c3a2810308a5222d5cdffc2d04d18",
                          "a1ebce15afc7b5cf98c7c6de512d1959d4bf61db8c6bf2f111286d483b40a997",
                          "ca836a5f9ecca3b2f350230faa20a48fb8b145653b5568d784862df864706b9b",
                          "c328a209779785be13eef208e0e22d20cf0a5f5e2a4848a93565b19ea8e969e5"},
    "vitejs/vite": {"29b68325fe026047d13e187b44c33b2acacf7dc647dec4583702e59f235e13b5"},
    "tokio-rs/tokio": {"898b1ae9821e98daf8964c8d6c7f61641f5f5aa78ad500020771c0939ee0dea1",
                       "d4ecf952201c14fd13203c2aa64dee75d81271e3d7e3ca0e8aa0e59b9aeeb9c6",
                       "697fc7385b1b0593f77d00db6e3ae8c146c2ccef505c4f09327bbedf952bfe35"},
    "gofiber/fiber": {"6dd0d5661d8e70c1b37802528b913a2b6f767821ad8c5a674390215edb5ca6be",
                      "197f3cd20cb9b47871b4a16029a55c5eb49cd30314866e2f3e58c01fd8caabe3",
                      "d8a8f04a8acebb690577d78c4a5f92132c291d08cddea4aabb6beb97ba01f732"},
    "pallets/flask": {"489a8e1108509ed98a37bb983e11e0f7e1d31f0bd8f99a79c8448e7ff37d07ea"},
    "vuejs/core": {"1bb85cc9b13b81ef41c81c51866172fc345e0503c86726a6755b796590b70175"},
    "tokio-rs/axum": {"c14b6ed9d732322af9bae1551f6ca373b3893d7ce6e9d46429fc378478d00dfb"},
    "gin-gonic/gin": {"03458b6d5828e1be1127ca2adf122572eb574fc47b56190c3b38203b8b2a98d0"},
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def history(origin, cache):
    path = cache / origin.repo.split("/")[1]
    if not (path / ".git").exists():
        path.mkdir(exist_ok=True, parents=True)
        git(path, "init", "-q")
    if subprocess.run(["git", "-C", path, "cat-file", "-e", origin.head],
                      stderr=subprocess.DEVNULL).returncode:
        git(path, "fetch", "--no-tags", "--depth=3200",
            f"https://github.com/{origin.repo}.git", origin.head)
    return path


def license_ok(text, spdx):
    body = " ".join(text.lower().split())
    expected = {
        "MIT": ["permission is hereby granted, free of charge", "copies or substantial portions",
                "the software is provided \"as is\"", "noninfringement"],
        "BSD-3-Clause": ["redistribution and use in source and binary forms",
                         "neither the name", "this software is provided", "consequential damages"],
    }
    return spdx in expected and "copyright" in body and all(s in body for s in expected[spdx])


@lru_cache
def parser(ext):
    import tree_sitter as ts
    import tree_sitter_python
    import tree_sitter_typescript
    import tree_sitter_go
    import tree_sitter_rust

    grammar = {"py": tree_sitter_python.language, "ts": tree_sitter_typescript.language_typescript,
               "go": tree_sitter_go.language, "rs": tree_sitter_rust.language}[ext]
    return ts.Parser(ts.Language(grammar()))


def nodes(node, bounds=None):
    if bounds and (node.end_point.row + 1 < bounds[0] or node.start_point.row + 1 > bounds[1]):
        return
    yield node
    for child in node.named_children:
        yield from nodes(child, bounds)


@dataclass
class Change:
    patch: str
    files: dict[str, str]
    meta: dict
    findings: list
    summary: str
    policy: str | None = None


def patches(origin, repo):
    log = git(repo, "-c", "diff.algorithm=myers", "log", "--first-parent", "--diff-merges=first-parent",
              "--no-renames", "--no-color", "--diff-filter=M", "-p", "-U3", "--full-index",
              "--format=%x00%H %ct", "-1800", origin.head, "--", origin.pattern)
    for record in log.split(b"\x00")[1:]:
        header, *sections = record.split(b"diff --git ")
        commit, stamp = header.split()[:2]
        if int(stamp) >= 1667260800:
            continue
        for section in sections:
            if not 260 <= len(section) <= 3100 or b"\\ No newline" in section:
                continue
            try:
                patch = "diff --git " + section.decode().replace("\r\n", "\n").rstrip("\n") + "\n"
            except UnicodeError:
                continue
            match = re.search(r"^index (\w{40})\.\.(\w{40}) \d+\n--- a/([\w./-]+)\n\+\+\+ b/\3\n", patch, re.M)
            if not match or re.search(r"(?i)(?:_test\.go|/tests?/|__tests__|vendor/|generated|\.spec\.ts|<\|im_|\x60{3})", patch):
                continue
            if any(not re.match(r"@@ -\d+,\d+ \+\d+,\d+ @@", h) for h in patch.splitlines() if h.startswith("@@")):
                continue
            yield commit.decode(), match[1], match[2], match[3], patch


class Blobs:
    def __init__(self, repo):
        self.process = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    @lru_cache(maxsize=64)
    def read(self, ref):
        p = self.process
        p.stdin.write((ref + "\n").encode())
        p.stdin.flush()
        header = p.stdout.readline().split()
        if header[-1] == b"missing":
            return ""
        data = p.stdout.read(int(header[-1]) + 1)
        return data[:-1].decode().replace("\r\n", "\n")

    def close(self):
        self.process.stdin.close()
        self.process.wait()
        self.process.stdout.close()
        self.read.cache_clear()


def verify_patch(patch, before, after):
    """Replay both sides at their declared positions, including omitted regions."""
    old, new = before.splitlines(), after.splitlines()
    i = j = 0
    for line in patch.splitlines()[4:]:
        if line.startswith("@@"):
            a, b = map(int, re.match(r"@@ -(\d+),\d+ \+(\d+),", line).groups())
            if old[i:a-1] != new[j:b-1]:
                return False
            i, j = a - 1, b - 1
        else:
            if line[0] != "+":
                if old[i] != line[1:]:
                    return False
                i += 1
            if line[0] != "-":
                if new[j] != line[1:]:
                    return False
                j += 1
    return old[i:] == new[j:]


def sites(root, added, visible):
    """Find real call sites and lexical uses with a visible local binding."""
    calls, uses = [], []
    bindings = {}
    for n in nodes(root, (min(visible), max(visible))):
        line = n.start_point.row + 1
        if line not in visible or n.end_point.row > line + 30:
            continue
        if n.type in ("call", "call_expression") and line in added:
            fn = n.child_by_field_name("function")
            if fn and re.fullmatch(rb"[\w.]+", fn.text) and len(fn.text) > 2:
                calls.append((line, fn.text.decode()))
        if n.type != "identifier" or not re.fullmatch(rb"[a-z][a-zA-Z0-9_]{1,30}", n.text):
            continue
        parent = n.parent
        scope = parent
        while scope and scope.type not in ("function_definition", "function_declaration", "function_item",
                                          "method_declaration", "method_definition", "arrow_function"):
            scope = scope.parent
        if not scope:
            continue
        key = scope.start_byte, n.text
        if parent.type in ("parameters", "required_parameter", "parameter", "parameter_declaration",
                           "typed_parameter", "let_declaration", "assignment", "variable_declarator",
                           "expression_list") and parent.named_children[0] == n:
            if parent.type != "expression_list" or (parent.parent.type == "short_var_declaration"
                                                     and parent.parent.named_children[0] == parent):
                bindings[key] = line
        elif line in added and bindings.get(key, line) < line and parent.type in (
            "arguments", "argument_list", "return_statement", "binary_expression", "binary_operator",
            "subscript", "index_expression", "member_expression", "field_expression", "attribute",
            "selector_expression", "unary_expression", "comparison_operator", "reference_expression",
            "expression_list",
        ):
            if parent.type in ("member_expression", "attribute", "selector_expression") and parent.named_children[0] != n:
                continue
            uses.append((line, n.start_point.column, n.text.decode(), bindings[key]))
    return calls, uses


def mutations(ext, tree, code, added, visible, uses, source, rng):
    """One AST-local edit, with the exact upstream line as its repair."""
    for line, col, var, binding in uses:
        camel = ext in ("ts", "go")
        candidates = [var[:-1] if var.endswith("s") else var + "s",
                      var + ("Value" if camel else "_value"),
                      "new" + var[0].upper() + var[1:] if camel else "new_" + var,
                      var + ("ID" if camel else "_id"), var + ("Data" if camel else "_data")]
        rng.shuffle(candidates)
        typo = next((s for s in candidates if s not in source and len(s) > 2), None)
        raw = code[line-1]
        if typo and raw.isascii():
            yield ("unbound-reference", line, raw[:col] + typo + raw[col+len(var):],
                   f"Unbound {typo} reference",
                   f"Line {binding} binds {var}, but this expression uses {typo}, "
                   f"which has no definition in the module. Use {var} here.")

    for node in nodes(tree, (min(added), max(added))):
        line = node.start_point.row + 1
        if line not in added or node.end_point.row + 1 != line or not code[line-1].isascii():
            continue
        raw = code[line-1]
        start, end = node.start_point.column, node.end_point.column
        expr = raw[start:end]
        if len(expr) > 110:
            continue
        left, right = raw[:start], raw[end:]
        if node.type in ("call", "call_expression"):
            fn = node.child_by_field_name("function")
            args = node.child_by_field_name("arguments")
            apis = {"py": [b"len", b"isinstance", b"hasattr", b"getattr"], "go": [b"len", b"cap"],
                    "rs": [b"Ok", b"Err", b"Some"], "ts": []}
            if fn and fn.text in apis[ext] and args and args.named_child_count:
                api = fn.text.decode()
                if re.search(rf"\b(def|func|fn) {api}\b", source):
                    continue
                yield ("missing-arguments", line, left + api + "()" + right,
                       f"Missing arguments to {api}",
                       f"{api} requires an argument. The empty call cannot produce the expected value. "
                       f"Restore the arguments in {expr}.")
        if node.type == "return_statement" and ext in ("py", "ts") and expr.startswith("return "):
            value = expr[7:].rstrip(";")
            if (not left.strip() and node.named_child_count == 1 and value
                    and node.named_children[0].type not in ("object", "dictionary", "yield", "await_expression")
                    and (re.match(r"^[\w. '\"+-]+$", value) or
                         any(i in visible and re.search(r"\breturn | -> |\): \w+", code[i-1])
                             for i in range(max(1, line-8), line)))):
                yield ("lost-return", line, left + expr[7:] + right, "Discarded return value",
                       f"The expression {value} is evaluated and discarded. Execution falls through "
                       "instead of returning its value to the caller. Restore the return here.")
        if node.type == "await_expression" and node.parent.type not in ("return_statement", "arrow_function"):
            if ext == "ts" and expr.startswith("await ") and node.parent.type in (
                    "variable_declarator", "assignment_expression", "parenthesized_expression", "if_statement"):
                yield ("missing-await", line, left + expr[6:] + right, "Asynchronous result used before completion",
                       f"This uses the promise from {expr[6:]} in place of its resolved value. "
                       "Await it before consuming the result.")
            if ext == "rs" and expr.endswith(".await"):
                yield ("missing-await", line, left + expr[:-6] + right, "Future left unpolled",
                       f"Without .await, {expr[:-6]} produces a future instead of completing the operation. "
                       "Await it here to obtain the output.")
        if node.type == "try_expression" and ext == "rs" and expr.endswith("?"):
            yield ("error-propagation", line, left + expr[:-1] + ".unwrap()" + right,
                   "Fallible operation now panics",
                   f"Calling unwrap on {expr[:-1]} panics on failure instead of propagating it. "
                   "Use ? to let the caller handle the failure.")
        if node.type == "defer_statement" and ext == "go" and expr.startswith("defer "):
            if re.search(r"\.(Put|Unlock|Release|Close|release)\(|\bcancel\(", expr):
                yield ("early-cleanup", line, left + expr[6:] + right, "Cleanup runs before the work completes",
                       f"{expr[6:]} now runs immediately. The remaining work no longer has the resource "
                       "for the intended scope. Defer cleanup until the function exits.")
        if node.type == "return_statement" and ext == "go" and re.fullmatch(r"return (?:.+, )?err", expr):
            guard = node.parent
            while guard and guard.type not in ("if_statement", "function_declaration", "method_declaration"):
                guard = guard.parent
            if (guard and guard.type == "if_statement" and guard.start_point.row + 1 in visible
                    and guard.child_by_field_name("condition").text == b"err != nil"
                    and node.end_byte <= guard.child_by_field_name("consequence").end_byte):
                yield ("error-propagation", line, left + expr[:-3] + "nil" + right, "Failure returned as success",
                       "The err != nil branch returns nil for the error, hiding the failure from callers. "
                       "Return err on this path.")
        if node.type not in ("comparison_operator", "binary_expression"):
            continue
        match = re.fullmatch(r"([\w.]+) (is not|is|[!=]==?) (None|nil|null|undefined)", expr)
        if match and node.parent.type in ("if_statement", "parenthesized_expression", "conditional_expression"):
            var, op, null = match.groups()
            if ext == "go" and var != "err":
                continue
            inverse = {"is": "is not", "is not": "is", "==": "!=", "!=": "==", "===": "!==", "!==": "==="}[op]
            if line+1 in visible and (var in code[line] or "return" in code[line] or "raise" in code[line]):
                yield ("inverted-guard", line, f"{left}{var} {inverse} {null}{right}", "Inverted absence check",
                       f"The branch now runs when {var} {inverse} {null}, reversing the handling of "
                       f"present and missing values. Restore the {expr} check.")
        match = re.fullmatch(r"([a-zA-Z_]\w*) ([!=]==?) (.+)", expr)
        if match and match[1] != match[3] and match[3] not in ("nil", "None", "null", "undefined", "NaN"):
            var, op, other = match.groups()
            if var in ("true", "false", "None", "nil", "null", "undefined", "NaN"):
                continue
            yield ("self-comparison", line, f"{left}{var} {op} {var}{right}", f"{var} compared with itself",
                   f"Both operands are {var}, so the comparison cannot distinguish the intended case "
                   f"from other ordinary values. Compare against {other} instead.")


def policies(ext, tree, code, added, calls, name):
    for line, api in calls:
        if (re.search(rf"(?<![\w.]){re.escape(api)}\s*\(", code[line-1])
                and sum(code[i-1].count(api + "(") for i in added) == 1):
            yield "call", line, api, f"Do not add calls to {api} in {name}."
    for node in nodes(tree, (min(added), max(added))):
        line = node.start_point.row + 1
        if (line not in added or node.start_point.row != node.end_point.row or
                node.type not in ("import_statement", "import_from_statement", "use_declaration", "import_spec")):
            continue
        pattern = {"py": r"(?:from|import) ([\w.]+)", "rs": r"(?:pub )?use ([\w:]+)",
                   "ts": r".*?['\"]([^'\"]+)['\"]", "go": r'.*?"([^"]+)"'}[ext]
        match = re.match(pattern, node.text.decode())
        if match:
            module = match[1].rstrip(":")
            if 2 <= len(module) <= 70 and sum(module in code[i-1] for i in added) == 1:
                yield "import", line, module, f"{name} must not import {module} directly. Use the adapter layer."


def widen(patch, code, line, positions):
    """Widen one hunk using contiguous, unchanged lines from the Git blob."""
    headers = list(re.finditer(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@.*\n", patch, re.M))
    for i, header in enumerate(headers):
        old, removed, new, size = map(int, header.groups())
        if new <= line < new + size:
            break
    left = int(headers[i-1][3]) + int(headers[i-1][4]) if i else 1
    right = int(headers[i+1][3]) if i+1 < len(headers) else len(code)+1
    end = headers[i+1].start() if i+1 < len(headers) else len(patch)
    options = []
    for shift in range(-min(new-left, 18), min(right-new-size, 18)+1):
        a, b = max(0, -shift), max(0, shift)
        q = int((line-new+a+.5)*4/(size+a+b))
        options.append((positions[q], a+b, q, a, b))
    for _, _, q, a, b in sorted(options):
        prefix = "".join(" " + s + "\n" for s in code[new-1-a:new-1])
        suffix = "".join(" " + s + "\n" for s in code[new+size-1:new+size-1+b])
        if re.search(r"<\|im_|\x60{3}", prefix+suffix):
            continue
        revised = (patch[:header.start()] + f"@@ -{old-a},{removed+a+b} +{new-a},{size+a+b} @@"
                   + header[0].split("@@", 2)[2] + prefix + patch[header.end():end] + suffix + patch[end:])
        numbered = annotate_unified_diff(revised).text
        if len(numbered.encode()) <= 3080:
            return revised, digest(numbered), q
    raise ValueError("No valid hunk context")


# These paired edits introduce a required parameter and a matching imported call
# in the same upstream commit. Keep the original as the compatible twin.
OSS_CONTRACTS = {
    "vitejs/vite": {
        "67e7bf29": ("removeDirectQuery", "plugins/css.ts"),
        "7c4accb8": ("normalizeHmrUrl", "plugins/importAnalysis.ts"),
        "78f74c99": ("isWorkerRequest", "plugins/resolve.ts"),
        "86bf776b": ("isExplicitImportRequired", "server/hmr.ts"),
        "72b8cb60": ("getPotentialTsSrcPaths", "plugins/resolve.ts"),
        "414bc456": ("isFileReadable", "server/searchRoot.ts"),
    },
    "vuejs/core": {"9fda9411": ("isShallow", "src/apiWatch.ts"),
                   "620a69b8": ("includeBooleanAttr", "modules/props.ts")},
}


def upstream_contracts(origin, records, blobs, notices, count):
    selected = list(OSS_CONTRACTS[origin.repo])[:count]
    for commit, batch in groupby(records, key=lambda record: record[0]):
        key = commit[:8]
        if key not in selected:
            continue
        symbol, suffix = OSS_CONTRACTS[origin.repo][key]
        batch = list(batch)
        _, old, new, path, patch = next(item for item in batch if item[3].endswith(suffix))
        _, prev, blob, provider, definition = next(
            item for item in batch if f"+export function {symbol}(" in item[4])
        caller, callee = blobs.read(new), blobs.read(blob)
        trees = [parser("ts").parse(text.encode()).root_node for text in (caller, callee)]
        if (any(t.has_error for t in trees) or not verify_patch(patch, blobs.read(old), caller)
                or not verify_patch(definition, blobs.read(prev), callee)):
            raise ValueError(f"Cannot replay {commit}")
        added = annotate_unified_diff(patch).added_lines[path]
        call, = [n for n in nodes(trees[0]) if n.type == "call_expression" and n.start_point.row+1 in added
                 and n.child_by_field_name("function").text.decode() == symbol]
        fn, = [n for n in nodes(trees[1]) if n.type == "function_declaration"
               and n.child_by_field_name("name").text.decode() == symbol]
        param, = fn.child_by_field_name("parameters").named_children
        args = call.child_by_field_name("arguments")
        if (param.type != "required_parameter" or args.named_child_count != 1 or
                not any(n.type == "import_specifier" and n.text.decode() == symbol for n in nodes(trees[0]))):
            raise ValueError(f"Unverified contract for {symbol}")
        line = call.start_point.row + 1
        original = caller.splitlines()[line-1]
        altered = original.replace(call.text.decode(), symbol + "()")
        broken = patch.replace("\n+" + original + "\n", "\n+" + altered + "\n")
        post = (caller.encode()[:args.start_byte] + b"()" + caller.encode()[args.end_byte:]).decode()
        if parser("ts").parse(post.encode()).root_node.has_error or not verify_patch(broken, blobs.read(old), post):
            raise ValueError(f"Invalid edit for {symbol}")
        if selected.index(key) % 2:
            patch += definition
            broken += definition
        notice = blobs.read(commit + ":" + origin.notice)
        if digest(notice) not in NOTICE_HASHES[origin.repo] or not license_ok(notice, origin.spdx):
            raise ValueError(f"Unexpected license for {commit}")
        notices[digest(notice)] = notice
        meta = dict(source="oss", license=origin.spdx, repo=origin.repo, repo_family=origin.repo,
                    commit=commit, blob=new, provider_blob=blob, license_sha256=digest(notice),
                    contract_symbols=[symbol], upstream_diff_sha256=digest(annotate_unified_diff(patch).text))
        finding = dict(file=path, line=line, category="correctness", severity="high",
                       title=f"Missing argument to {symbol}", suggestion=original,
                       comment=f"{provider} declares {symbol} with a required {param.text.decode()} parameter. "
                               f"The empty call fails type checking. Pass {args.named_children[0].text.decode()} here.")
        yield [Change(broken, {path: post, provider: callee},
                      dict(meta, stratum="contract", verification="ast:caller-arity"),
                      [finding], f"{symbol} is called without its required argument."),
               Change(patch, {path: caller, provider: callee},
                      dict(meta, stratum="clean", verification="git:forward+syntax"), [],
                      f"The call to {symbol} matches its exported signature.")]


def mine(origin, cache, ext, blocks, notices, rng, extra=0):
    """Select real forward changes, plus syntax-checked mutations of their added lines."""
    from .audit_pilot_v2 import parse_diff

    repo = history(origin, cache)
    blobs = Blobs(repo)
    seen, apis = set(), set()
    groups = []
    remaining = Counter(clean=3*blocks-extra, call=2*blocks, **{"import": blocks,
                        "unbound-reference": 2*blocks, "mutation": 10*blocks+extra})
    families, positions = Counter(), Counter()
    try:
        records = patches(origin, repo)
        if ext == "ts":
            records = list(records)
            count = min(2*blocks, len(OSS_CONTRACTS[origin.repo]))
            groups.extend(upstream_contracts(origin, records, blobs, notices, count))
            if len(groups) != count:
                raise ValueError("Missing upstream contracts")
            remaining["clean"] -= count
            remaining["mutation"] -= count
        reserved = {g[0].meta["commit"] for g in groups}
        for commit, old, new, path, patch in records:
            if commit in reserved:
                continue
            if not any(remaining.values()):
                break
            numbered = annotate_unified_diff(patch)
            added = numbered.added_lines.get(path, set())
            if not added or numbered.text in seen or len(numbered.text.encode()) > 3080:
                continue
            _, hunks, loc = parse_diff("\nDiff:\n```diff\n" + numbered.text + "\n```")
            if any(h[-1] == "+" for h in hunks):
                continue
            notice = blobs.read(commit + ":" + origin.notice)
            if digest(notice) not in NOTICE_HASHES[origin.repo] or not license_ok(notice, origin.spdx):
                continue
            source = blobs.read(new)
            before = blobs.read(old)
            if len(source.encode()) > 500000 or not verify_patch(patch, before, source):
                continue
            tree = parser(ext).parse(source.encode()).root_node
            if tree.has_error:
                continue
            seen.add(numbered.text)
            code = source.splitlines()
            meta = dict(source="oss", license=origin.spdx, repo=origin.repo, repo_family=origin.repo,
                        commit=commit, blob=new, license_sha256=digest(notice),
                        upstream_diff_sha256=digest(numbered.text))
            name = path.split("/")[-1]
            good = rng.choice([f"The {name} edits introduce no visible regression.",
                               f"{name} has no concrete defect in the changed lines.",
                               f"Review of {name} found no actionable issue.",
                               f"The updated {name} code satisfies the supplied constraints."])
            visible = numbered.valid_lines[path]
            calls, uses = sites(tree, added, visible)
            options = []
            if remaining["call"] or remaining["import"]:
                for kind, line, api, rule in policies(ext, tree, code, added, calls, name):
                    if remaining[kind] and api not in apis:
                        options.append((kind, line, api, rule))
            if remaining["mutation"] or remaining["unbound-reference"]:
                for option in mutations(ext, tree, code, added, visible, uses, source, rng):
                    kind = option[0]
                    if kind == "unbound-reference":
                        if not remaining[kind]:
                            continue
                    elif not remaining["mutation"] or families[kind] >= (5 if ext == "rs" else 4)*blocks:
                        continue
                    options.append(option)

            if not options and remaining["clean"] and len(hunks) >= 2:
                patch, meta["upstream_diff_sha256"], _ = widen(
                    patch, code, rng.choice(sorted(added)), Counter({rng.randrange(4): -1}))
                if not verify_patch(patch, before, source):
                    raise ValueError("Invalid clean context")
                groups.append([Change(patch, {path: source},
                                      dict(meta, stratum="clean", verification="git:forward+syntax"), [], good)])
                notices[meta["license_sha256"]] = notice
                remaining["clean"] -= 1
                continue

            def quartile(line):
                hunk, index = loc[path, line]
                return int((index + .5)*4/len(hunk))

            rng.shuffle(options)
            options.sort(key=lambda x: (x[0] in remaining, positions[quartile(x[1])], families[x[0]]))
            for kind, line, *details in options:
                expanded, meta["upstream_diff_sha256"], q = widen(patch, code, line, positions)
                if not verify_patch(expanded, before, source):
                    raise ValueError("Invalid upstream context")
                if kind in ("call", "import"):
                    api, rule = details
                    apis.add(api)
                    action = "call to" if kind == "call" else "dependency on"
                    finding = dict(file=path, line=line, category="maintainability", severity="medium",
                                   title=f"Disallowed {action} {api}",
                                   comment=f"The added {action} {api} in {name} violates the repository rule "
                                           f"against introducing that {kind} here.")
                    info = dict(meta, stratum="rule", verification=f"ast:{kind}-policy", policy=rule,
                                rule_type="call" if kind == "call" else "dependency")
                    group = [Change(expanded, {path: source}, dict(info, mode="on"), [finding],
                                    f"{name} introduces a prohibited {action} {api}.", rule)]
                    if kind == "import" or remaining["call"] > blocks:
                        group.append(Change(expanded, {path: source}, dict(info, mode="off"), [], good))
                else:
                    replacement, title, comment = details
                    raw = code[line-1]
                    if raw == replacement or patch.count("\n+" + raw + "\n") != 1:
                        continue
                    altered = expanded.replace("\n+" + raw + "\n", "\n+" + replacement + "\n")
                    lines = source.split("\n")
                    lines[line-1] = replacement
                    post = "\n".join(lines)
                    if parser(ext).parse(post.encode()).root_node.has_error or not verify_patch(altered, before, post):
                        continue
                    finding = dict(file=path, line=line, category="bug", severity="high",
                                   title=title, comment=comment, suggestion=raw)
                    group = [Change(altered, {path: post}, dict(meta, stratum="regression",
                                    verification="ast:" + kind), [finding], f"{name}: {title}.")]
                groups.append(group)
                positions[q] += 1
                families[kind] += 1
                remaining[kind if kind in remaining else "mutation"] -= 1
                notices[meta["license_sha256"]] = notice
                break
    finally:
        blobs.close()
    if any(remaining.values()):
        raise ValueError((origin.repo, remaining, families, positions))
    return groups
