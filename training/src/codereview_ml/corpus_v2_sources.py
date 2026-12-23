"""Mine forward first-parent diffs. Never check out or execute upstream code."""
from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache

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
    "pytest-dev/pytest": {"ca836a5f9ecca3b2f350230faa20a48fb8b145653b5568d784862df864706b9b",
                          "c328a209779785be13eef208e0e22d20cf0a5f5e2a4848a93565b19ea8e969e5"},
    "vitejs/vite": {"29b68325fe026047d13e187b44c33b2acacf7dc647dec4583702e59f235e13b5"},
    "tokio-rs/tokio": {"697fc7385b1b0593f77d00db6e3ae8c146c2ccef505c4f09327bbedf952bfe35"},
    "gofiber/fiber": {"d8a8f04a8acebb690577d78c4a5f92132c291d08cddea4aabb6beb97ba01f732"},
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


def nodes(node):
    yield node
    for child in node.named_children:
        yield from nodes(child)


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
            if not 380 <= len(section) <= 3100 or b"\\ No newline" in section:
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
    for n in nodes(root):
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


def mine(origin, cache, ext, blocks, notices, rng):
    """Per block take eight real multi-hunk patches, four broken bindings and four policy pairs."""
    repo = history(origin, cache)
    blobs = Blobs(repo)
    seen, apis = set(), set()
    clean, broken, rules = [], [], []
    try:
        for commit, old, new, path, patch in patches(origin, repo):
            if len(clean) == 8 * blocks and len(broken) == len(rules) == 4 * blocks:
                break
            numbered = annotate_unified_diff(patch)
            added = numbered.added_lines.get(path, set())
            multi = patch.count("\n@@") >= 2
            if not added or numbered.text in seen or len(numbered.text.encode()) > 3450:
                continue
            if not multi and len(broken) == len(rules) == 4 * blocks:
                continue
            notice = blobs.read(commit + ":" + origin.notice)
            if digest(notice) not in NOTICE_HASHES[origin.repo] or not license_ok(notice, origin.spdx):
                continue
            source = blobs.read(new)
            if len(source.encode()) > 500000 or not verify_patch(patch, blobs.read(old), source):
                continue
            tree = parser(ext).parse(source.encode()).root_node
            if tree.has_error:
                continue
            seen.add(numbered.text)
            code = source.splitlines()
            calls, uses = sites(tree, added, numbered.valid_lines[path])
            meta = dict(source="oss", license=origin.spdx, repo=origin.repo, repo_family=origin.repo,
                        commit=commit, blob=new, license_sha256=digest(notice),
                        upstream_diff_sha256=digest(numbered.text))
            name = path.split("/")[-1]
            good = rng.choice([f"The {name} edits introduce no visible regression.",
                               f"{name} has no concrete defect in the changed lines.",
                               f"Review of {name} found no actionable issue.",
                               f"The updated {name} code satisfies the supplied constraints."])
            used = False
            if len(broken) < blocks * 4:
                rng.shuffle(uses)
                for line, col, var, binding in uses:
                    # Rename only a reference, never remove a guard or invert a fix.
                    camel = ext in ("ts", "go")
                    candidates = [var[:-1] if var.endswith("s") else var + "s",
                                  var + ("Value" if camel else "_value"),
                                  "new" + var[0].upper() + var[1:] if camel else "new_" + var,
                                  var + ("ID" if camel else "_id"), var + ("Data" if camel else "_data")]
                    rng.shuffle(candidates)
                    typo = next((s for s in candidates if s not in source and len(s) > 2), None)
                    raw = code[line-1]
                    if not typo or not raw.isascii() or patch.count("\n+" + raw + "\n") != 1:
                        continue
                    replacement = raw[:col] + typo + raw[col+len(var):]
                    altered = patch.replace("\n+" + raw + "\n", "\n+" + replacement + "\n")
                    lines = source.split("\n")
                    lines[line-1] = replacement
                    post = "\n".join(lines)
                    if (post.count(typo) != 1 or parser(ext).parse(post.encode()).root_node.has_error
                            or not verify_patch(altered, blobs.read(old), post)):
                        continue
                    finding = dict(file=path, line=line, category="bug", severity="high",
                                   title=f"Unbound {typo} reference in {name}",
                                   comment=f"Line {binding} binds {var}, but this expression uses {typo}, "
                                           f"which has no definition in the module. Use {var} here.",
                                   suggestion=raw)
                    broken.append(Change(altered, {path: post},
                                         dict(meta, stratum="regression", verification="ast:unbound-reference"),
                                         [finding], f"The {name} change references {typo} instead of {var}."))
                    used = True
                    break
            if multi and len(clean) < blocks * 8:
                clean.append(Change(patch, {path: source},
                                    dict(meta, stratum="clean", verification="git:forward+syntax"),
                                    [], good))
                used = True
            elif not used and len(rules) < 4 * blocks:
                for line, api in calls:
                    if api in apis or not re.search(rf"(?<![\w.]){re.escape(api)}\s*\(", code[line-1]):
                        continue
                    if sum(code[i-1].count(api + "(") for i in added) != 1:
                        continue
                    apis.add(api)
                    rule = rng.choice([f"Do not add calls to {api} in {name}.",
                                       f"{name} must not call {api} directly in new code.",
                                       f"New uses of {api} are forbidden in {name}."])
                    finding = dict(file=path, line=line, category="maintainability", severity="medium",
                                   title=f"Disallowed call to {api}",
                                   comment=f"The added {api} invocation in {name} violates the repository rule "
                                           "against introducing that call here.")
                    details = dict(meta, stratum="rule", verification="ast:call-policy", policy=rule)
                    rules.append([Change(patch, {path: source}, dict(details, mode="on"), [finding],
                                         f"{name} introduces a prohibited call to {api}.", rule),
                                  Change(patch, {path: source}, dict(details, mode="off"), [], good)])
                    used = True
                    break
            if used:
                notices[meta["license_sha256"]] = notice
    finally:
        blobs.close()
    if (len(clean), len(broken), len(rules)) != (8*blocks, 4*blocks, 4*blocks):
        raise ValueError((origin.repo, len(clean), len(broken), len(rules)))
    return [[c] for c in clean + broken] + rules
