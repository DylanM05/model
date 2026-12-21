//! CodeRabbit-style repository mapper built on `tree-sitter` and `.gitignore`-aware walking.
//!
//! Indexes symbol definitions and imports across Rust, Python, TypeScript, JavaScript, and Go,
//! then builds targeted architecture and cross-file context for any git diff.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::Result;
use ignore::WalkBuilder;
use regex::Regex;
use serde::Serialize;
use tree_sitter::{Language, Node, Parser};

use crate::diff::AnnotatedDiff;

const MAX_FILE_BYTES: u64 = 512 * 1024;
const RULE_CANDIDATE_FILES: &[&str] = &[
    ".codereview-rules.md",
    "CODEREVIEW.md",
    ".github/CODEREVIEW.md",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SupportedLang {
    Rust,
    Python,
    TypeScript,
    Tsx,
    JavaScript,
    Go,
}

impl SupportedLang {
    fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "py" => Some(Self::Python),
            "ts" | "mts" | "cts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "js" | "mjs" | "cjs" | "jsx" => Some(Self::JavaScript),
            "go" => Some(Self::Go),
            _ => None,
        }
    }

    fn ts_language(self) -> Language {
        match self {
            Self::Rust => tree_sitter_rust::LANGUAGE.into(),
            Self::Python => tree_sitter_python::LANGUAGE.into(),
            Self::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Self::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
            Self::JavaScript => tree_sitter_javascript::LANGUAGE.into(),
            Self::Go => tree_sitter_go::LANGUAGE.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SymbolDef {
    pub name: String,
    pub kind: String,
    pub file: String,
    pub start_line: usize,
    pub end_line: usize,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct FileIndex {
    pub path: String,
    pub symbols: Vec<SymbolDef>,
    pub imports: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RepoMap {
    pub root: String,
    pub files: BTreeMap<String, FileIndex>,
    #[serde(skip)]
    symbol_lookup: HashMap<String, Vec<SymbolDef>>,
    #[serde(skip)]
    file_sources: HashMap<String, String>,
}

fn ident_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b").expect("valid ident regex"))
}

fn normalize_rel_path(root: &Path, full: &Path) -> String {
    full.strip_prefix(root)
        .unwrap_or(full)
        .to_string_lossy()
        .replace('\\', "/")
}

fn first_line_signature(source: &str, node: Node<'_>) -> String {
    let text = node.utf8_text(source.as_bytes()).unwrap_or("");
    let line = text.lines().next().unwrap_or("").trim();
    if line.len() > 140 {
        format!("{}...", &line[..137])
    } else {
        line.to_string()
    }
}

fn child_ident_text(source: &str, node: Node<'_>, field: &str) -> Option<String> {
    let child = node.child_by_field_name(field)?;
    let text = child.utf8_text(source.as_bytes()).ok()?.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

fn extract_symbols_and_imports(
    lang: SupportedLang,
    rel_path: &str,
    source: &str,
) -> (Vec<SymbolDef>, Vec<String>) {
    let mut parser = Parser::new();
    if parser.set_language(&lang.ts_language()).is_err() {
        return (Vec::new(), Vec::new());
    }
    let Some(tree) = parser.parse(source, None) else {
        return (Vec::new(), Vec::new());
    };

    let mut symbols = Vec::new();
    let mut imports = Vec::new();
    let mut stack = vec![tree.root_node()];

    while let Some(node) = stack.pop() {
        let kind = node.kind();

        // Capture imports
        let is_import = matches!(
            kind,
            "use_declaration"
                | "import_statement"
                | "import_from_statement"
                | "import_declaration"
        );
        if is_import {
            let line = first_line_signature(source, node);
            if !line.is_empty() && imports.len() < 40 {
                imports.push(line);
            }
            continue;
        }

        // Capture definitions
        let def_kind: Option<&str> = match lang {
            SupportedLang::Rust => match kind {
                "function_item" => Some("fn"),
                "struct_item" => Some("struct"),
                "enum_item" => Some("enum"),
                "trait_item" => Some("trait"),
                "type_item" => Some("type"),
                _ => None,
            },
            SupportedLang::Python => match kind {
                "function_definition" => Some("def"),
                "class_definition" => Some("class"),
                _ => None,
            },
            SupportedLang::TypeScript | SupportedLang::Tsx | SupportedLang::JavaScript => {
                match kind {
                    "function_declaration" => Some("function"),
                    "method_definition" => Some("method"),
                    "class_declaration" => Some("class"),
                    "interface_declaration" => Some("interface"),
                    "type_alias_declaration" => Some("type"),
                    _ => None,
                }
            }
            SupportedLang::Go => match kind {
                "function_declaration" => Some("func"),
                "method_declaration" => Some("method"),
                "type_spec" => Some("type"),
                _ => None,
            },
        };

        if let Some(label) = def_kind {
            if let Some(name) = child_ident_text(source, node, "name") {
                symbols.push(SymbolDef {
                    name,
                    kind: label.to_string(),
                    file: rel_path.to_string(),
                    start_line: node.start_position().row + 1,
                    end_line: node.end_position().row + 1,
                    signature: first_line_signature(source, node),
                });
            }
        }

        // Push children in reverse order to keep source order traversal.
        let mut cursor = node.walk();
        let children: Vec<_> = node.children(&mut cursor).collect();
        for child in children.into_iter().rev() {
            stack.push(child);
        }
    }

    (symbols, imports)
}

impl RepoMap {
    /// Index a repository directory respecting `.gitignore`.
    pub fn index_directory(root: &Path) -> Result<Self> {
        let canonical_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        let mut files: BTreeMap<String, FileIndex> = BTreeMap::new();
        let mut symbol_lookup: HashMap<String, Vec<SymbolDef>> = HashMap::new();
        let mut file_sources: HashMap<String, String> = HashMap::new();

        let walker = WalkBuilder::new(&canonical_root)
            .hidden(false)
            .git_ignore(true)
            .git_global(true)
            .git_exclude(true)
            .filter_entry(|entry| {
                let name = entry.file_name().to_string_lossy();
                !matches!(
                    name.as_ref(),
                    ".git" | "node_modules" | "target" | ".venv" | "dist" | "build" | "__pycache__"
                )
            })
            .build();

        for entry in walker.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(lang) = SupportedLang::from_path(path) else {
                continue;
            };
            let Ok(meta) = fs::metadata(path) else {
                continue;
            };
            if meta.len() > MAX_FILE_BYTES {
                continue;
            }
            let Ok(source) = fs::read_to_string(path) else {
                continue;
            };

            let rel_path = normalize_rel_path(&canonical_root, path);
            let (symbols, imports) = extract_symbols_and_imports(lang, &rel_path, &source);

            for sym in &symbols {
                symbol_lookup
                    .entry(sym.name.clone())
                    .or_default()
                    .push(sym.clone());
            }

            files.insert(
                rel_path.clone(),
                FileIndex {
                    path: rel_path.clone(),
                    symbols,
                    imports,
                },
            );
            file_sources.insert(rel_path, source);
        }

        Ok(Self {
            root: canonical_root.to_string_lossy().to_string(),
            files,
            symbol_lookup,
            file_sources,
        })
    }

    /// Extract up to `max_lines` of source from a 1-based inclusive line range.
    fn extract_line_range(
        &self,
        rel_path: &str,
        start_line: usize,
        end_line: usize,
        max_lines: usize,
    ) -> Option<String> {
        let source = self.file_sources.get(rel_path)?;
        let lines: Vec<&str> = source.lines().collect();
        if start_line == 0 || start_line > lines.len() {
            return None;
        }
        let start_idx = start_line - 1;
        let end_idx = end_line.min(lines.len()).min(start_idx + max_lines);
        let mut out = lines[start_idx..end_idx].join("\n");
        if end_line > start_idx + max_lines {
            out.push_str("\n// ... truncated");
        }
        Some(out)
    }

    /// Render a compact architecture overview of the repository bounded by `max_chars`.
    pub fn render_architecture_summary(&self, max_chars: usize) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Indexed {} source files:\n",
            self.files.len()
        ));

        for file in self.files.values() {
            let mut line = format!("- {}", file.path);
            if !file.symbols.is_empty() {
                let sym_names: Vec<String> = file
                    .symbols
                    .iter()
                    .take(8)
                    .map(|s| format!("{} {}", s.kind, s.name))
                    .collect();
                line.push_str(": ");
                line.push_str(&sym_names.join(", "));
                if file.symbols.len() > 8 {
                    line.push_str(&format!(" (+{} more)", file.symbols.len() - 8));
                }
            }
            line.push('\n');

            if out.len() + line.len() > max_chars {
                out.push_str("... (architecture map truncated to context budget)\n");
                break;
            }
            out.push_str(&line);
        }

        out
    }

    /// Build CodeRabbit-style cross-file context for an annotated diff:
    /// 1. Compact repo architecture summary
    /// 2. Definitions of symbols referenced in the diff from *other* files
    /// 3. Callers/usages in other files of symbols modified in the touched files
    pub fn build_context_for_diff(&self, diff: &AnnotatedDiff, max_chars: usize) -> String {
        let touched: HashSet<&str> = diff.touched_files.iter().map(String::as_str).collect();
        let mut sections: Vec<String> = Vec::new();

        // 1. Architecture map (at most 35% of budget)
        let arch_budget = (max_chars * 35) / 100;
        if !self.files.is_empty() && arch_budget > 200 {
            sections.push(format!(
                "### Architecture map\n{}",
                self.render_architecture_summary(arch_budget).trim_end()
            ));
        }

        // 2. Symbols referenced in changed lines -> look up definitions in other files
        let mut referenced_idents: HashSet<String> = HashSet::new();
        for lines in diff.changed_code_lines.values() {
            for line in lines {
                for m in ident_regex().find_iter(line) {
                    referenced_idents.insert(m.as_str().to_string());
                }
            }
        }

        let mut external_defs: Vec<&SymbolDef> = Vec::new();
        let mut seen_defs: HashSet<(&str, usize)> = HashSet::new();
        for ident in &referenced_idents {
            if let Some(defs) = self.symbol_lookup.get(ident) {
                for def in defs {
                    if touched.contains(def.file.as_str()) {
                        continue;
                    }
                    if seen_defs.insert((def.file.as_str(), def.start_line)) {
                        external_defs.push(def);
                    }
                }
            }
        }
        external_defs.sort_by(|a, b| a.file.cmp(&b.file).then(a.start_line.cmp(&b.start_line)));

        if !external_defs.is_empty() {
            let mut block = String::from("### Referenced definitions in other files\n");
            let defs_budget = (max_chars * 40) / 100;
            for def in external_defs.into_iter().take(20) {
                let snippet = self.extract_line_range(&def.file, def.start_line, def.end_line, 18);
                let entry = match snippet {
                    Some(code) => format!(
                        "- `{}:{}-{}` ({} {}):\n```\n{}\n```\n",
                        def.file, def.start_line, def.end_line, def.kind, def.name, code
                    ),
                    None => format!(
                        "- `{}:{}` ({} {}): `{}`\n",
                        def.file, def.start_line, def.kind, def.name, def.signature
                    ),
                };
                if block.len() + entry.len() > defs_budget {
                    let fallback = format!(
                        "- `{}:{}` ({} {}): `{}`\n",
                        def.file, def.start_line, def.kind, def.name, def.signature
                    );
                    if block.len() + fallback.len() <= defs_budget {
                        block.push_str(&fallback);
                    } else {
                        break;
                    }
                } else {
                    block.push_str(&entry);
                }
            }
            sections.push(block.trim_end().to_string());
        }

        // 3. Callers in other files for symbols defined in the touched files
        let mut modified_symbols: Vec<String> = Vec::new();
        for touched_file in &diff.touched_files {
            if let Some(idx) = self.files.get(touched_file) {
                for sym in &idx.symbols {
                    if sym.name.len() >= 4 {
                        modified_symbols.push(sym.name.clone());
                    }
                }
            }
        }
        modified_symbols.sort();
        modified_symbols.dedup();

        if !modified_symbols.is_empty() {
            let mut callers = String::from("### External references to symbols in touched files\n");
            let callers_budget = (max_chars * 30) / 100;
            let mut hits = 0usize;

            'outer: for sym_name in &modified_symbols {
                for (path, source) in &self.file_sources {
                    if touched.contains(path.as_str()) {
                        continue;
                    }
                    if !source.contains(sym_name) {
                        continue;
                    }
                    for (line_idx, line) in source.lines().enumerate() {
                        if line.contains(sym_name) {
                            let snippet = line.trim();
                            let short = if snippet.len() > 110 {
                                format!("{}...", &snippet[..107])
                            } else {
                                snippet.to_string()
                            };
                            let entry =
                                format!("- `{}` used in `{}:{}`: `{}`\n", sym_name, path, line_idx + 1, short);
                            if callers.len() + entry.len() > callers_budget || hits >= 20 {
                                break 'outer;
                            }
                            callers.push_str(&entry);
                            hits += 1;
                            break;
                        }
                    }
                }
            }

            if hits > 0 {
                sections.push(callers.trim_end().to_string());
            }
        }

        sections.join("\n\n")
    }
}

/// Load repository-level review rules from `.codereview-rules.md` or `CODEREVIEW.md` if present.
pub fn discover_repo_rules(root: &Path) -> Vec<String> {
    let mut rules = Vec::new();
    for rel in RULE_CANDIDATE_FILES {
        let candidate = root.join(rel);
        if let Ok(content) = fs::read_to_string(&candidate) {
            for line in content.lines() {
                let trimmed = line.trim();
                if let Some(bullet) = trimmed
                    .strip_prefix("- ")
                    .or_else(|| trimmed.strip_prefix("* "))
                {
                    let clean = bullet.trim();
                    if !clean.is_empty() {
                        rules.push(clean.to_string());
                    }
                }
            }
            if !rules.is_empty() {
                break;
            }
        }
    }
    rules
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff::annotate_unified_diff;

    #[test]
    fn extracts_rust_and_python_symbols() {
        let rust_src = "use std::fs;\npub struct Reviewer {}\npub fn run_review(x: i32) -> bool { true }\n";
        let (syms, imports) = extract_symbols_and_imports(SupportedLang::Rust, "src/lib.rs", rust_src);
        assert_eq!(imports.len(), 1);
        assert!(syms.iter().any(|s| s.kind == "struct" && s.name == "Reviewer"));
        assert!(syms.iter().any(|s| s.kind == "fn" && s.name == "run_review"));

        let py_src = "import os\nclass UserRepo:\n    def get_user(self, uid):\n        return uid\n";
        let (py_syms, py_imports) = extract_symbols_and_imports(SupportedLang::Python, "app/repo.py", py_src);
        assert_eq!(py_imports.len(), 1);
        assert!(py_syms.iter().any(|s| s.kind == "class" && s.name == "UserRepo"));
        assert!(py_syms.iter().any(|s| s.kind == "def" && s.name == "get_user"));
    }

    #[test]
    fn builds_cross_file_context_for_diff() {
        let tmp = std::env::temp_dir().join(format!("codereview_map_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::write(
            tmp.join("src/auth.ts"),
            "export async function isSessionRevoked(id: string): Promise<boolean> { return false; }\n",
        )
        .unwrap();
        fs::write(
            tmp.join("src/handler.ts"),
            "import { isSessionRevoked } from './auth';\nexport async function check(id: string) { return isSessionRevoked(id); }\n",
        )
        .unwrap();

        let map = RepoMap::index_directory(&tmp).unwrap();
        let diff = annotate_unified_diff(
            "diff --git a/src/handler.ts b/src/handler.ts\n--- a/src/handler.ts\n+++ b/src/handler.ts\n@@ -1,2 +1,3 @@\n+if (isSessionRevoked(id)) { throw new Error('revoked'); }\n",
            None,
        );
        let ctx = map.build_context_for_diff(&diff, 4000);
        assert!(ctx.contains("Architecture map"));
        assert!(ctx.contains("isSessionRevoked"));
        assert!(ctx.contains("src/auth.ts"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
