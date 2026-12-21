//! Line-numbered unified diff annotator matching `training/src/codereview_ml/diff_formatter.py`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;

const SKIPPED_SUFFIXES: &[&str] = &[
    ".lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    ".min.js",
    ".min.css",
    ".map",
    ".snap",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
];

#[derive(Debug, Clone)]
pub struct AnnotatedDiff {
    pub text: String,
    pub valid_lines: HashMap<String, HashSet<usize>>,
    pub added_lines: HashMap<String, HashSet<usize>>,
    pub touched_files: Vec<String>,
    pub changed_code_lines: HashMap<String, Vec<String>>,
}

#[derive(Default)]
struct Hunk {
    old: usize,
    new: usize,
    line: usize,
}

impl Hunk {
    fn parse(line: &str) -> Option<Self> {
        static RE: OnceLock<Regex> = OnceLock::new();
        let caps = RE
            .get_or_init(|| {
                Regex::new(r"^@@ -[0-9]+(?:,([0-9]+))? \+([0-9]+)(?:,([0-9]+))? @@").unwrap()
            })
            .captures(line)?;
        let count = |i| caps.get(i).map_or(Some(1), |m| m.as_str().parse().ok());
        Some(Self {
            old: count(1)?,
            new: count(3)?,
            line: caps[2].parse().ok()?,
        })
    }

    fn consume(&mut self, line: &str) -> bool {
        if (self.old == 0 && self.new == 0) || line.starts_with('\\') {
            return false;
        }
        if !line.starts_with('+') {
            self.old = self.old.saturating_sub(1);
        }
        if !line.starts_with('-') {
            self.new = self.new.saturating_sub(1);
            self.line = self.line.saturating_add(1);
        }
        true
    }
}

fn clean_path(raw: &str, prefix: &str) -> String {
    let path = raw
        .split('\t')
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches('"');
    path.strip_prefix(prefix).unwrap_or(path).to_string()
}

pub fn is_skipped_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    SKIPPED_SUFFIXES
        .iter()
        .any(|suffix| lower.ends_with(suffix))
}

/// Keep original line endings and metadata. A Git banner and its ---/+++ pair
/// belong to one section, but plain unified diffs can omit the banner.
pub fn split_diff_by_file(raw_diff: &str) -> Vec<(String, String)> {
    split_sections(raw_diff, None)
}

fn split_sections(raw_diff: &str, fallback: Option<&str>) -> Vec<(String, String)> {
    let mut sections = Vec::new();
    let mut path = String::new();
    let mut start = 0;
    let mut offset = 0;
    let mut hunk = Hunk::default();
    let mut has_body = false;
    let mut old_header = false;
    let mut flush = |path: &str, start: usize, end: usize| {
        if !path.is_empty() && !is_skipped_path(path) {
            sections.push((path.to_owned(), raw_diff[start..end].to_owned()));
        }
    };
    for raw in raw_diff.split_inclusive('\n') {
        let pos = offset;
        offset += raw.len();
        let line = raw.trim_end_matches(['\r', '\n']);
        if let Some(git) = line.strip_prefix("diff --git ") {
            flush(&path, start, pos);
            start = pos;
            path = git
                .split_once(" b/")
                .map(|(_, p)| p.to_owned())
                .or_else(|| {
                    git.split_once(" \"b/")
                        .map(|(_, p)| p.trim_end_matches('"').to_owned())
                })
                .unwrap_or_default();
            hunk = Hunk::default();
            has_body = false;
            old_header = false;
        } else if let Some(header) = Hunk::parse(line) {
            hunk = header;
            has_body = true;
        } else if hunk.consume(line) {
            continue;
        } else if let Some(old) = line.strip_prefix("--- ") {
            if has_body || path.is_empty() {
                flush(&path, start, pos);
                start = pos;
                path = clean_path(old, "a/");
            }
            old_header = true;
            has_body = false;
        } else if let Some(new) = line.strip_prefix("+++ ") {
            if !old_header && (has_body || path.is_empty()) {
                flush(&path, start, pos);
                start = pos;
            }
            let new = clean_path(new, "b/");
            if new != "/dev/null" {
                path = new;
            }
            old_header = false;
            has_body = true;
        }
    }
    flush(&path, start, raw_diff.len());
    if path.is_empty() && sections.is_empty() {
        if let Some(file) = fallback {
            sections.push((file.to_owned(), raw_diff.to_owned()));
        }
    }
    sections
}

pub fn annotate_unified_diff(diff_text: &str, default_file_path: Option<&str>) -> AnnotatedDiff {
    let files = split_sections(diff_text, Some(default_file_path.unwrap_or_default()));
    let mut out_lines = Vec::new();
    let mut valid_lines: HashMap<String, HashSet<usize>> = HashMap::new();
    let mut added_lines: HashMap<String, HashSet<usize>> = HashMap::new();
    let mut changed_code_lines: HashMap<String, Vec<String>> = HashMap::new();
    let mut touched_set = BTreeSet::new();

    for (file, section) in files {
        if !file.is_empty() {
            touched_set.insert(file.clone());
            out_lines.push(format!("=== File: {file} ==="));
        }
        let mut hunk = Hunk::default();
        for raw in section.lines() {
            let ln = hunk.line;
            if let Some(header) = Hunk::parse(raw) {
                hunk = header;
                out_lines.push(raw.to_owned());
            } else if raw.starts_with("\\ No newline at end of file") {
                out_lines.push(format!("       | {raw}"));
            } else if hunk.consume(raw) {
                if !file.is_empty() {
                    if raw.starts_with(['+', '-']) {
                        changed_code_lines
                            .entry(file.clone())
                            .or_default()
                            .push(raw[1..].to_owned());
                    }
                    if raw.starts_with('+') {
                        added_lines.entry(file.clone()).or_default().insert(ln);
                    }
                    if !raw.starts_with('-') {
                        valid_lines.entry(file.clone()).or_default().insert(ln);
                    }
                }
                if raw.starts_with('-') {
                    out_lines.push(format!("       | {raw}"));
                } else {
                    let pad = if raw.starts_with(['+', ' ']) { "" } else { " " };
                    out_lines.push(format!("L{ln:<5} | {pad}{raw}"));
                }
            } else if ![
                "diff --git ",
                "--- ",
                "+++ ",
                "index ",
                "new file mode",
                "deleted file mode",
                "old mode",
                "new mode",
                "similarity index",
                "rename ",
            ]
            .iter()
            .any(|prefix| raw.starts_with(prefix))
            {
                out_lines.push(raw.to_owned());
            }
        }
    }
    AnnotatedDiff {
        text: out_lines.join("\n"),
        valid_lines,
        added_lines,
        touched_files: touched_set.into_iter().collect(),
        changed_code_lines,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_diff_formatter_alignment() {
        let diff = "\
diff --git a/app/math.py b/app/math.py
--- a/app/math.py
+++ b/app/math.py
@@ -10,3 +10,4 @@
 def divide(a, b):
-    return a / b
+    if b == 0:
+        raise ValueError('zero')
+    return a / b
";
        let ann = annotate_unified_diff(diff, None);
        assert_eq!(
            ann.valid_lines.get("app/math.py"),
            Some(&HashSet::from([10, 11, 12, 13]))
        );
        assert!(ann.text.contains("L10    |  def divide(a, b):"));
        assert!(ann.text.contains("       | -    return a / b"));
        assert!(ann.text.contains("L11    | +    if b == 0:"));
        assert!(ann.text.contains("L13    | +    return a / b"));
    }

    #[test]
    fn strips_lockfiles_before_annotating() {
        let diff = "\
diff --git a/Cargo.lock b/Cargo.lock
--- a/Cargo.lock
+++ b/Cargo.lock
@@ -1,1 +1,2 @@
+version = 3
diff --git a/src/lib.rs b/src/lib.rs
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1,1 +1,2 @@
+pub fn ok() {}
";
        let ann = annotate_unified_diff(diff, None);
        assert!(!ann.text.contains("Cargo.lock"));
        assert!(ann.text.contains("src/lib.rs"));
        assert_eq!(ann.touched_files, vec!["src/lib.rs".to_string()]);
    }

    #[test]
    fn header_like_content_and_nested_b_path() {
        let diff = "diff --git a/b/x b/b/x\n--- a/b/x\n+++ b/b/x\n@@ -4 +9 @@\n--- old\n\\ No newline at end of file\n+++ new\n";
        let ann = annotate_unified_diff(diff, None);
        assert_eq!(ann.touched_files, ["b/x"]);
        assert_eq!(ann.changed_code_lines["b/x"], ["-- old", "++ new"]);
        assert!(ann.text.contains("L9     | +++ new"));
        assert_eq!(ann.added_lines["b/x"], HashSet::from([9]));
        assert_eq!(split_diff_by_file(diff), [("b/x".into(), diff.into())]);
    }

    #[test]
    fn splits_plain_headers_and_tracks_only_additions() {
        let a = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n same\n--- removed\n+++ added\n";
        let b = "--- /dev/null\n+++ b/b/y\n@@ -0,0 +1 @@\n+added";
        let raw = format!("{a}--- a/icon.svg\n+++ b/icon.svg\n@@ -1 +1 @@\n-a\n+b\n{b}");
        assert_eq!(
            split_diff_by_file(&raw),
            [("x".into(), a.into()), ("b/y".into(), b.into())]
        );
        let ann = annotate_unified_diff(&raw, None);
        assert_eq!(ann.text.matches("=== File:").count(), 2);
        assert_eq!(ann.valid_lines["x"], HashSet::from([1, 2]));
        assert_eq!(ann.added_lines["x"], HashSet::from([2]));
        assert_eq!(ann.added_lines["b/y"], HashSet::from([1]));
    }
}
