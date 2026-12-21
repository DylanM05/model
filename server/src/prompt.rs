//! Prompt assembly sharing `schema/system_prompt.txt` directly with the Python training pipeline.

use std::sync::OnceLock;

use crate::diff::AnnotatedDiff;

pub const DEFAULT_SYSTEM_PROMPT: &str = include_str!("../../schema/system_prompt.txt");

pub fn system_prompt() -> &'static str {
    static NORMALIZED: OnceLock<String> = OnceLock::new();
    NORMALIZED.get_or_init(|| DEFAULT_SYSTEM_PROMPT.replace("\r\n", "\n").trim().to_string())
}

pub fn build_review_user_prompt(
    annotated: &AnnotatedDiff,
    pr_title: Option<&str>,
    language: Option<&str>,
    repo_rules: &[String],
    repo_context: Option<&str>,
) -> String {
    let mut sections: Vec<String> = Vec::new();

    let mut meta = Vec::new();
    if let Some(title) = pr_title.map(str::trim).filter(|s| !s.is_empty()) {
        meta.push(format!("PR title: {title}"));
    }
    if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty()) {
        meta.push(format!("Language: {lang}"));
    }
    if !meta.is_empty() {
        sections.push(meta.join("\n"));
    }

    let cleaned_rules: Vec<&str> = repo_rules
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if !cleaned_rules.is_empty() {
        let bullets: Vec<String> = cleaned_rules.iter().map(|r| format!("- {r}")).collect();
        sections.push(format!("Repository rules:\n{}", bullets.join("\n")));
    }

    if let Some(ctx) = repo_context.map(str::trim).filter(|s| !s.is_empty()) {
        sections.push(format!("Repository context:\n{}", ctx.replace("\r\n", "\n")));
    }

    sections.push(format!("Diff:\n```diff\n{}\n```", annotated.text));
    sections.join("\n\n")
}

fn manifest(changed_files: &[String]) -> String {
    format!("Changed files:\n- {}", changed_files.join("\n- "))
}

pub fn build_file_review_user_prompt(
    file_annotated: &AnnotatedDiff,
    changed_files: &[String],
    pr_title: Option<&str>,
    language: Option<&str>,
    repo_rules: &[String],
    repo_context: Option<&str>,
) -> String {
    let prompt =
        build_review_user_prompt(file_annotated, pr_title, language, repo_rules, repo_context);
    let additions: usize = file_annotated
        .added_lines
        .values()
        .map(|lines| lines.len())
        .sum();
    format!("Review only the file in this diff ({additions} added lines). Use related definitions and callers to verify issues. Prefer anchors on added lines.\n\n{}\n\n{prompt}", manifest(changed_files))
}

pub fn build_cross_file_user_prompt(
    full_annotated: &AnnotatedDiff,
    changed_files: &[String],
    pr_title: Option<&str>,
    language: Option<&str>,
    repo_rules: &[String],
    repo_context: Option<&str>,
) -> String {
    let prompt =
        build_review_user_prompt(full_annotated, pr_title, language, repo_rules, repo_context);
    format!("Review only cross-file contracts. Check changed signatures against callers, data formats against consumers, and shared invariants across files. Explain both sides of each mismatch. Omit issues confined to one file.\n\n{}\n\n{prompt}", manifest(changed_files))
}
