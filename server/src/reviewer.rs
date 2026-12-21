use std::collections::HashSet;

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};

use crate::client::ReviewClient;
use crate::diff::{annotate_unified_diff, split_diff_by_file, AnnotatedDiff};
use crate::prompt::{
    build_cross_file_user_prompt, build_file_review_user_prompt, build_review_user_prompt,
    system_prompt,
};
use crate::repo_map::RepoMap;
use crate::schema::{filter_grounded_findings, CodeReviewOutput, Finding, Severity};

#[derive(ValueEnum, Deserialize, Serialize, Clone, Copy, Debug, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ReviewStrategy {
    Whole,
    #[default]
    FileByFile,
}

#[derive(Args, Clone, Copy, Default)]
pub struct ReviewOptions {
    #[arg(
        long,
        value_enum,
        env = "CODEREVIEW_STRATEGY",
        default_value = "file-by-file"
    )]
    pub strategy: ReviewStrategy,
    /// Skip the final cross-file contract check in file-by-file mode.
    #[arg(long)]
    pub no_cross_file_pass: bool,
}

pub struct ReviewInput<'a> {
    pub diff: &'a str,
    pub title: Option<&'a str>,
    pub language: Option<&'a str>,
    pub rules: &'a [String],
    pub context: Option<&'a str>,
    pub map: Option<&'a RepoMap>,
    pub budget: usize,
}

#[derive(Clone, Copy)]
enum Pass {
    Whole,
    File,
    CrossFile,
}

impl ReviewInput<'_> {
    fn build_pass_prompt(&self, annotated: &AnnotatedDiff, files: &[String], pass: Pass) -> String {
        let generated = self
            .map
            .map(|map| map.build_context_for_diff(annotated, self.budget));
        let context = self.context.or(generated.as_deref());
        match pass {
            Pass::Whole => {
                build_review_user_prompt(annotated, self.title, self.language, self.rules, context)
            }
            Pass::File => build_file_review_user_prompt(
                annotated,
                files,
                self.title,
                self.language,
                self.rules,
                context,
            ),
            Pass::CrossFile => build_cross_file_user_prompt(
                annotated,
                files,
                self.title,
                self.language,
                self.rules,
                context,
            ),
        }
    }

    async fn run_pass(
        &self,
        client: &ReviewClient,
        annotated: &AnnotatedDiff,
        files: &[String],
        pass: Pass,
        dry_run: bool,
    ) -> Result<CodeReviewOutput> {
        let prompt = self.build_pass_prompt(annotated, files, pass);
        if dry_run {
            println!(
                "=== USER PROMPT ({} chars) ===\n{}",
                prompt.chars().count(),
                prompt
            );
            return Ok(CodeReviewOutput {
                summary: String::new(),
                findings: Vec::new(),
            });
        }
        let (result, _) = match pass {
            Pass::Whole => client.review(system_prompt(), &prompt).await?,
            Pass::File | Pass::CrossFile => {
                client
                    .review_with_max_tokens(system_prompt(), &prompt, 1536)
                    .await?
            }
        };
        Ok(result)
    }
}

/// Assemble the exact user prompt(s) that `run_review_pipeline` sends for a given input and options.
pub fn assemble_prompts(input: &ReviewInput<'_>, options: ReviewOptions) -> Vec<String> {
    let full = annotate_unified_diff(input.diff, None);
    let files = &full.touched_files;
    match options.strategy {
        ReviewStrategy::Whole => vec![input.build_pass_prompt(&full, files, Pass::Whole)],
        ReviewStrategy::FileByFile => {
            let mut prompts = Vec::new();
            for (path, raw) in split_diff_by_file(input.diff) {
                let file = annotate_unified_diff(&raw, Some(&path));
                prompts.push(input.build_pass_prompt(&file, files, Pass::File));
            }
            if !options.no_cross_file_pass && files.len() >= 2 {
                prompts.push(input.build_pass_prompt(&full, files, Pass::CrossFile));
            }
            prompts
        }
    }
}

fn deduplicate(findings: &mut Vec<Finding>) {
    let mut seen = HashSet::new();
    findings.retain(|f| seen.insert((f.file.clone(), f.line, f.title.to_lowercase())));
}

fn summary(findings: &[Finding], files: usize) -> String {
    if files == 0 {
        return "No reviewable files in the diff.".into();
    }
    let noun = if files == 1 { "file" } else { "files" };
    if findings.is_empty() {
        return format!("Reviewed {files} {noun} and found no actionable issues.");
    }
    let (mut critical, mut high, mut medium, mut low) = (0usize, 0usize, 0usize, 0usize);
    for f in findings {
        match f.severity {
            Severity::Critical => critical += 1,
            Severity::High => high += 1,
            Severity::Medium => medium += 1,
            Severity::Low => low += 1,
        }
    }
    format!("Reviewed {files} {noun} and found {critical} critical, {high} high, {medium} medium and {low} low severity issues.")
}

pub async fn run_review_pipeline(
    client: &ReviewClient,
    input: ReviewInput<'_>,
    options: ReviewOptions,
    dry_run: bool,
) -> Result<(CodeReviewOutput, usize, Vec<String>)> {
    let full = annotate_unified_diff(input.diff, None);
    let files = &full.touched_files;
    if dry_run {
        println!("=== SYSTEM PROMPT ===\n{}\n", system_prompt());
    }
    let review = match options.strategy {
        ReviewStrategy::Whole => {
            input
                .run_pass(client, &full, files, Pass::Whole, dry_run)
                .await?
        }
        ReviewStrategy::FileByFile => {
            let mut findings = Vec::new();
            for (path, raw) in split_diff_by_file(input.diff) {
                let file = annotate_unified_diff(&raw, Some(&path));
                let result = input
                    .run_pass(client, &file, files, Pass::File, dry_run)
                    .await
                    .with_context(|| format!("reviewing {path}"))?;
                findings.extend(result.findings);
            }
            if !options.no_cross_file_pass && files.len() >= 2 {
                let result = input
                    .run_pass(client, &full, files, Pass::CrossFile, dry_run)
                    .await
                    .context("reviewing cross-file contracts")?;
                findings.extend(result.findings);
            }
            deduplicate(&mut findings);
            CodeReviewOutput {
                summary: String::new(),
                findings,
            }
        }
    };
    let (mut review, dropped) = filter_grounded_findings(review, &full.valid_lines);
    if matches!(options.strategy, ReviewStrategy::FileByFile)
        || review.summary.chars().count() > 400
    {
        review.summary = summary(&review.findings, files.len());
    }
    Ok((review, dropped, full.touched_files))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Category;

    fn finding(file: &str, line: usize, title: &str) -> Finding {
        Finding {
            file: file.into(),
            line,
            title: title.into(),
            comment: "failure".into(),
            category: Category::Bug,
            severity: Severity::High,
            suggestion: None,
        }
    }

    #[test]
    fn dedup_keeps_first_and_distinct_locations_and_titles() {
        let mut findings = vec![
            finding("x", 1, "Bug"),
            finding("x", 1, "BUG"),
            finding("x", 2, "Bug"),
            finding("y", 1, "Bug"),
            finding("x", 1, "Other"),
        ];
        deduplicate(&mut findings);
        assert_eq!(findings.len(), 4);
        assert_eq!(findings[0].title, "Bug");
    }

    #[test]
    fn summary_is_bounded_and_order_independent() {
        let mut findings = vec![finding("x", 1, &"a".repeat(1000)), finding("y", 1, "Bug")];
        findings[0].severity = Severity::Critical;
        let result = summary(&findings, usize::MAX);
        findings.reverse();
        assert_eq!(result, summary(&findings, usize::MAX));
        assert!(result.contains("1 critical, 1 high"));
        assert!(result.chars().count() <= 400);
        assert!(summary(&[], 1).contains("no actionable issues"));
    }
}
