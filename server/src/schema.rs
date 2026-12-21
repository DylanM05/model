//! Structured review output matching `schema/review_output.schema.json`.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Critical,
    High,
    Medium,
    Low,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Category {
    Bug,
    Security,
    Performance,
    Correctness,
    Maintainability,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Finding {
    pub file: String,
    pub line: usize,
    pub severity: Severity,
    pub category: Category,
    pub title: String,
    pub comment: String,
    #[serde(default)]
    pub suggestion: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeReviewOutput {
    pub summary: String,
    #[serde(default)]
    pub findings: Vec<Finding>,
}

fn think_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<think>.*?</think>").expect("valid think regex"))
}

fn code_fence_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)```(?:json)?\s*(\{.*\})\s*```").expect("valid code fence regex")
    })
}

/// Remove `<think>...</think>` blocks and optional markdown fences to isolate JSON.
pub fn strip_thinking_and_extract_json(raw: &str) -> String {
    let cleaned = think_regex().replace_all(raw, "");
    let trimmed = cleaned.trim();

    if let Some(caps) = code_fence_regex().captures(trimmed) {
        if let Some(m) = caps.get(1) {
            return m.as_str().trim().to_string();
        }
    }

    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if end > start {
            return trimmed[start..=end].to_string();
        }
    }

    trimmed.to_string()
}

/// Parse and validate raw model output against the shared review contract.
pub fn parse_review_response(raw: &str) -> Result<CodeReviewOutput> {
    let json_str = strip_thinking_and_extract_json(raw);
    let parsed: CodeReviewOutput =
        serde_json::from_str(&json_str).context("failed to parse model review JSON")?;

    if parsed.summary.trim().is_empty() {
        bail!("review summary must not be empty");
    }
    for f in &parsed.findings {
        if f.file.trim().is_empty() {
            bail!("finding file path must not be empty");
        }
        if f.line == 0 {
            bail!("finding line number must be >= 1");
        }
        if f.title.trim().is_empty() || f.comment.trim().is_empty() {
            bail!("finding title and comment must not be empty");
        }
    }

    Ok(parsed)
}

/// Drop or report findings whose `(file, line)` is not grounded in the annotated diff.
pub fn filter_grounded_findings(
    mut review: CodeReviewOutput,
    valid_lines: &HashMap<String, HashSet<usize>>,
) -> (CodeReviewOutput, usize) {
    let before = review.findings.len();
    review.findings.retain(|f| {
        valid_lines
            .get(&f.file)
            .map(|set| set.contains(&f.line))
            .unwrap_or(false)
    });
    let dropped = before.saturating_sub(review.findings.len());
    (review, dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_thinking_and_fenced_json() {
        let raw = r#"<think>
Checking line 15 for SQL injection.
</think>
```json
{
  "summary": "SQL injection in user lookup.",
  "findings": [
    {
      "file": "app/db.py",
      "line": 15,
      "severity": "critical",
      "category": "security",
      "title": "SQL injection via f-string",
      "comment": "Interpolating email directly into SQL allows query injection.",
      "suggestion": null
    }
  ]
}
```"#;
        let parsed = parse_review_response(raw).expect("valid review");
        assert_eq!(parsed.findings.len(), 1);
        assert_eq!(parsed.findings[0].file, "app/db.py");
        assert_eq!(parsed.findings[0].line, 15);
        assert_eq!(parsed.findings[0].category, Category::Security);
    }

    #[test]
    fn rejects_unknown_fields() {
        let raw = r#"{"summary":"ok","findings":[],"extra":true}"#;
        assert!(parse_review_response(raw).is_err());
    }

    #[test]
    fn filters_ungrounded_findings() {
        let raw = r#"{
          "summary": "Two findings",
          "findings": [
            {"file":"a.rs","line":10,"severity":"high","category":"bug","title":"A","comment":"Real"},
            {"file":"a.rs","line":999,"severity":"low","category":"bug","title":"B","comment":"Hallucinated"}
          ]
        }"#;
        let parsed = parse_review_response(raw).unwrap();
        let mut valid = HashMap::new();
        valid.insert("a.rs".to_string(), HashSet::from([10, 11]));
        let (filtered, dropped) = filter_grounded_findings(parsed, &valid);
        assert_eq!(dropped, 1);
        assert_eq!(filtered.findings.len(), 1);
        assert_eq!(filtered.findings[0].line, 10);
    }
}
