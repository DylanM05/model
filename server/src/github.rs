//! GitHub PR client, HMAC-SHA256 webhook verification, repo cache sync, and inline review posting.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use hmac::{Hmac, Mac};
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, AUTHORIZATION, USER_AGENT};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use sha2::Sha256;

use crate::schema::{CodeReviewOutput, Finding};

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrRef {
    pub owner: String,
    pub repo: String,
    pub number: u64,
}

impl PrRef {
    pub fn full_name(&self) -> String {
        format!("{}/{}", self.owner, self.repo)
    }

    /// Parse `https://github.com/owner/repo/pull/123` into a `PrRef`.
    pub fn parse_url(url: &str) -> Result<Self> {
        let trimmed = url.trim().trim_end_matches('/');
        let without_scheme = trimmed
            .strip_prefix("https://github.com/")
            .or_else(|| trimmed.strip_prefix("http://github.com/"))
            .context("PR URL must start with https://github.com/")?;

        let parts: Vec<&str> = without_scheme.split('/').collect();
        if parts.len() < 4 || parts[2] != "pull" {
            bail!("expected https://github.com/<owner>/<repo>/pull/<number>");
        }
        let number = parts[3]
            .parse::<u64>()
            .context("invalid pull request number in URL")?;

        Ok(Self {
            owner: parts[0].to_string(),
            repo: parts[1].to_string(),
            number,
        })
    }
}

#[derive(Debug, Deserialize)]
pub struct PullRequestWebhookEvent {
    pub action: String,
    pub number: u64,
    pub pull_request: WebhookPullRequest,
    pub repository: WebhookRepository,
}

#[derive(Debug, Deserialize)]
pub struct WebhookPullRequest {
    pub title: String,
    #[serde(default)]
    pub draft: bool,
    pub head: WebhookRef,
}

#[derive(Debug, Deserialize)]
pub struct WebhookRef {
    pub sha: String,
}

#[derive(Debug, Deserialize)]
pub struct WebhookRepository {
    pub name: String,
    pub owner: WebhookOwner,
    pub clone_url: String,
}

#[derive(Debug, Deserialize)]
pub struct WebhookOwner {
    pub login: String,
}

#[derive(Debug, Deserialize)]
pub struct PullRequestMeta {
    pub title: String,
    pub head: WebhookRef,
    pub base: PullRequestBase,
}

#[derive(Debug, Deserialize)]
pub struct PullRequestBase {
    pub repo: PullRequestRepo,
}

#[derive(Debug, Deserialize)]
pub struct PullRequestRepo {
    pub clone_url: String,
}

#[derive(Debug, Serialize)]
struct CreateReviewRequest {
    commit_id: String,
    body: String,
    event: &'static str,
    comments: Vec<InlineReviewComment>,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct InlineReviewComment {
    pub path: String,
    pub line: usize,
    pub side: &'static str,
    pub body: String,
}

/// Verify GitHub's `X-Hub-Signature-256` header (`sha256=<hex>`) in constant time.
pub fn verify_webhook_signature(secret: &str, payload: &[u8], signature_header: &str) -> bool {
    let Some(hex_sig) = signature_header.trim().strip_prefix("sha256=") else {
        return false;
    };
    let Ok(sig_bytes) = hex::decode(hex_sig) else {
        return false;
    };
    let Ok(mut mac) = HmacSha256::new_from_slice(secret.as_bytes()) else {
        return false;
    };
    mac.update(payload);
    mac.verify_slice(&sig_bytes).is_ok()
}

/// Format a single grounded finding into a GitHub inline review comment with optional suggestion block.
pub fn format_inline_comment(finding: &Finding) -> InlineReviewComment {
    let severity = format!("{:?}", finding.severity).to_uppercase();
    let category = format!("{:?}", finding.category).to_lowercase();
    let mut body = format!(
        "**[{severity} / {category}] {}**\n\n{}",
        finding.title, finding.comment
    );

    if let Some(ref suggestion) = finding.suggestion {
        let trimmed = suggestion.trim_end();
        if !trimmed.is_empty() {
            body.push_str("\n\n```suggestion\n");
            body.push_str(trimmed);
            body.push_str("\n```");
        }
    }

    InlineReviewComment {
        path: finding.file.clone(),
        line: finding.line,
        side: "RIGHT",
        body,
    }
}

/// Format the top-level GitHub review summary body.
pub fn format_review_summary(review: &CodeReviewOutput, dropped_ungrounded: usize) -> String {
    let mut body = format!("### Automated Code Review\n\n{}", review.summary);
    if review.findings.is_empty() {
        body.push_str("\n\nNo actionable issues found in this diff.");
    } else {
        body.push_str(&format!(
            "\n\nFound **{}** actionable issue(s) anchored inline below.",
            review.findings.len()
        ));
    }
    if dropped_ungrounded > 0 {
        body.push_str(&format!(
            "\n\n<sub>Filtered {dropped_ungrounded} ungrounded finding(s) outside the PR diff.</sub>"
        ));
    }
    body
}

#[derive(Debug, Clone)]
pub struct GitHubClient {
    http: Client,
    api_base: String,
    token: Option<String>,
}

impl GitHubClient {
    pub fn new(token: Option<String>, api_base: Option<String>) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .context("failed to build GitHub HTTP client")?;
        Ok(Self {
            http,
            api_base: api_base
                .unwrap_or_else(|| "https://api.github.com".to_string())
                .trim_end_matches('/')
                .to_string(),
            token,
        })
    }

    fn base_headers(&self, accept: &'static str) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        headers.insert(USER_AGENT, HeaderValue::from_static("codereview-server/0.1"));
        headers.insert(ACCEPT, HeaderValue::from_static(accept));
        if let Some(ref token) = self.token {
            if !token.trim().is_empty() {
                let val = HeaderValue::from_str(&format!("Bearer {}", token.trim()))
                    .context("invalid GITHUB_TOKEN header characters")?;
                headers.insert(AUTHORIZATION, val);
            }
        }
        Ok(headers)
    }

    pub async fn fetch_pr_meta(&self, pr: &PrRef) -> Result<PullRequestMeta> {
        let url = format!(
            "{}/repos/{}/{}/pulls/{}",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let resp = self
            .http
            .get(&url)
            .headers(self.base_headers("application/vnd.github+json")?)
            .send()
            .await
            .with_context(|| format!("failed to fetch PR metadata from {url}"))?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            bail!("GitHub PR metadata returned HTTP {status}: {text}");
        }
        serde_json::from_str(&text).context("failed to parse GitHub PR metadata JSON")
    }

    pub async fn fetch_pr_diff(&self, pr: &PrRef) -> Result<String> {
        let url = format!(
            "{}/repos/{}/{}/pulls/{}",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let resp = self
            .http
            .get(&url)
            .headers(self.base_headers("application/vnd.github.v3.diff")?)
            .send()
            .await
            .with_context(|| format!("failed to fetch PR diff from {url}"))?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            bail!("GitHub PR diff returned HTTP {status}: {text}");
        }
        Ok(text)
    }

    pub async fn post_pr_review(
        &self,
        pr: &PrRef,
        commit_sha: &str,
        review: &CodeReviewOutput,
        dropped_ungrounded: usize,
    ) -> Result<()> {
        if self.token.as_deref().map(str::trim).unwrap_or("").is_empty() {
            bail!("GITHUB_TOKEN is required to post pull request reviews");
        }

        let url = format!(
            "{}/repos/{}/{}/pulls/{}/reviews",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let payload = CreateReviewRequest {
            commit_id: commit_sha.to_string(),
            body: format_review_summary(review, dropped_ungrounded),
            event: "COMMENT",
            comments: review.findings.iter().map(format_inline_comment).collect(),
        };

        let resp = self
            .http
            .post(&url)
            .headers(self.base_headers("application/vnd.github+json")?)
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("failed to post review to {url}"))?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("GitHub review post returned HTTP {status}: {text}");
        }
        Ok(())
    }
}

/// Maintain a local shallow git checkout under `cache_dir/<owner>/<repo>` synced to `head_sha`
/// so `RepoMap` can index the PR's full codebase architecture.
pub fn sync_cached_checkout(
    cache_dir: &Path,
    pr: &PrRef,
    clone_url: &str,
    head_sha: &str,
    token: Option<&str>,
) -> Result<PathBuf> {
    let repo_dir = cache_dir.join(&pr.owner).join(&pr.repo);
    std::fs::create_dir_all(repo_dir.parent().unwrap_or(cache_dir))?;

    let auth_url = match token.map(str::trim).filter(|t| !t.is_empty()) {
        Some(tok) if clone_url.starts_with("https://") => {
            clone_url.replacen("https://", &format!("https://x-access-token:{tok}@"), 1)
        }
        _ => clone_url.to_string(),
    };

    if !repo_dir.join(".git").exists() {
        run_git_cmd(
            cache_dir,
            &["clone", "--filter=blob:none", "--no-checkout", &auth_url, repo_dir.to_str().unwrap_or(".")],
        )?;
    } else {
        // Ensure origin URL has current credentials if needed, then fetch target PR ref/SHA
        run_git_cmd(&repo_dir, &["remote", "set-url", "origin", &auth_url])?;
    }

    let pr_refspec = format!("refs/pull/{}/head", pr.number);
    let fetch_sha = run_git_cmd(&repo_dir, &["fetch", "--depth=1", "origin", head_sha]);
    if fetch_sha.is_err() {
        run_git_cmd(&repo_dir, &["fetch", "--depth=1", "origin", &pr_refspec])?;
    }

    run_git_cmd(&repo_dir, &["checkout", "--force", "FETCH_HEAD"])?;
    Ok(repo_dir)
}

fn run_git_cmd(cwd: &Path, args: &[&str]) -> Result<()> {
    let output = Command::new("git")
        .current_dir(cwd)
        .args(args)
        .output()
        .with_context(|| format!("failed to run git {:?}", args.first()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        // Never leak embedded auth tokens in error messages
        let sanitized = redact_token(&stderr);
        bail!("git {:?} failed: {}", args.first(), sanitized.trim());
    }
    Ok(())
}

fn redact_token(text: &str) -> String {
    if let Some(idx) = text.find("x-access-token:") {
        if let Some(at) = text[idx..].find('@') {
            let mut out = String::with_capacity(text.len());
            out.push_str(&text[..idx]);
            out.push_str("x-access-token:***@");
            out.push_str(&text[idx + at + 1..]);
            return out;
        }
    }
    text.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{Category, Severity};

    #[test]
    fn parses_github_pr_url() {
        let parsed = PrRef::parse_url("https://github.com/DylanM05/model/pull/42/").unwrap();
        assert_eq!(parsed.owner, "DylanM05");
        assert_eq!(parsed.repo, "model");
        assert_eq!(parsed.number, 42);
        assert!(PrRef::parse_url("https://example.com/a/b/pull/1").is_err());
    }

    #[test]
    fn verifies_hmac_sha256_webhook_signature() {
        let secret = "super-secret-key";
        let payload = br#"{"action":"opened"}"#;

        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(payload);
        let sig = format!("sha256={}", hex::encode(mac.finalize().into_bytes()));

        assert!(verify_webhook_signature(secret, payload, &sig));
        assert!(!verify_webhook_signature("wrong-secret", payload, &sig));
        assert!(!verify_webhook_signature(secret, b"tampered", &sig));
        assert!(!verify_webhook_signature(secret, payload, "sha1=deadbeef"));
    }

    #[test]
    fn formats_inline_comment_with_suggestion_block() {
        let finding = Finding {
            file: "app/db.py".to_string(),
            line: 15,
            severity: Severity::Critical,
            category: Category::Security,
            title: "SQL injection".to_string(),
            comment: "Use parameterized queries.".to_string(),
            suggestion: Some("cur.execute(\"SELECT * FROM users WHERE email = %s\", (email,))".to_string()),
        };
        let comment = format_inline_comment(&finding);
        assert_eq!(comment.path, "app/db.py");
        assert_eq!(comment.line, 15);
        assert_eq!(comment.side, "RIGHT");
        assert!(comment.body.contains("**[CRITICAL / security] SQL injection**"));
        assert!(comment.body.contains("```suggestion\ncur.execute("));
    }

    #[test]
    fn redacts_tokens_in_git_errors() {
        let msg = "fatal: repository 'https://x-access-token:ghp_secret123@github.com/a/b.git' not found";
        let clean = redact_token(msg);
        assert!(!clean.contains("ghp_secret123"));
        assert!(clean.contains("x-access-token:***@github.com"));
    }
}
