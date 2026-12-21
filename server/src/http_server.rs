//! Fast Axum HTTP API for local or homelab code review serving.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::{error, info, warn};

use crate::client::ReviewClient;
use crate::github::{
    sync_cached_checkout, verify_webhook_signature, GitHubClient, PrRef, PullRequestWebhookEvent,
};
use crate::repo_map::{discover_repo_rules, RepoMap};
use crate::reviewer::{run_review_pipeline, ReviewInput, ReviewOptions, ReviewStrategy};
use crate::schema::CodeReviewOutput;

#[derive(Clone)]
pub struct AppState {
    pub client: ReviewClient,
    pub options: ReviewOptions,
    pub context_budget_chars: usize,
    pub github: GitHubClient,
    pub webhook_secret: Option<String>,
    pub repo_cache_dir: Option<PathBuf>,
    pub github_token: Option<String>,
    pub skip_clean_comments: bool,
}

#[derive(Deserialize)]
pub struct ReviewRequest {
    pub diff: String,
    pub strategy: Option<ReviewStrategy>,
    pub cross_file_pass: Option<bool>,
    #[serde(default)]
    pub pr_title: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub repo_path: Option<PathBuf>,
    #[serde(default)]
    pub repo_rules: Vec<String>,
    #[serde(default)]
    pub repo_context: Option<String>,
}

#[derive(Serialize)]
pub struct ReviewApiResponse {
    pub review: CodeReviewOutput,
    pub dropped_ungrounded_findings: usize,
    pub touched_files: Vec<String>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn handle_review(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ReviewRequest>,
) -> Result<Json<ReviewApiResponse>, (StatusCode, String)> {
    if req.diff.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "diff must not be empty".to_string(),
        ));
    }

    let mut rules = req.repo_rules;
    let mut map = None;
    if let Some(path) = req.repo_path {
        if rules.is_empty() {
            rules = discover_repo_rules(&path);
        }
        if req.repo_context.is_none() {
            map = Some(
                tokio::task::spawn_blocking(move || RepoMap::index_directory(&path))
                    .await
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
                    .map_err(|e| {
                        (
                            StatusCode::BAD_REQUEST,
                            format!("failed to index repo_path: {e}"),
                        )
                    })?,
            );
        }
    }
    let options = ReviewOptions {
        strategy: req.strategy.unwrap_or(state.options.strategy),
        no_cross_file_pass: !req
            .cross_file_pass
            .unwrap_or(!state.options.no_cross_file_pass),
    };
    let (grounded, dropped, touched_files) = run_review_pipeline(
        &state.client,
        ReviewInput {
            diff: &req.diff,
            title: req.pr_title.as_deref(),
            language: req.language.as_deref(),
            rules: &rules,
            context: req.repo_context.as_deref(),
            map: map.as_ref(),
            budget: state.context_budget_chars,
        },
        options,
        false,
    )
    .await
    .map_err(|e| {
        (
            StatusCode::BAD_GATEWAY,
            format!("review inference failed: {e:#}"),
        )
    })?;

    Ok(Json(ReviewApiResponse {
        review: grounded,
        dropped_ungrounded_findings: dropped,
        touched_files,
    }))
}

/// Repo context and rules gathered from a synced checkout of the PR head.
pub struct CheckoutContext {
    pub map: RepoMap,
    pub repo_rules: Vec<String>,
}

/// Sync `cache_dir/<owner>/<repo>` to `head_sha`, index it, and build diff-focused context.
/// Blocking (git + tree-sitter); call from `spawn_blocking` in async code.
pub fn build_checkout_context(
    cache_dir: &Path,
    pr: &PrRef,
    clone_url: &str,
    head_sha: &str,
    token: Option<&str>,
) -> Result<CheckoutContext> {
    let repo_dir = sync_cached_checkout(cache_dir, pr, clone_url, head_sha, token)?;
    let map = RepoMap::index_directory(&repo_dir)
        .with_context(|| format!("failed to index checkout {}", repo_dir.display()))?;
    Ok(CheckoutContext {
        map,
        repo_rules: discover_repo_rules(&repo_dir),
    })
}

fn status_json(code: StatusCode, body: serde_json::Value) -> Response {
    (code, Json(body)).into_response()
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

async fn handle_github_webhook(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(secret) = state.webhook_secret.as_deref().filter(|s| !s.is_empty()) {
        let valid = header_str(&headers, "x-hub-signature-256")
            .map(|sig| verify_webhook_signature(secret, &body, sig))
            .unwrap_or(false);
        if !valid {
            return status_json(
                StatusCode::UNAUTHORIZED,
                json!({"error": "missing or invalid X-Hub-Signature-256"}),
            );
        }
    }

    match header_str(&headers, "x-github-event") {
        Some("ping") => return status_json(StatusCode::OK, json!({"status": "pong"})),
        Some("pull_request") => {}
        _ => return status_json(StatusCode::OK, json!({"status": "ignored"})),
    }

    let event: PullRequestWebhookEvent = match serde_json::from_slice(&body) {
        Ok(ev) => ev,
        Err(e) => {
            return status_json(
                StatusCode::BAD_REQUEST,
                json!({"error": format!("invalid pull_request payload: {e}")}),
            )
        }
    };

    let relevant = matches!(event.action.as_str(), "opened" | "reopened" | "synchronize");
    if !relevant || event.pull_request.draft {
        return status_json(StatusCode::OK, json!({"status": "ignored"}));
    }

    let pr = PrRef {
        owner: event.repository.owner.login.clone(),
        repo: event.repository.name.clone(),
        number: event.number,
    };
    let pr_label = format!("{}#{}", pr.full_name(), pr.number);
    info!("accepted pull_request {} for {pr_label}", event.action);

    let job_label = pr_label.clone();
    tokio::spawn(async move {
        if let Err(e) = run_webhook_review(state, pr, event).await {
            error!("review job for {job_label} failed: {e:#}");
        }
    });

    status_json(
        StatusCode::ACCEPTED,
        json!({"status": "accepted", "pr": pr_label}),
    )
}

async fn run_webhook_review(
    state: Arc<AppState>,
    pr: PrRef,
    event: PullRequestWebhookEvent,
) -> Result<()> {
    let head_sha = event.pull_request.head.sha;
    let raw_diff = state.github.fetch_pr_diff(&pr).await?;
    if raw_diff.trim().is_empty() {
        info!(
            "{}#{} has an empty diff; skipping",
            pr.full_name(),
            pr.number
        );
        return Ok(());
    }

    let mut repo_rules = Vec::new();
    let mut repo_map = None;
    if let Some(cache_dir) = state.repo_cache_dir.clone() {
        let pr_c = pr.clone();
        let clone_url = event.repository.clone_url;
        let sha = head_sha.clone();
        let token = state.github_token.clone();
        let built = tokio::task::spawn_blocking(move || {
            build_checkout_context(&cache_dir, &pr_c, &clone_url, &sha, token.as_deref())
        })
        .await
        .context("checkout task panicked")?;
        match built {
            Ok(ctx) => {
                repo_rules = ctx.repo_rules;
                repo_map = Some(ctx.map);
            }
            Err(e) => warn!(
                "checkout/index failed for {}#{}; falling back to diff-only review: {e:#}",
                pr.full_name(),
                pr.number
            ),
        }
    }

    let (grounded, dropped, _) = run_review_pipeline(
        &state.client,
        ReviewInput {
            diff: &raw_diff,
            title: Some(&event.pull_request.title),
            language: None,
            rules: &repo_rules,
            context: None,
            map: repo_map.as_ref(),
            budget: state.context_budget_chars,
        },
        state.options,
        false,
    )
    .await?;

    if state.skip_clean_comments && grounded.findings.is_empty() {
        info!(
            "{}#{}: no findings; skipping clean comment",
            pr.full_name(),
            pr.number
        );
        return Ok(());
    }

    state
        .github
        .post_pr_review(&pr, &head_sha, &grounded, dropped)
        .await?;
    info!(
        "posted review to {}#{} ({} finding(s), {dropped} dropped)",
        pr.full_name(),
        pr.number,
        grounded.findings.len()
    );
    Ok(())
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/review", post(handle_review))
        .route("/v1/webhooks/github", post(handle_github_webhook))
        .with_state(state)
}

pub async fn run_server(bind: SocketAddr, state: AppState) -> Result<()> {
    let app = build_router(Arc::new(state));

    info!("codereview HTTP server listening on http://{bind}");
    let listener = tokio::net::TcpListener::bind(bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::InferenceConfig;
    use axum::body::Body;
    use axum::http::Request;
    use hmac::{Hmac, Mac};
    use sha2::Sha256;
    use tower::ServiceExt;

    const SECRET: &str = "test-webhook-secret";

    fn test_state(secret: Option<&str>) -> Arc<AppState> {
        let client = ReviewClient::new(InferenceConfig {
            base_url: "http://127.0.0.1:9/v1".to_string(),
            model: "test".to_string(),
            api_key: None,
            temperature: 0.0,
            max_tokens: 16,
            timeout_secs: 1,
        })
        .unwrap();
        Arc::new(AppState {
            client,
            options: ReviewOptions::default(),
            context_budget_chars: 1000,
            github: GitHubClient::new(None, Some("http://127.0.0.1:9".to_string())).unwrap(),
            webhook_secret: secret.map(str::to_string),
            repo_cache_dir: None,
            github_token: None,
            skip_clean_comments: false,
        })
    }

    fn sign(payload: &[u8]) -> String {
        let mut mac = Hmac::<Sha256>::new_from_slice(SECRET.as_bytes()).unwrap();
        mac.update(payload);
        format!("sha256={}", hex::encode(mac.finalize().into_bytes()))
    }

    fn webhook(event: &str, payload: &'static [u8], sig: Option<String>) -> Request<Body> {
        let mut req = Request::builder()
            .method("POST")
            .uri("/v1/webhooks/github")
            .header("content-type", "application/json")
            .header("X-GitHub-Event", event);
        if let Some(sig) = sig {
            req = req.header("X-Hub-Signature-256", sig);
        }
        req.body(Body::from(payload)).unwrap()
    }

    async fn send(state: Arc<AppState>, req: Request<Body>) -> (StatusCode, serde_json::Value) {
        let resp = build_router(state).oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
        (status, body)
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let req = Request::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap();
        let (status, body) = send(test_state(None), req).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ok");
    }

    #[tokio::test]
    async fn webhook_ping_returns_pong_with_valid_signature() {
        let payload: &'static [u8] = br#"{"zen":"Keep it simple."}"#;
        let (status, body) = send(
            test_state(Some(SECRET)),
            webhook("ping", payload, Some(sign(payload))),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "pong");
    }

    #[tokio::test]
    async fn webhook_ping_without_secret_configured_returns_pong() {
        let (status, body) = send(test_state(None), webhook("ping", b"{}", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "pong");
    }

    #[tokio::test]
    async fn webhook_missing_signature_is_unauthorized() {
        let (status, _) = send(test_state(Some(SECRET)), webhook("ping", b"{}", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn webhook_bad_signature_is_unauthorized() {
        let payload: &'static [u8] = b"{}";
        let bad = sign(b"different payload");
        let (status, _) = send(
            test_state(Some(SECRET)),
            webhook("ping", payload, Some(bad)),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn webhook_non_pr_event_is_ignored() {
        let payload: &'static [u8] = br#"{"ref":"refs/heads/main"}"#;
        let (status, body) = send(
            test_state(Some(SECRET)),
            webhook("push", payload, Some(sign(payload))),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ignored");
    }

    #[tokio::test]
    async fn webhook_closed_and_draft_prs_are_ignored() {
        let closed: &'static [u8] = br#"{"action":"closed","number":7,
            "pull_request":{"title":"t","draft":false,"head":{"sha":"abc"}},
            "repository":{"name":"r","owner":{"login":"o"},"clone_url":"https://github.com/o/r.git"}}"#;
        let (status, body) = send(
            test_state(Some(SECRET)),
            webhook("pull_request", closed, Some(sign(closed))),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ignored");

        let draft: &'static [u8] = br#"{"action":"opened","number":7,
            "pull_request":{"title":"t","draft":true,"head":{"sha":"abc"}},
            "repository":{"name":"r","owner":{"login":"o"},"clone_url":"https://github.com/o/r.git"}}"#;
        let (status, body) = send(
            test_state(Some(SECRET)),
            webhook("pull_request", draft, Some(sign(draft))),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ignored");
    }

    #[tokio::test]
    async fn review_modes_use_expected_prompts_budgets_and_grounding() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mock = Router::new().route("/chat/completions", post(move |Json(body): Json<serde_json::Value>| async move {
            tx.send(body).unwrap();
            let content = json!({"summary":"model summary","findings":[
                {"file":"x","line":1,"title":"Issue","comment":"Details","category":"bug","severity":"high"},
                {"file":"y","line":42,"title":"Invalid","comment":"Details","category":"bug","severity":"high"}
            ]});
            Json(json!({"choices":[{"message":{"content":content.to_string()}}]}))
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut state = test_state(None);
        Arc::make_mut(&mut state).client = ReviewClient::new(InferenceConfig {
            base_url: format!("http://{}", listener.local_addr().unwrap()),
            model: "mock".into(),
            api_key: None,
            temperature: 0.0,
            max_tokens: 3072,
            timeout_secs: 5,
        })
        .unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });
        for (strategy, cross, calls, budget) in [
            (None, None, 3, 1536),
            (Some("file-by-file"), Some(false), 2, 1536),
            (Some("whole"), None, 1, 3072),
        ] {
            let req = Request::builder().method("POST").uri("/v1/review").header("content-type","application/json")
                .body(Body::from(json!({
                    "diff":"--- a/x\n+++ b/x\n@@ -0,0 +1 @@\n+first\n--- a/y\n+++ b/y\n@@ -0,0 +1 @@\n+second\n",
                    "pr_title":"Update API", "repo_rules":["Check types"], "repo_context":"Caller definitions",
                    "strategy":strategy, "cross_file_pass":cross
                }).to_string())).unwrap();
            let (status, body) = send(state.clone(), req).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(body["review"]["findings"].as_array().unwrap().len(), 1);
            assert_eq!(body["dropped_ungrounded_findings"], 1);
            for i in 0..calls {
                let request = rx.try_recv().unwrap();
                assert_eq!(request["max_tokens"], budget);
                let prompt = request["messages"][1]["content"].as_str().unwrap();
                for text in ["Update API", "Check types", "Caller definitions"] {
                    assert!(prompt.contains(text));
                }
                if calls > 1 {
                    assert!(prompt.contains("Changed files:\n- x\n- y"));
                    assert_eq!(prompt.contains("only cross-file contracts"), i == 2);
                    assert_eq!(prompt.contains("+first"), i != 1);
                    assert_eq!(prompt.contains("+second"), i != 0);
                }
            }
            assert!(rx.try_recv().is_err());
        }
        server.abort();
    }
}
