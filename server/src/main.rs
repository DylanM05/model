mod client;
mod diff;
mod git;
mod github;
mod http_server;
mod prompt;
mod repo_map;
mod reviewer;
mod schema;

use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

use crate::client::{InferenceConfig, ReviewClient};
use crate::diff::annotate_unified_diff;
use crate::git::run_git_diff;
use crate::github::{GitHubClient, PrRef};
use crate::http_server::{build_checkout_context, run_server, AppState};
use crate::prompt::system_prompt;
use crate::repo_map::{discover_repo_rules, RepoMap};
use crate::reviewer::{assemble_prompts, run_review_pipeline, ReviewInput, ReviewOptions};
use crate::schema::CodeReviewOutput;

#[derive(Parser)]
#[command(
    name = "codereview",
    version,
    about = "Fast local codebase mapper and AI code reviewer powered by local GGUF models."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Index a repository with tree-sitter and print its architecture map.
    Map {
        #[arg(default_value = ".")]
        repo: PathBuf,
        /// Output full JSON index instead of compact text summary.
        #[arg(long)]
        json: bool,
        /// Character budget for the compact summary.
        #[arg(long, default_value_t = 12000)]
        max_chars: usize,
    },

    /// Dump exact `RepoMap::build_context_for_diff` output for a diff file using the serving budget.
    Context {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long)]
        diff_file: PathBuf,
        #[arg(long, default_value_t = 16000)]
        context_chars: usize,
    },

    /// Render the exact system and user prompts as JSON for cross-language parity verification.
    DumpPrompts {
        #[arg(long)]
        diff_file: PathBuf,
        #[arg(long)]
        repo: Option<PathBuf>,
        #[arg(long)]
        pr_title: Option<String>,
        #[arg(long)]
        language: Option<String>,
        /// JSON array of repository rules.
        #[arg(long)]
        rules_json: Option<String>,
        /// Optional file providing precomputed repository context.
        #[arg(long)]
        repo_context_file: Option<PathBuf>,
        #[arg(long, default_value_t = 16000)]
        context_chars: usize,
        #[command(flatten)]
        options: ReviewOptions,
    },

    /// Review local git changes or a diff file against a local OpenAI-compatible server.
    Review {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Review staged changes (`git diff --cached`).
        #[arg(long)]
        staged: bool,
        /// Review commits since a base branch or commit (`<base>...HEAD`).
        #[arg(long)]
        base: Option<String>,
        /// Read unified diff from a file instead of running git diff.
        #[arg(long)]
        diff_file: Option<PathBuf>,
        #[arg(long)]
        pr_title: Option<String>,
        /// OpenAI-compatible server base URL (e.g. llama-server or Ollama).
        #[arg(
            long,
            env = "CODEREVIEW_BASE_URL",
            default_value = "http://127.0.0.1:8080/v1"
        )]
        base_url: String,
        #[arg(long, env = "CODEREVIEW_MODEL", default_value = "qwen3-coder-30b-a3b")]
        model: String,
        #[arg(long, env = "CODEREVIEW_API_KEY")]
        api_key: Option<String>,
        #[arg(long, default_value_t = 16000)]
        context_chars: usize,
        #[command(flatten)]
        options: ReviewOptions,
        /// Print the assembled prompt and exit without calling the model.
        #[arg(long)]
        dry_run: bool,
        /// Output structured JSON instead of human-readable findings.
        #[arg(long)]
        json: bool,
    },

    /// Review a GitHub pull request, optionally posting inline review comments.
    Pr {
        /// Pull request URL, e.g. https://github.com/owner/repo/pull/123.
        #[arg(long, conflicts_with_all = ["repo", "number"])]
        pr_url: Option<String>,
        /// Repository as `owner/name` (use with `--number`).
        #[arg(long, requires = "number")]
        repo: Option<String>,
        /// Pull request number (use with `--repo`).
        #[arg(long, requires = "repo")]
        number: Option<u64>,
        /// Post the review to GitHub. Without this flag the review is only printed.
        #[arg(long)]
        post: bool,
        /// Print the assembled prompt and exit without calling the model.
        #[arg(long)]
        dry_run: bool,
        /// Output structured JSON instead of human-readable findings.
        #[arg(long)]
        json: bool,
        #[arg(long, env = "GITHUB_TOKEN", hide_env_values = true)]
        github_token: Option<String>,
        /// Cache directory for PR checkouts; enables full repo-map context and repo rules.
        #[arg(long, env = "CODEREVIEW_REPO_CACHE_DIR")]
        repo_cache_dir: Option<PathBuf>,
        #[arg(
            long,
            env = "CODEREVIEW_BASE_URL",
            default_value = "http://127.0.0.1:8080/v1"
        )]
        base_url: String,
        #[arg(long, env = "CODEREVIEW_MODEL", default_value = "qwen3-coder-30b-a3b")]
        model: String,
        #[arg(long, env = "CODEREVIEW_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        #[arg(long, default_value_t = 16000)]
        context_chars: usize,
        #[command(flatten)]
        options: ReviewOptions,
    },

    /// Start the Axum HTTP API server (`GET /health`, `POST /v1/review`, `POST /v1/webhooks/github`).
    Serve {
        #[arg(long, default_value = "127.0.0.1:3000")]
        bind: SocketAddr,
        #[arg(
            long,
            env = "CODEREVIEW_BASE_URL",
            default_value = "http://127.0.0.1:8080/v1"
        )]
        base_url: String,
        #[arg(long, env = "CODEREVIEW_MODEL", default_value = "qwen3-coder-30b-a3b")]
        model: String,
        #[arg(long, env = "CODEREVIEW_API_KEY")]
        api_key: Option<String>,
        #[arg(long, default_value_t = 16000)]
        context_chars: usize,
        #[command(flatten)]
        options: ReviewOptions,
        #[arg(long, env = "GITHUB_TOKEN", hide_env_values = true)]
        github_token: Option<String>,
        /// HMAC secret for verifying `X-Hub-Signature-256` on webhook deliveries.
        #[arg(long, env = "GITHUB_WEBHOOK_SECRET", hide_env_values = true)]
        github_webhook_secret: Option<String>,
        /// Cache directory for PR checkouts; enables full repo-map context for webhook reviews.
        #[arg(long, env = "CODEREVIEW_REPO_CACHE_DIR")]
        repo_cache_dir: Option<PathBuf>,
        /// Don't post a review when there are no grounded findings.
        #[arg(long)]
        skip_clean_comments: bool,
    },
}

fn inference_client(
    base_url: String,
    model: String,
    api_key: Option<String>,
) -> Result<ReviewClient> {
    ReviewClient::new(InferenceConfig {
        base_url,
        model,
        api_key,
        temperature: 0.0,
        max_tokens: 3072,
        timeout_secs: 180,
    })
}

fn print_review(review: &CodeReviewOutput, dropped: usize, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(review)?);
        return Ok(());
    }
    println!("Summary: {}\n", review.summary);
    if review.findings.is_empty() {
        println!("No actionable findings.");
    } else {
        for f in &review.findings {
            println!(
                "[{:?}/{:?}] {}:{} - {}",
                f.severity, f.category, f.file, f.line, f.title
            );
            println!("  {}", f.comment);
            if let Some(ref s) = f.suggestion {
                println!("  Suggestion:\n    {}", s.replace('\n', "\n    "));
            }
            println!();
        }
    }
    if dropped > 0 {
        eprintln!("Note: filtered {dropped} ungrounded finding(s) outside the diff.");
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Map {
            repo,
            json,
            max_chars,
        } => {
            let map = RepoMap::index_directory(&repo)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&map)?);
            } else {
                print!("{}", map.render_architecture_summary(max_chars));
            }
        }

        Commands::Context {
            repo,
            diff_file,
            context_chars,
        } => {
            let raw_diff = fs::read_to_string(&diff_file)
                .with_context(|| format!("failed to read diff file {}", diff_file.display()))?;
            let annotated = annotate_unified_diff(&raw_diff, None);
            let map = RepoMap::index_directory(&repo)?;
            print!("{}", map.build_context_for_diff(&annotated, context_chars));
        }

        Commands::DumpPrompts {
            diff_file,
            repo,
            pr_title,
            language,
            rules_json,
            repo_context_file,
            context_chars,
            options,
        } => {
            let raw_diff = fs::read_to_string(&diff_file)
                .with_context(|| format!("failed to read diff file {}", diff_file.display()))?;
            let rules: Vec<String> = match rules_json {
                Some(raw) => serde_json::from_str(&raw).context("invalid --rules-json")?,
                None => match &repo {
                    Some(path) => discover_repo_rules(path),
                    None => Vec::new(),
                },
            };
            let explicit_ctx = match repo_context_file {
                Some(path) => Some(
                    fs::read_to_string(&path)
                        .with_context(|| format!("failed to read {}", path.display()))?,
                ),
                None => None,
            };
            let repo_map = match &repo {
                Some(path) if explicit_ctx.is_none() => Some(RepoMap::index_directory(path)?),
                _ => None,
            };
            let user_prompts = assemble_prompts(
                &ReviewInput {
                    diff: &raw_diff,
                    title: pr_title.as_deref(),
                    language: language.as_deref(),
                    rules: &rules,
                    context: explicit_ctx.as_deref(),
                    map: repo_map.as_ref(),
                    budget: context_chars,
                },
                options,
            );
            let payload = serde_json::json!({
                "system_prompt": system_prompt(),
                "user_prompts": user_prompts,
            });
            println!("{}", serde_json::to_string(&payload)?);
        }

        Commands::Review {
            repo,
            staged,
            base,
            diff_file,
            pr_title,
            base_url,
            model,
            api_key,
            context_chars,
            options,
            dry_run,
            json,
        } => {
            let raw_diff = match diff_file {
                Some(path) => fs::read_to_string(&path)
                    .with_context(|| format!("failed to read diff file {}", path.display()))?,
                None => run_git_diff(&repo, staged, base.as_deref())?,
            };
            if raw_diff.trim().is_empty() {
                bail!("diff is empty; nothing to review");
            }

            let repo_map = RepoMap::index_directory(&repo)?;
            let repo_rules = discover_repo_rules(&repo);

            let client = inference_client(base_url, model, api_key)?;
            let (grounded, dropped, _) = run_review_pipeline(
                &client,
                ReviewInput {
                    diff: &raw_diff,
                    title: pr_title.as_deref(),
                    language: None,
                    rules: &repo_rules,
                    context: None,
                    map: Some(&repo_map),
                    budget: context_chars,
                },
                options,
                dry_run,
            )
            .await?;
            if dry_run {
                return Ok(());
            }
            print_review(&grounded, dropped, json)?;
        }

        Commands::Pr {
            pr_url,
            repo,
            number,
            post,
            dry_run,
            json,
            github_token,
            repo_cache_dir,
            base_url,
            model,
            api_key,
            context_chars,
            options,
        } => {
            let pr = match (pr_url, repo, number) {
                (Some(url), _, _) => PrRef::parse_url(&url)?,
                (None, Some(repo), Some(number)) => {
                    let (owner, name) = repo
                        .split_once('/')
                        .filter(|(o, n)| !o.is_empty() && !n.is_empty() && !n.contains('/'))
                        .context("--repo must be in the form owner/name")?;
                    PrRef {
                        owner: owner.to_string(),
                        repo: name.to_string(),
                        number,
                    }
                }
                _ => bail!("pass --pr-url, or --repo together with --number"),
            };
            if post
                && github_token
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .is_empty()
            {
                bail!("--post requires --github-token or GITHUB_TOKEN");
            }

            let github = GitHubClient::new(github_token.clone(), None)?;
            let meta = github.fetch_pr_meta(&pr).await?;
            let raw_diff = github.fetch_pr_diff(&pr).await?;
            if raw_diff.trim().is_empty() {
                bail!("PR diff is empty; nothing to review");
            }

            let mut repo_rules = Vec::new();
            let mut repo_map = None;
            if let Some(cache_dir) = repo_cache_dir {
                let pr_c = pr.clone();
                let clone_url = meta.base.repo.clone_url.clone();
                let sha = meta.head.sha.clone();
                let token = github_token.clone();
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
                    Err(e) => eprintln!(
                        "Warning: checkout/index failed, falling back to diff-only review: {e:#}"
                    ),
                }
            }

            let client = inference_client(base_url, model, api_key)?;
            let (grounded, dropped, _) = run_review_pipeline(
                &client,
                ReviewInput {
                    diff: &raw_diff,
                    title: Some(&meta.title),
                    language: None,
                    rules: &repo_rules,
                    context: None,
                    map: repo_map.as_ref(),
                    budget: context_chars,
                },
                options,
                dry_run,
            )
            .await?;
            if dry_run {
                return Ok(());
            }
            print_review(&grounded, dropped, json)?;

            if post {
                github
                    .post_pr_review(&pr, &meta.head.sha, &grounded, dropped)
                    .await?;
                eprintln!(
                    "Posted review to {}#{} ({} inline comment(s)).",
                    pr.full_name(),
                    pr.number,
                    grounded.findings.len()
                );
            }
        }

        Commands::Serve {
            bind,
            base_url,
            model,
            api_key,
            context_chars,
            options,
            github_token,
            github_webhook_secret,
            repo_cache_dir,
            skip_clean_comments,
        } => {
            let client = inference_client(base_url, model, api_key)?;
            if github_webhook_secret
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
            {
                tracing::warn!(
                    "GITHUB_WEBHOOK_SECRET is not set; webhook signatures will not be verified"
                );
            }
            let github = GitHubClient::new(github_token.clone(), None)?;
            run_server(
                bind,
                AppState {
                    client,
                    options,
                    context_budget_chars: context_chars,
                    github,
                    webhook_secret: github_webhook_secret,
                    repo_cache_dir,
                    github_token,
                    skip_clean_comments,
                },
            )
            .await?;
        }
    }

    Ok(())
}
