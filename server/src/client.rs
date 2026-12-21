//! Async OpenAI-compatible inference client (`llama-server`, Ollama, vLLM).

use std::time::Duration;

use anyhow::{bail, Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::schema::{parse_review_response, CodeReviewOutput};

#[derive(Debug, Clone)]
pub struct InferenceConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub temperature: f32,
    pub max_tokens: u32,
    pub timeout_secs: u64,
}

#[derive(Debug, Clone)]
pub struct ReviewClient {
    http: Client,
    cfg: InferenceConfig,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    max_tokens: u32,
    messages: Vec<ChatMessage<'a>>,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: String,
}

impl ReviewClient {
    pub fn new(cfg: InferenceConfig) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self { http, cfg })
    }

    pub async fn review(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<(CodeReviewOutput, String)> {
        self.review_with_max_tokens(system_prompt, user_prompt, self.cfg.max_tokens)
            .await
    }

    pub async fn review_with_max_tokens(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        max_tokens: u32,
    ) -> Result<(CodeReviewOutput, String)> {
        let url = format!(
            "{}/chat/completions",
            self.cfg.base_url.trim_end_matches('/')
        );
        let body = ChatRequest {
            model: &self.cfg.model,
            temperature: self.cfg.temperature,
            max_tokens,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: system_prompt,
                },
                ChatMessage {
                    role: "user",
                    content: user_prompt,
                },
            ],
        };

        let mut req = self.http.post(&url).json(&body);
        if let Some(ref key) = self.cfg.api_key {
            if !key.trim().is_empty() {
                req = req.bearer_auth(key.trim());
            }
        }

        let resp = req
            .send()
            .await
            .with_context(|| format!("request to {url} failed"))?;
        let status = resp.status();
        let text = resp.text().await.context("failed to read response body")?;
        if !status.is_success() {
            bail!("inference server returned HTTP {status}: {text}");
        }

        let chat: ChatResponse =
            serde_json::from_str(&text).context("unexpected OpenAI chat response JSON")?;
        let raw_content = chat
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .context("inference response contained no choices")?;

        let parsed = parse_review_response(&raw_content)?;
        Ok((parsed, raw_content))
    }
}
