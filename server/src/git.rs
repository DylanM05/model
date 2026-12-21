//! Git diff collection helpers for local CLI reviews.

use std::path::Path;
use std::process::Command;

use anyhow::{bail, Context, Result};

pub fn run_git_diff(repo: &Path, staged: bool, base: Option<&str>) -> Result<String> {
    let mut cmd = Command::new("git");
    cmd.current_dir(repo).arg("diff").arg("--unified=3");

    if let Some(base_ref) = base {
        cmd.arg(format!("{base_ref}...HEAD"));
    } else if staged {
        cmd.arg("--cached");
    }

    let output = cmd.output().context("failed to execute `git diff`")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("git diff failed: {}", stderr.trim());
    }

    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}
