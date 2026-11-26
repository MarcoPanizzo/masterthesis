"""GitLab MR/Issue notifications and optional webhooks."""
import os
import time
from typing import Any

import requests

from .contracts import ScanReport

MARKER = "<!-- vulnscan-mr-report -->"


def render_markdown(report: ScanReport) -> str:
    lines = [MARKER, "## ML vulnerability scan", "",
             f"Scanned **{report.summary_counts.get('methods_scanned', 0)}** changed methods; "
             f"found **{report.summary_counts.get('findings', 0)}** actionable results.", ""]
    if report.findings:
        lines += ["| Location | Probability | Severity | Action |", "|---|---:|---|---|"]
        for finding in report.findings:
            meta = finding.method_metadata
            location = f"`{meta['file_path']}:{meta['start_line']}` (`{meta['method_name']}`)"
            probability = finding.binary_prediction["probability"]
            lines.append(f"| {location} | {probability:.3f} | {finding.assigned_tier or 'binary only'} | {finding.resolved_action} |")
    else:
        lines.append("No changed methods were flagged.")
    lines += ["", "_Experimental ML signal: review findings before making security decisions._"]
    return "\n".join(lines)


class GitLabClient:
    def __init__(self, api_url: str, project_id: str, token: str, timeout: int = 15):
        self.base = f"{api_url.rstrip('/')}/projects/{requests.utils.quote(str(project_id), safe='')}"
        self.headers = {"PRIVATE-TOKEN": token}
        self.timeout = timeout

    def request(self, method: str, path: str, **kwargs) -> Any:
        for attempt in range(4):
            response = requests.request(method, self.base + path, headers=self.headers, timeout=self.timeout, **kwargs)
            if response.status_code not in {429, 500, 502, 503, 504}:
                response.raise_for_status()
                return response.json() if response.content else None
            if attempt < 3:
                time.sleep(min(2 ** attempt, 4))
        response.raise_for_status()

    def upsert_mr_comment(self, iid: str, body: str, create_missing: bool = True) -> None:
        notes = self.request("GET", f"/merge_requests/{iid}/notes", params={"per_page": 100})
        existing = next((note for note in notes if MARKER in note.get("body", "")), None)
        if existing:
            self.request("PUT", f"/merge_requests/{iid}/notes/{existing['id']}", data={"body": body})
        elif create_missing:
            self.request("POST", f"/merge_requests/{iid}/notes", data={"body": body})

    def upsert_issue(self, finding, labels: list[str], commit_sha: str) -> None:
        fingerprint = finding.fingerprint
        issues = self.request("GET", "/issues", params={"state": "opened", "labels": "ml-scan", "per_page": 100})
        existing = next((issue for issue in issues if fingerprint in issue.get("description", "")), None)
        meta = finding.method_metadata
        description = (f"ML vulnerability scan finding in `{meta['file_path']}:{meta['start_line']}` "
                       f"method `{meta['method_name']}`.\n\nCommit: `{commit_sha}`\n"
                       f"Probability: `{finding.binary_prediction['probability']:.4f}`\n\n"
                       f"<!-- vulnscan-fingerprint:{fingerprint} -->")
        data = {"title": f"[ML scan] Review {meta['method_name']}", "description": description,
                "labels": ",".join(labels)}
        if existing:
            self.request("PUT", f"/issues/{existing['iid']}", data=data)
        else:
            self.request("POST", "/issues", data=data)


def dispatch(report: ScanReport, config: dict, env: dict[str, str] | None = None) -> None:
    env = env or os.environ
    notifying = [item for item in report.findings if item.resolved_action in {"notify", "block"}]
    notifications = config["notifications"]
    api_url, project_id, token = env.get("CI_API_V4_URL"), env.get("CI_PROJECT_ID"), env.get("VULNSCAN_GITLAB_TOKEN")
    client = GitLabClient(api_url, project_id, token) if api_url and project_id and token else None
    mr_iid = env.get("CI_MERGE_REQUEST_IID")
    visible_report = ScanReport(
        run_metadata=report.run_metadata,
        summary_counts={**report.summary_counts, "findings": len(notifying)},
        timing_breakdown_ms=report.timing_breakdown_ms,
        findings=notifying,
        errors=report.errors,
        partial_scan=report.partial_scan,
        exit_code=report.exit_code,
    )
    # Notify only for notify/block findings. If credentials are available, a clean
    # run may update a previous marker comment but never creates a new clean comment.
    if notifications["mr_comment"] and mr_iid:
        if notifying and not client:
            raise RuntimeError("MR comments require CI API variables and VULNSCAN_GITLAB_TOKEN")
        if client:
            client.upsert_mr_comment(mr_iid, render_markdown(visible_report), create_missing=bool(notifying))
    if notifications["create_issue"] and notifying:
        if not client:
            raise RuntimeError("issue creation requires CI API variables and VULNSCAN_GITLAB_TOKEN")
        for finding in notifying:
            client.upsert_issue(finding, notifications["issue_labels"], env.get("CI_COMMIT_SHA", "unknown"))
    webhook_env = notifications.get("webhook_url_env")
    webhook_url = env.get(webhook_env, "") if webhook_env else ""
    if webhook_url and notifying:
        response = requests.post(webhook_url, json={"text": render_markdown(report)}, timeout=15)
        response.raise_for_status()
