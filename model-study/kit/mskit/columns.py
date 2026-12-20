"""When each stored feature is known, and which group it belongs to.

ML_Features was collected long after the PRs were merged, so some of its columns describe the outcome or
today's state, not what a reviewer could see. A model that reads them cheats. Every column gets:

    known_at   review   known while the PR is open for review
               merge    known only once the PR is closed or merged
               later    describes the author or the linked issue as they were when the corpus was collected,
                        or is computed from labels found after the PR
    group      size, tests, file_type, change_meta, text, intent, timing, author, linked_issue, outcome
    uncertain  true where the tag is a judgement the team should confirm

These are drafted from the column names and from Stage 1's S0 check (the stored author_prior_* counts use
earlier PRs' final labels, which were found after the PR). The team reviews them before any feature
experiment; feature sets read only "review" columns unless an experiment says otherwise.
"""

from __future__ import annotations

from typing import Dict, Tuple

# Columns that are labels, identifiers or bulky text: never features, never exported as features.
LABELS = ("is_buggy", "label")
NOT_FEATURES = ("_id", "pr_number", "raw_diff", "cleaned_diff", "pr_title", "pr_description")

MERGE = {
    "pr_closed_at": "the close time",
    "pr_merged_at": "the merge time",
    "pr_lifespan_days": "open to close",
    "pr_lifespan_hours": "open to close",
    "pr_time_to_merge_days": "open to merge",
    "pr_was_merged_quickly": "from the time to merge",
    "pr_was_merged_slowly": "from the time to merge",
}
LATER = {
    "author_followers": "profile when collected",
    "author_following": "profile when collected",
    "author_follower_following_ratio": "profile when collected",
    "author_public_repos": "profile when collected",
    "author_total_gists": "profile when collected",
    "author_total_repos": "profile when collected",
    "author_bio": "profile when collected",
    "author_company": "profile when collected",
    "author_location": "profile when collected",
    "author_has_bio": "profile when collected",
    "author_has_company": "profile when collected",
    "author_has_location": "profile when collected",
    "author_prior_buggy_prs": "counts earlier PRs by their final label, found after this PR (S0)",
    "author_prior_non_buggy_prs": "counts earlier PRs by their final label, found after this PR (S0)",
    "author_prior_bug_rate": "counts earlier PRs by their final label, found after this PR (S0)",
    "linked_issue_age_days": "measured long after the PR: always years more than the issue's age at the PR (checked "
                             "on 5,078 Kafka PRs)",
    "linked_issue_status": "issue state when collected",
    "linked_issue_resolution": "issue state when collected",
    "linked_issue_comments_count": "issue activity up to collection",
    "linked_issue_total_interactions": "issue activity up to collection",
    "linked_issue_attachments_count": "issue activity up to collection",
    "linked_issue_subtasks_count": "issue activity up to collection",
}
# Checked, so neither leaky nor a judgement call: author_account_age_days is the PR's creation minus the account's
# creation on all 9,586 Kafka PRs (Features_apache_kafka.author_created_at), so it is known at review.

# Tags that are judgement calls, for the team to confirm.
UNCERTAIN = {
    "has_merge_conflicts": ("merge", "conflicts can appear and go during review"),
    "author_is_frequent_contributor": ("later", "may be computed over the whole history"),
    "author_is_core_contributor": ("review", "S0 kept it, but its window is not documented"),
    "linked_issue_has_assignee": ("later", "issue fields change after the PR"),
    "linked_issue_priority": ("later", "issue fields change after the PR"),
    "linked_issue_severity_score": ("later", "derived from issue fields that change"),
    "linked_issue_type": ("review", "rarely changes, but can"),
    "description_length": ("review", "descriptions can be edited after review"),
}

GROUP_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("linked_issue_", "linked_issue"),
    ("author_", "author"),
    ("pr_created_", "timing"),
    ("title_", "text"),
    ("description_", "text"),
)
GROUPS = {
    "size": ("additions", "deletions", "total_churn", "src_churn", "test_churn", "files_changed", "files_added",
             "files_deleted", "files_modified", "files_renamed", "num_commits", "is_large_pr", "is_medium_pr",
             "is_small_pr", "src_files_count", "stored_files"),
    "tests": ("test_inclusion", "test_files_count", "test_to_src_ratio"),
    "file_type": ("has_java_files", "has_python_files", "has_scala_files", "has_config_files", "has_doc_files"),
    "change_meta": ("has_raw_diff", "raw_diff_length", "cleaned_diff_length"),
    "text": ("has_description", "readability_cli", "technical_keyword_count", "has_checklist", "has_code_blocks",
             "has_screenshots", "has_stack_trace", "has_urls", "has_version_numbers", "has_exception_keywords",
             "has_log_keywords"),
    "intent": ("bug_fix",),
    "linked_issue": ("has_linked_issue", "issue_key"),
    "outcome": tuple(MERGE) + ("has_merge_conflicts",),
}
# Groups that describe who made the change and how it is presented, not the change itself.
PROCESS_GROUPS = ("author", "timing", "text", "intent", "linked_issue")


def group_of(name: str) -> str:
    for group, names in GROUPS.items():
        if name in names:
            return group
    for prefix, group in GROUP_PREFIXES:
        if name.startswith(prefix):
            return group
    return "other"


def describe(name: str, value) -> Dict[str, object]:
    """The dictionary entry of one column, from its name and one stored value."""
    if name in MERGE:
        known_at, note, uncertain = "merge", MERGE[name], False
    elif name in LATER:
        known_at, note, uncertain = "later", LATER[name], False
    elif name in UNCERTAIN:
        (known_at, note), uncertain = UNCERTAIN[name], True
    else:
        known_at, note, uncertain = "review", "", False
    if isinstance(value, bool):
        kind = "bool"
    elif isinstance(value, (int, float)):
        kind = "number"
    elif value is None:
        kind = "unknown"
    else:
        kind = "text"
    return {"type": kind, "group": group_of(name), "known_at": known_at, "uncertain": uncertain, "note": note,
            "process": group_of(name) in PROCESS_GROUPS}
