#!/usr/bin/env bash
# Activate or update the `main` branch Repository Ruleset on GitHub (matching rchardx/pi-packages).
# Run AFTER pushing the initial `main` commit so initial bootstrap push is not blocked by PR/check gates.
set -euo pipefail

REPO="${1:-rchardx/benchmark}"

existing_id="$(gh api "repos/${REPO}/rulesets" --jq '.[] | select(.name == "main") | .id' | head -n 1 || true)"

payload='{
  "name": "main",
  "target": "branch",
  "enforcement": "active",
  "bypass_actors": [],
  "conditions": {
    "ref_name": {
      "include": ["~DEFAULT_BRANCH"],
      "exclude": []
    }
  },
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    {
      "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": true,
        "required_reviewers": [],
        "require_code_owner_review": false,
        "require_last_push_approval": false,
        "required_review_thread_resolution": true,
        "require_extra_approval_for_unattributed_changes": true,
        "allowed_merge_methods": ["merge", "squash"]
      }
    },
    {
      "type": "required_status_checks",
      "parameters": {
        "strict_required_status_checks_policy": false,
        "do_not_enforce_on_create": false,
        "required_status_checks": [
          { "context": "check", "integration_id": 15368 },
          { "context": "pr-message", "integration_id": 15368 }
        ]
      }
    },
    { "type": "required_signatures" }
  ]
}'

if [[ -n "${existing_id}" ]]; then
  printf '%s\n' "${payload}" | gh api --method PUT "repos/${REPO}/rulesets/${existing_id}" --input -
  echo "Updated existing 'main' ruleset (${existing_id}) on ${REPO}."
else
  printf '%s\n' "${payload}" | gh api --method POST "repos/${REPO}/rulesets" --input -
  echo "Created active 'main' ruleset on ${REPO}."
fi
