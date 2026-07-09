"""
CLI for MLflow basic-auth user management (self-hosted, no workspace APIs).

Usage:
  python mlflow_auth.py list-users
  python mlflow_auth.py create-user  <username> <password>
  python mlflow_auth.py delete-user  <username>
  python mlflow_auth.py grant  <username> experiment <id|*> <READ|EDIT|MANAGE>
  python mlflow_auth.py grant  <username> registered_model <name|*> <READ|EDIT|MANAGE>
  python mlflow_auth.py revoke <username> experiment <id|*>
  python mlflow_auth.py revoke <username> registered_model <name|*>
  python mlflow_auth.py permissions <username>

Use * to apply to all existing experiments or registered models.
"""
import sys
import os
import requests

MLFLOW_URL = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001")
ADMIN_USER = os.environ.get("MLFLOW_ADMIN_USERNAME", "admin")
ADMIN_PASS = os.environ.get("MLFLOW_ADMIN_PASSWORD", "Changeme123!")
AUTH       = (ADMIN_USER, ADMIN_PASS)
HEADERS    = {"Content-Type": "application/json"}


def call(method, path, **kwargs):
    resp = getattr(requests, method)(
        f"{MLFLOW_URL}{path}", auth=AUTH, headers=HEADERS, timeout=10, **kwargs
    )
    if not resp.ok:
        print(f"ERROR {resp.status_code}: {resp.text}")
        sys.exit(1)
    return resp.json()


def _all_experiment_ids():
    data = call("post", "/api/2.0/mlflow/experiments/search",
                json={"max_results": 1000})
    return [e["experiment_id"] for e in data.get("experiments", [])]


def _all_model_names():
    data = call("get", "/api/2.0/mlflow/registered-models/search",
                params={"max_results": 1000})
    return [m["name"] for m in data.get("registered_models", [])]


def _resolve_resources(resource_type, resource_id):
    """Return list of concrete resource IDs, expanding * if needed."""
    if resource_id != "*":
        return [resource_id]
    if resource_type == "experiment":
        return _all_experiment_ids()
    if resource_type == "registered_model":
        return _all_model_names()
    print(f"Wildcard not supported for resource type '{resource_type}'")
    sys.exit(1)


def _grant_one(username, resource_type, resource_id, permission):
    resp = requests.post(
        f"{MLFLOW_URL}/api/3.0/mlflow/users/permissions/grant",
        auth=AUTH, headers=HEADERS, timeout=10,
        json={"username": username, "resource_type": resource_type,
              "resource_id": resource_id, "permission": permission},
    )
    body = resp.json() if resp.content else {}
    if body.get("error_code") == "RESOURCE_ALREADY_EXISTS":
        print(f"  skip  {resource_type}/{resource_id} (already granted)")
    elif not resp.ok:
        print(f"  ERROR {resource_type}/{resource_id}: {resp.text}")
    else:
        print(f"  grant {resource_type}/{resource_id} → {permission}")


def _revoke_one(username, resource_type, resource_id):
    resp = requests.post(
        f"{MLFLOW_URL}/api/3.0/mlflow/users/permissions/revoke",
        auth=AUTH, headers=HEADERS, timeout=10,
        json={"username": username, "resource_type": resource_type,
              "resource_id": resource_id},
    )
    if not resp.ok:
        print(f"  ERROR {resource_type}/{resource_id}: {resp.text}")
    else:
        print(f"  revoke {resource_type}/{resource_id}")


# ── commands ──────────────────────────────────────────────────────────────────

def list_users():
    data = call("get", "/api/2.0/mlflow/users/list")
    for u in data.get("users", []):
        tag = "ADMIN" if u["is_admin"] else "user"
        print(f"  {u['username']:<20} [{tag}]")


def create_user(username, password):
    call("post", "/api/2.0/mlflow/users/create",
         json={"username": username, "password": password})
    print(f"Created user '{username}'")


def delete_user(username):
    call("delete", "/api/2.0/mlflow/users/delete",
         json={"username": username})
    print(f"Deleted user '{username}'")


def grant(username, resource_type, resource_id, permission):
    ids = _resolve_resources(resource_type, resource_id)
    for rid in ids:
        _grant_one(username, resource_type, rid, permission)


def revoke(username, resource_type, resource_id):
    ids = _resolve_resources(resource_type, resource_id)
    for rid in ids:
        _revoke_one(username, resource_type, rid)


def permissions(username):
    data = call("get", f"/api/3.0/mlflow/users/permissions/list?username={username}")
    perms = data.get("permissions", [])
    if not perms:
        print(f"  No explicit permissions for '{username}' (default_permission applies)")
        return
    for p in perms:
        print(f"  {p['resource_type']:<20} {p['resource_pattern']:<30} {p['permission']}")


# ── dispatch ──────────────────────────────────────────────────────────────────

COMMANDS = {
    "list-users":  (list_users,  0),
    "create-user": (create_user, 2),
    "delete-user": (delete_user, 1),
    "grant":       (grant,       4),
    "revoke":      (revoke,      3),
    "permissions": (permissions, 1),
}

if __name__ == "__main__":
    # sys.argv[1] is the command; remaining are its args.
    # We collect all remaining tokens so the shell-expanded * arrives as one
    # argument only when the user quotes it; unquoted * is still shell-expanded
    # into filenames — the usage note tells users to quote it.
    raw = sys.argv[1:]
    if not raw or raw[0] not in COMMANDS:
        print(__doc__)
        sys.exit(0)
    cmd, nargs = COMMANDS[raw[0]]
    given = len(raw) - 1
    if given != nargs:
        print(f"Expected {nargs} argument(s) for '{raw[0]}', got {given}.")
        if raw[0] in ("grant", "revoke"):
            print("Tip: quote the wildcard to prevent shell expansion:  '*'")
        sys.exit(1)
    cmd(*raw[1:])
