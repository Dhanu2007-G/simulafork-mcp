"""Localhost-only Admin HTTP API, RBAC, and operator review UI."""

from simulafork.admin.api import (
    ReleaseExecutor,
    build_admin_routes,
    create_admin_app,
    validate_localhost_bind,
)
from simulafork.admin.rbac import (
    ROLE_RANK,
    AdminRole,
    AuthenticatedPrincipal,
    CsrfTokenManager,
    RoleAuthenticator,
    has_permission,
    hash_token,
)
from simulafork.admin.ui import render_fork_trace_page, render_review_dashboard

__all__ = [
    "ROLE_RANK",
    "AdminRole",
    "AuthenticatedPrincipal",
    "CsrfTokenManager",
    "ReleaseExecutor",
    "RoleAuthenticator",
    "build_admin_routes",
    "create_admin_app",
    "has_permission",
    "hash_token",
    "render_fork_trace_page",
    "render_review_dashboard",
    "validate_localhost_bind",
]
