"""OAuth 2.1 Resource Server (RFC 9728 / RFC 8707) authentication helpers."""

from simulafork.auth.oauth import (
    JWKSCache,
    OAuth2TokenVerifier,
    OAuthPrincipal,
    OAuthResourceServerConfig,
    OAuthVerificationError,
    build_protected_resource_metadata,
    build_www_authenticate_header,
    create_oauth_metadata_route,
    strip_client_authorization,
)

__all__ = [
    "JWKSCache",
    "OAuth2TokenVerifier",
    "OAuthPrincipal",
    "OAuthResourceServerConfig",
    "OAuthVerificationError",
    "build_protected_resource_metadata",
    "build_www_authenticate_header",
    "create_oauth_metadata_route",
    "strip_client_authorization",
]
