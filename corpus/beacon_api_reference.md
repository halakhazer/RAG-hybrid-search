# Beacon Internal API — Engineering Reference

Beacon is Helix's notification delivery service. It is separate from Atlas and
has its own credentials, limits, and error codes.

## Base URL and Versioning

The Beacon base URL is `https://beacon.internal.helix/api`. The current stable
version is `v1`.

## Authentication

Beacon uses short-lived bearer tokens in the `Authorization` header. A token
lives for 60 minutes. A missing or expired token returns `BEACON-401`.

## Configuration Keys

- `BEACON_BASE_URL` — override the default base URL.
- `BEACON_TIMEOUT_MS` — request timeout in milliseconds; default 10000.
- `BEACON_MAX_RETRIES` — automatic retry count; default 5.

## Core Endpoints

- `POST /v1/messages` — send a notification; requires the `messages:send` scope.
- `GET /v1/messages/{id}` — fetch delivery status.
- `DELETE /v1/templates/{id}` — remove a template; requires `templates:admin`.

## Rate Limiting

Beacon allows 120 messages per minute per service. Exceeding it returns
`BEACON-429`. Queued messages are retried with exponential backoff.

## Error Codes

- `BEACON-401` — missing or expired token.
- `BEACON-409` — duplicate idempotency key.
- `BEACON-422` — unknown template or recipient.
- `BEACON-429` — rate limit exceeded.
- `BEACON-503` — delivery provider unavailable; safe to retry.
