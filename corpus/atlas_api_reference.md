# Atlas Internal API — Engineering Reference

Atlas is Helix's internal service platform. This reference covers authentication,
core endpoints, configuration, and error handling.

## Base URL and Versioning

The Atlas base URL is `https://atlas.internal.helix/api`. All endpoints are
versioned; the current stable version is `v2`. Requests to an unversioned path
return `ATLAS-400`.

## Authentication

Atlas uses API keys passed in the `X-Atlas-Key` request header. Keys are scoped
to a service account and never to an individual user. A missing or invalid key
returns `ATLAS-401`. A valid key lacking permission for the resource returns
`ATLAS-403`. Keys are rotated automatically every 90 days; use the
`ATLAS_KEY_ID` and `ATLAS_KEY_SECRET` environment variables rather than
hardcoding.

## Configuration Keys

Client behavior is controlled by these environment variables:

- `ATLAS_BASE_URL` — override the default base URL.
- `ATLAS_TIMEOUT_MS` — request timeout in milliseconds; default 5000.
- `ATLAS_MAX_RETRIES` — automatic retry count for transient failures; default 3.
- `ATLAS_RETRY_BACKOFF_MS` — base backoff between retries; default 200.

## Core Endpoints

- `GET /v2/services` — list registered services.
- `GET /v2/services/{id}` — fetch a single service.
- `POST /v2/services` — register a service; requires the `services:write` scope.
- `DELETE /v2/services/{id}` — deregister a service; requires `services:admin`.

## Rate Limiting

Atlas enforces a limit of 600 requests per minute per API key. Exceeding it
returns `ATLAS-429` with a `Retry-After` header in seconds. Clients should honor
`Retry-After` and back off; the built-in client does this automatically when
`ATLAS_MAX_RETRIES` is greater than 0.

## Error Codes

- `ATLAS-400` — malformed or unversioned request.
- `ATLAS-401` — missing or invalid API key.
- `ATLAS-403` — key valid but lacks the required scope.
- `ATLAS-404` — resource not found.
- `ATLAS-429` — rate limit exceeded.
- `ATLAS-500` — internal server error; safe to retry with backoff.
