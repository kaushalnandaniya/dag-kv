# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.7.x` | Yes |
| `0.6.x` | Security fixes only |
| `< 0.6.0` | Upgrade to latest `0.7.x` |

## Reporting a Vulnerability

If you discover a security vulnerability in DAG-KV (for example, in the HTTP/SSE serving layer, safetensors disk cache loading, multi-tenant CoW block isolation, or MCP server), please report it responsibly:

1. **Do not** open a public GitHub issue for undisclosed security flaws.
2. Use GitHub's **Private Vulnerability Reporting** ("Security" → "Advisories" → "Report a vulnerability") on `kaushalnandaniya/dag-kv`.
3. Include reproduction steps, affected version, and potential impact.

We aim to acknowledge reports within 72 hours and release a fix promptly once verified.
