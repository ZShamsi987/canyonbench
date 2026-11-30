# Security

## Reporting a vulnerability

Please report security problems privately through GitHub: open the repository's
**Security** tab and choose **Report a vulnerability** (a private security
advisory). Do not open a public issue for a security problem.

Also report privately, rather than in a public issue, anything that exposes an
API key, a signed data URL, held-out test coordinates or seeds, private flight
data, or information that identifies an auditor.

## Credentials

The code reads API credentials only from environment variables named in the run
configuration (`api_key_env`, for example `OPENROUTER_API_KEY`), and does not
write them to run manifests or prediction records. Keep keys in your shell
environment or a secrets manager, never in a file in the repository.
