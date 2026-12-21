# Security Policy

## Supported Versions

Security fixes are applied to the latest release on the `main` branch (`1.1.x`).

| Version | Supported |
| :--- | :--- |
| `1.1.x` | Yes |
| `< 1.1.0` | No |

## Reporting a Vulnerability

Please report security vulnerabilities privately rather than opening a public issue:

- Use GitHub Private Vulnerability Reporting at `https://github.com/zuhalsicim/cooling-surrogate/security/advisories/new`, or
- Email `sicimzuhal@gmail.com` with reproduction steps, affected modules, and impact details.

You can expect an acknowledgment within 72 hours and a coordinated fix once verified.

## Automated Security Controls

- `service.py` validates every HTTP request with strict Pydantic physical bounds, runs as non-root numeric UID `10001` in `Dockerfile` (verified by `hadolint`), and verifies model weight SHA-256 hashes on load.
- `conservation_gate.py` rejects non-finite JSON constants (`NaN`, `Infinity`) using only the Python standard library.
- Every push and pull request runs `zizmor`, `actionlint`, `hadolint`, `gitleaks` across commit history, `CodeQL`, and weekly `pip-audit` checks.
