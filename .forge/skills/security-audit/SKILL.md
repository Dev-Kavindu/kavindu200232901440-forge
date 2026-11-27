---
name: security-audit
description: Audit a named path for injection, secret exposure, unsafe shell/file operations, and policy bypasses.
triggers:
  - security audit
  - vulnerability
  - secret leak
  - prompt injection
---

# Security Audit

1. Define the requested scope and inspect only relevant code and configuration.
2. Check trust boundaries, input validation, command construction, filesystem confinement, authentication, and secret handling.
3. Look for prompt injection, path traversal, unsafe deserialization, credential leakage, and permission-policy bypasses.
4. Validate each suspected issue against the actual code path before reporting it.
5. Return findings ordered by severity with file references, impact, and a minimal remediation. Do not modify files unless explicitly asked.