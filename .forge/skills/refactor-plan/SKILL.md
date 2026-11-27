---
name: refactor-plan
description: Produce a minimal, behavior-preserving refactoring plan for a named module or symbol.
triggers:
  - refactor plan
  - reduce duplication
  - restructure module
---

# Refactor Plan

1. Capture the current public behavior and identify the tests that protect it.
2. Map dependencies, callers, side effects, and state ownership for the requested scope.
3. Prefer small behavior-preserving steps over broad rewrites. Keep public APIs stable unless a change is explicitly required.
4. Identify sequencing, migration risks, and rollback points.
5. Return a concise plan with exact files, proposed interfaces, and the verification commands to run after each step. Do not edit files while producing the plan.