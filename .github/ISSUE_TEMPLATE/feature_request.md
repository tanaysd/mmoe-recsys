---
name: Feature request
about: Suggest a change to the reference implementation
title: "[feat] "
labels: enhancement
---

## Problem

<!-- What gap or rough edge does this address? Concrete user story preferred. -->

## Proposed change

<!-- What would the API / config / CLI look like after the change? -->

## Alternatives considered

<!-- Other ways to solve the same problem, and why this is better. -->

## Scope check

This repo is a small reference implementation. Please confirm:

- [ ] The change keeps the dep graph minimal (no new heavyweight runtime deps).
- [ ] The change can be guarded by a config flag (off by default if invasive).
- [ ] The change comes with tests.

Heavier asks (production deployment infra, framework swaps, etc.) belong in
a fork — see [`CONTRIBUTING.md`](../../CONTRIBUTING.md).
