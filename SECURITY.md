# Security Policy

## Scope

`mmoe-recsys` is a reference / educational implementation of a two-stage
recommender. It is **not** packaged or operated as a production service. The
defaults in the included gRPC server (`packages/recsys-serving`) deliberately
favor "runs on your laptop after `uv sync`" over "ready to expose on the
public internet."

Concretely, the reference implementation does **not** provide:

- Transport security — `server.add_insecure_port("[::]:50051")` binds without
  TLS.
- Authentication or authorization — anyone who can reach the port can call
  `Recommend(user_id=...)`.
- Rate limiting.
- Per-user authorization on `user_id` lookups (the `Recommend` RPC will
  return recommendations derived from any user's stored features).
- A non-fabricated response for unknown users — the pipeline silently
  synthesizes a default profile.
- A multi-writer story for the SQLite feature store.

If you deploy any of this code, treat the above as homework, not as bugs.
The companion [`SECURITY_REVIEW.md`](SECURITY_REVIEW.md) enumerates the
findings of the original security audit and points to the modules each one
lives in.

## Reporting a vulnerability

If you find a security issue in this repository — for example, a real
sandbox-escape in the parameterized SQL, a deserialization vulnerability we
missed in `torch.load`, or a way to escalate trust through the YAML/checkpoint
loaders — please report it privately rather than opening a public issue.

Open a GitHub [Security Advisory](https://github.com/tanaysd/mmoe-recsys/security/advisories/new)
on this repository. We will acknowledge receipt within 7 days and aim to
publish a fix or a public advisory within 30 days.

Please **do not** report:

- The known-by-design items listed in the **Scope** section above.
- Findings against `artifacts/` files you generated locally — those are not
  part of the published repo.

## Supported versions

Only `main` is supported. We do not back-port fixes to past tags.
