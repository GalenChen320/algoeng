# Security and privacy

Task images build software from third-party repositories. Agent workspaces and submitted source may contain arbitrary code. Use a dedicated disposable Linux host with limited privileges, isolated from personal files, production networks and privileged services. Review Dockerfiles and patches before building. Avoid attaching the Docker socket or private host directories to a sandbox.

- Keep the API key in a local `.env` file readable only by the job owner. Use limited-budget credentials. Rotate any secret that may have been disclosed.
- The host proxy attaches the bearer token to model requests. It is intended for a private, single-tenant network. Its trial identifier is for attribution. Anyone who can reach the allowed API routes may consume the account's quota. Limit the bind address, allowed CIDRs, host firewall and accessible services accordingly.
- Docker builds need network access. The agent has a model route on an otherwise restricted network. The verifier runs separately. Check reachability on the actual host before using valuable data or credentials.
- Treat model requests as external disclosures. Confirm that the selected provider may receive task content, code and paper excerpts. Review packets can also contain sensitive code after masking.
- Keep run logs, model traffic, submitted files, generated review packets and evaluation directories private. The release checker is a basic safeguard. Inspect the staged diff manually before publishing.
- If a container fails to stop, inspect the reported Docker state before reusing CPU leases. Do not clear lease files while jobs are active.

Report sensitive issues privately to the manuscript's corresponding author or use GitHub private vulnerability reporting when enabled. Include the affected revision, a minimal reproduction and the impact. Redact credentials, task answers and private data.
