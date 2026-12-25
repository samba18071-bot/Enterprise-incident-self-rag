# Runbook: High CPU & P99 Latency on Payments API

- **Service:** `payments-api`
- **Severity:** SEV-2 (or SEV-1 if checkout error rate > 2%)
- **Owner:** Platform & SRE Team
- **Last Updated:** 2026-11-15

## Symptoms
- Alert `PaymentsApiHighCPU` fires when pod CPU utilization stays above 85% for 5 minutes.
- P99 latency exceeds 1,500 ms on `POST /v2/charge`.
- Upstream gateway begins returning HTTP 504 timeouts.

## Immediate Triage (First 5 Minutes)
1. Check recent deployments in the last 60 minutes:
   ```bash
   kubectl rollout history deployment/payments-api -n production
   ```
2. Inspect pod saturation and restarts:
   ```bash
   kubectl top pods -n production -l app=payments-api
   ```
3. Check the downstream database connection pool saturation metric (`pg_pool_active_connections`).

## Common Root Causes & Mitigation
### Case A: Regression from a recent release
- If latency jumped within 15 minutes of a deployment, roll back immediately:
  ```bash
  kubectl rollout undo deployment/payments-api -n production
  ```
- Verify P99 latency drops below 400 ms within 3 minutes.

### Case B: Burst traffic or retry storm
- Enable horizontal scaling temporarily up to 16 replicas:
  ```bash
  kubectl scale deployment/payments-api -n production --replicas=16
  ```
- Confirm API gateway rate limits are active so retrying clients do not amplify load.

### Case C: Slow SQL query / lock contention
- Inspect active queries taking longer than 2 seconds on the primary database.
- Do **not** restart the database during active checkout traffic without Incident Commander approval.

## Escalation
- If P99 latency stays above 1,500 ms after 15 minutes, page the **Database On-Call** and promote the incident to **SEV-1**.
- Post status updates every 10 minutes in `#incident-bridge`.
