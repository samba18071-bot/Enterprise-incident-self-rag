# Runbook: PostgreSQL Connection Pool Exhaustion

- **Service:** `orders-service`, `payments-api` (shared primary Postgres cluster `prod-pg-01`)
- **Severity:** SEV-1 if error rate > 1% for 3 minutes, otherwise SEV-2
- **Owner:** Database Reliability (DBRE) & Platform Team
- **Last Updated:** 2026-11-22

## Symptoms
- Alert `PgPoolExhausted` fires when `pg_pool_active_connections / pg_pool_max_connections > 0.90` for 3 minutes.
- Application logs show `TimeoutError: QueuePool limit of size 20 overflow 10 reached` or `too many clients already`.
- Checkout and order creation requests stall for 30 seconds before returning HTTP 500.

## Immediate Triage (First 5 Minutes)
1. Count active vs idle-in-transaction sessions on `prod-pg-01`:
   ```sql
   SELECT state, wait_event_type, COUNT(*)
   FROM pg_stat_activity
   GROUP BY state, wait_event_type
   ORDER BY COUNT(*) DESC;
   ```
2. Find queries running longer than 10 seconds:
   ```sql
   SELECT pid, usename, now() - query_start AS duration, left(query, 120)
   FROM pg_stat_activity
   WHERE state <> 'idle' AND now() - query_start > interval '10 seconds'
   ORDER BY duration DESC;
   ```
3. Check whether PgBouncer client waiting count (`cl_waiting`) is climbing on `pgbouncer-prod`.

## Mitigation Steps
### Case A: Stuck `idle in transaction` sessions
- Terminate only `idle in transaction` sessions older than 5 minutes after confirming they are not migrations:
  ```sql
  SELECT pg_terminate_backend(pid)
  FROM pg_stat_activity
  WHERE state = 'idle in transaction'
    AND now() - state_change > interval '5 minutes';
  ```

### Case B: Connection leak after a recent deploy
- Roll back the offending deployment rather than raising `max_connections` blindly.
- Confirm `pg_pool_active_connections` drops below 60% within 5 minutes.

### Case C: Traffic spike overwhelming PgBouncer
- Pause non-critical batch workers (`reporting-sync`, `analytics-backfill`) first.
- Do **not** raise PostgreSQL `max_connections` above 400 without DBRE sign-off, as memory pressure can trigger an OOM restart.

## Escalation
- Page **DBRE Primary** immediately if `cl_waiting > 100` for more than 2 minutes or if replication lag exceeds 30 seconds.
- Post updates every 10 minutes in `#incident-bridge`.
