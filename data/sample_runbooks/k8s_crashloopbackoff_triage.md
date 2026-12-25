# Runbook: Kubernetes Pod CrashLoopBackOff Triage

- **Service:** All workloads in `production` EKS/DOKS namespaces
- **Severity:** SEV-2 (promote to SEV-1 if fewer than 50% of replicas are Ready)
- **Owner:** Platform Infrastructure & SRE Team
- **Last Updated:** 2026-12-01

## Symptoms
- Alert `KubePodCrashLooping` fires when a container restarts more than 3 times in 10 minutes.
- `kubectl get pods` shows status `CrashLoopBackOff`, `OOMKilled`, or `Error`.
- Readiness probes fail and Service endpoints drop below desired replica count.

## Immediate Triage (First 5 Minutes)
1. Inspect pod events and exit reason:
   ```bash
   kubectl describe pod <pod-name> -n production
   ```
2. Fetch logs from the **previous** crashed container instance:
   ```bash
   kubectl logs <pod-name> -n production --previous --tail=200
   ```
3. Check termination reason (`exit code 137` indicates `OOMKilled`; `exit code 1` usually indicates app startup or config error).

## Mitigation Steps
### Case A: `OOMKilled` (Exit Code 137)
- Compare peak memory usage against the container's memory limit in the deployment manifest.
- If a sudden spike followed a release, roll back first. If traffic grew organically, patch the memory limit with a 25% headroom buffer and watch for 10 minutes.

### Case B: Missing Secret / ConfigMap / Bad Env Var
- Verify referenced Secrets and ConfigMaps exist in the `production` namespace and were not renamed.
- Do **not** print secret values into incident chat channels; share only key names.

### Case C: Failing Liveness Probe During Slow Startup
- If the app is still warming up when Kubernetes kills it, inspect `initialDelaySeconds` or move slow initialization checks to `startupProbe`.

## Escalation
- If more than 2 services enter `CrashLoopBackOff` simultaneously, suspect a cluster-wide issue (node pressure, image registry outage, or CNI failure) and page the **Platform Lead**.
- Post status updates every 15 minutes in `#platform-incidents`.
