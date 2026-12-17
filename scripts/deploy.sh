#!/bin/bash
set -e
COMMIT=$(git rev-parse --short HEAD)
sed -i "s/const CACHE = \"notes-rag-[^\"]*\"/const CACHE = \"notes-rag-${COMMIT}\"/" ui/sw.js
systemctl restart rag

echo "Waiting for rag service to become healthy..."
for i in $(seq 1 15); do
  if curl -sf http://localhost:8080/health > /dev/null 2>&1; then
    echo "Service healthy"
    break
  fi
  if [ "$i" -eq 15 ]; then
    echo "ERROR: rag service failed to become healthy after restart" >&2
    systemctl status rag --no-pager >&2
    exit 1
  fi
  sleep 2
done

# Todo 549: the code default is read-only. CT 111 needs writes (todos, notes, ingest), so a deploy
# that comes up read-only (writes_enabled missing from the config it loads) must fail, not go quiet.
if ! curl -sf http://localhost:8080/api/health \
    | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("writes_enabled") is True else 1)'; then
  echo "ERROR: rag came up read-only. Set writes_enabled: true in the config it loads (indexer.yaml or RAG_CONFIG_PATH) or RAG_WRITES_ENABLED=1" >&2
  exit 1
fi

# Todo 579: a deploy of code that does not know RAG_AUTH_ENFORCE_GROUPS stays healthy while every
# group answers without a token. If groups are listed, each must refuse a call with no token.
ENFORCED=$(systemctl show rag -p Environment --value | tr ' ' '\n' | sed -n 's/^RAG_AUTH_ENFORCE_GROUPS=//p')
if [ -n "$ENFORCED" ]; then
  declare -A PROBE=([reminders]=/api/reminders/queue [ingest]=/api/ingest/paperless [todos]=/api/todos/next-id [admin]=/api/stats)
  for g in ${ENFORCED//,/ }; do
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:8080${PROBE[$g]}" || true)
    if [ "$code" != "401" ]; then
      echo "ERROR: group '$g' is listed in RAG_AUTH_ENFORCE_GROUPS but ${PROBE[$g]} answered $code without a token (want 401): the deployed code is not enforcing" >&2
      exit 1
    fi
  done
  echo "Auth enforcement check passed for: ${ENFORCED}"
fi

if [ -d inbox-viewer ]; then
  sed -i "s/const CACHE = 'reports-[^']*'/const CACHE = 'reports-${COMMIT}'/" inbox-viewer/templates.go
  (cd inbox-viewer && go build -o /opt/inbox-viewer/inbox-viewer .)
  systemctl restart inbox-viewer
fi

# Scheduled benches for the Grafana RAG dashboard: retrieval nightly, answers weekly
install -m 0644 deploy/rag-bench-retrieve.service deploy/rag-bench-retrieve.timer \
  deploy/rag-bench-answer.service deploy/rag-bench-answer.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now rag-bench-retrieve.timer rag-bench-answer.timer

# Hot context (todo 548): hourly rebuild of the current-state file, and one build now so it exists.
install -m 0644 deploy/rag-hot-context.service deploy/rag-hot-context.timer /etc/systemd/system/
# The job must read the same config as rag: copy rag's RAG_* settings (from its unit and drop-ins).
mkdir -p /etc/systemd/system/rag-hot-context.service.d
{
  echo '# Written by scripts/deploy.sh from `systemctl show rag`. Do not edit; change rag instead.'
  echo '[Service]'
  systemctl show rag -p Environment --value | tr ' ' '\n' | grep '^RAG_' | sed 's/^/Environment=/' || true
} > /etc/systemd/system/rag-hot-context.service.d/rag-env.conf
systemctl daemon-reload
systemctl enable --now rag-hot-context.timer
# A failed build is reported, not fatal: rag is already restarted, and a missing optional source
# must not block every later deploy. The job's own exit 1 shows in systemctl --failed.
if ! systemctl start rag-hot-context.service; then
  echo "WARNING: hot-context build failed; the timer will retry hourly" >&2
  journalctl -u rag-hot-context -n 20 --no-pager >&2 || true
fi

# Keep the forced-command receive script (deploy/receive.sh) in sync with the repo
install -m 0755 deploy/receive.sh /usr/local/sbin/notes-rag-receive

echo "Deployed commit ${COMMIT}"
