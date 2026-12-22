#!/usr/bin/env bash
# Restore the openparliament dump into the local `openparliament` database.
#
# Safety:
#   - Runs as the non-superuser role in .env (PGUSER), so the dump cannot run
#     programs on the server or touch anything outside its own database.
#   - Streams the dump through a filter that stops at any psql meta-command
#     (e.g. \! which runs shell commands) outside COPY data blocks.
#   - Decompresses on the fly, so the multi-GB .sql file is never written to disk.
#
# Usage: bash scripts/restore.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
getenv() { grep -m1 "^$1=" "$REPO_DIR/.env" | cut -d= -f2- | tr -d '\r\357\273\277'; }

DATA_DIR="$(getenv DATA_DIR)"
DUMP="$DATA_DIR/raw/openparliament.public.sql.bz2"
LOG_DIR="$DATA_DIR/logs"
PSQL="${PSQL:-/c/Program Files/PostgreSQL/17/bin/psql.exe}"
export PGHOST="$(getenv PGHOST)" PGPORT="$(getenv PGPORT)" PGUSER="$(getenv PGUSER)"
export PGPASSWORD="$(getenv PGPASSWORD)" PGDATABASE="$(getenv PGDATABASE)"

mkdir -p "$LOG_DIR"
[ -f "$DUMP" ] || { echo "Dump not found: $DUMP" >&2; exit 1; }

echo "Restoring $DUMP into $PGDATABASE as $PGUSER ($(date))"
bzcat "$DUMP" \
  | gawk -f "$REPO_DIR/scripts/filter_dump.awk" \
  | "$PSQL" -X -q -v ON_ERROR_STOP=0 >"$LOG_DIR/restore.out" 2>"$LOG_DIR/restore.err"
echo "Finished $(date). Errors logged: $(wc -l <"$LOG_DIR/restore.err") lines in $LOG_DIR/restore.err"
