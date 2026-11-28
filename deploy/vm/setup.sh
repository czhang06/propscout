#!/usr/bin/env bash
# PropScout on one small Linux VM (built for an Oracle Cloud Always Free Ampere A1
# instance running Ubuntu, but any arm64/amd64 Ubuntu or Debian host works).
#
# It runs the same image as Kubernetes, with systemd in place of the cluster:
#   propscout-tick.timer       every 10 minutes: propscout tick (one run at a time)
#   propscout-dashboard        the dashboard on 127.0.0.1:8080 only (reach it over SSH)
#   propscout-update.timer     daily: pull the newest image that passed CI
#
#   bash setup.sh check             can this VM reach every data source? changes nothing
#   sudo bash setup.sh install      install Docker and the units; import ~/propscout-data.tgz
#                                   and ~/propscout.env if present, then start the schedule
#   bash setup.sh status            timers, last tick, bankroll
#
# deploy/vm/migrate.ps1 runs all of this from the Windows PC.
set -euo pipefail

IMAGE="${PROPSCOUT_IMAGE:-ghcr.io/czhang06/propscout:latest}"
STATE=/var/lib/propscout            # data/ (DuckDB, models, checkpoints) and export/
ENV_FILE=/etc/propscout/env         # SHARPAPI_KEY, ANTHROPIC_API_KEY (root-only, 0600)
APP_UID=10001                       # the image's non-root user
HOME_DIR="${SUDO_USER:+$(getent passwd "$SUDO_USER" | cut -d: -f6)}"
HOME_DIR="${HOME_DIR:-$HOME}"

say() { printf '\n== %s\n' "$*"; }

# ---------------------------------------------------------------------------
check() {
  # stats.nba.com blocks many cloud IP ranges, and hangs on requests that don't look
  # like nba_api's (an Origin header or HTTP/2 is enough), so this sends exactly the
  # headers nba_api does, over HTTP/1.1 like requests. Everything else is plain HTTPS.
  local season ok=0 code
  season=$(date -u +%Y)
  if [ "$(date -u +%m)" -lt 10 ]; then season=$((season - 1)); fi
  season="$season-$(printf '%02d' $(( (season + 1) % 100 )))"

  say "stats.nba.com (schedule, game logs, box scores)"
  code=$(curl -s --http1.1 --compressed -o /dev/null -w '%{http_code}' --max-time 45 \
    -H 'User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36' \
    -H 'Accept: application/json, text/plain, */*' -H 'Accept-Language: en-US,en;q=0.5' \
    -H 'Referer: https://www.nba.com/' -H 'Pragma: no-cache' -H 'Cache-Control: no-cache' \
    -H 'Sec-Ch-Ua: "Not:A-Brand";v="99", "Google Chrome";v="145", "Chromium";v="145"' \
    -H 'Sec-Ch-Ua-Mobile: ?0' -H 'Sec-Fetch-Dest: empty' \
    "https://stats.nba.com/stats/leaguegamelog?Counter=1000&DateFrom=&DateTo=&Direction=DESC&LeagueID=00&PlayerOrTeam=T&Season=$season&SeasonType=Regular+Season&Sorter=DATE" || true)
  if [ "$code" = 200 ]; then echo "ok ($season game log)"; else echo "FAILED (HTTP ${code:-timeout})"; ok=1; fi

  local host
  for host in https://ak-static.cms.nba.com https://api.sharpapi.io https://api.anthropic.com https://ghcr.io; do
    say "$host"
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "$host" || true)
    if [ -n "$code" ] && [ "$code" != 000 ]; then echo "ok (reachable, HTTP $code)"; else echo "FAILED (no answer)"; ok=1; fi
  done

  echo
  if [ $ok = 0 ]; then echo "CHECK PASSED: this VM can run PropScout."
  else echo "CHECK FAILED: don't migrate to this VM. (stats.nba.com failing means it blocks this IP range.)"; fi
  return $ok
}

# ---------------------------------------------------------------------------
write_units() {
  local run="/usr/bin/docker run --rm --user $APP_UID:$APP_UID --cap-drop ALL --security-opt no-new-privileges"

  cat >/etc/systemd/system/propscout-tick.service <<EOF
[Unit]
Description=PropScout tick: run whatever is due (lines, injuries, picks, nightly scoring)
Wants=network-online.target
After=network-online.target docker.service
Requires=docker.service

[Service]
Type=oneshot
# systemd never starts this again while a run is active, so ticks can't overlap
# (DuckDB allows one writer). A leftover container from a crash is removed first.
ExecStartPre=-/usr/bin/docker rm -f propscout-tick
ExecStart=$run --name propscout-tick --memory 8g --memory-swap -1 --env-file $ENV_FILE \\
  -v $STATE:$STATE $IMAGE tick
TimeoutStartSec=3h
EOF

  cat >/etc/systemd/system/propscout-tick.timer <<EOF
[Unit]
Description=PropScout tick every 10 minutes

[Timer]
OnCalendar=*:0/10
Persistent=true
AccuracySec=10s

[Install]
WantedBy=timers.target
EOF

  cat >/etc/systemd/system/propscout-dashboard.service <<EOF
[Unit]
Description=PropScout dashboard (127.0.0.1:8080; open it through an SSH tunnel)
After=docker.service
Requires=docker.service

[Service]
ExecStartPre=-/usr/bin/docker rm -f propscout-dashboard
ExecStart=$run --name propscout-dashboard --read-only --tmpfs /tmp \\
  -p 127.0.0.1:8080:8080 -v $STATE:$STATE:ro $IMAGE
ExecStop=/usr/bin/docker stop propscout-dashboard
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

  cat >/etc/systemd/system/propscout-update.service <<EOF
[Unit]
Description=Pull the newest PropScout image (CI publishes only after the tests pass)
Wants=network-online.target
After=network-online.target docker.service

[Service]
Type=oneshot
ExecStart=/usr/bin/docker pull -q $IMAGE
ExecStart=/bin/systemctl try-restart propscout-dashboard.service
ExecStart=/usr/bin/docker image prune -f
EOF

  cat >/etc/systemd/system/propscout-update.timer <<EOF
[Unit]
Description=Daily PropScout image update

[Timer]
# 15:30 UTC = 10:30 ET: after the 05:00 ET nightly run, before the first pick windows.
# A tick already running keeps its old image until it exits.
OnCalendar=*-*-* 15:30:00 UTC
Persistent=true

[Install]
WantedBy=timers.target
EOF
}

do_install() {
  [ "$(id -u)" = 0 ] || { echo "run with sudo: sudo bash $0 install"; exit 1; }

  # On small shapes (1 OCPU / 6 GB) the weekly retrain can spike past RAM; swap turns
  # that into a slow run instead of an OOM kill. Skipped when swap already exists.
  if [ -z "$(swapon --show --noheadings)" ]; then
    say "4 GB swap file"
    fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap -q /swapfile && swapon /swapfile
    grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  fi

  say "Docker"
  if ! command -v docker >/dev/null; then
    apt-get update -q
    DEBIAN_FRONTEND=noninteractive apt-get install -y -q docker.io
  fi
  systemctl enable --now docker
  docker pull -q "$IMAGE"

  say "state directory $STATE"
  mkdir -p "$STATE/data" "$STATE/export" /etc/propscout
  chmod 700 /etc/propscout

  local tgz="$HOME_DIR/propscout-data.tgz" env="$HOME_DIR/propscout.env"
  if [ -f "$env" ]; then
    install -m 600 -o root -g root "$env" "$ENV_FILE" && rm -f "$env"
    echo "keys moved to $ENV_FILE (root-only)"
  fi
  [ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE: copy your .env to ~/propscout.env and rerun"; exit 1; }

  if [ -f "$tgz" ]; then
    if [ -e "$STATE/data/propscout.duckdb" ]; then
      local bak="$STATE/data.bak-$(date -u +%Y%m%dT%H%M%SZ)"
      echo "existing data moved to $bak"
      mv "$STATE/data" "$bak" && mkdir -p "$STATE/data"
    fi
    tar -xzf "$tgz" -C "$STATE/data"
    rm -f "$tgz"
    echo "imported $(du -sh "$STATE/data" | cut -f1) of data"
  fi
  [ -f "$STATE/data/propscout.duckdb" ] || { echo "no database in $STATE/data: upload ~/propscout-data.tgz and rerun"; exit 1; }
  chown -R $APP_UID:$APP_UID "$STATE"

  say "sanity run in the container"
  local one="docker run --rm --user $APP_UID:$APP_UID --env-file $ENV_FILE -v $STATE:$STATE $IMAGE"
  $one status
  $one export

  say "systemd units"
  write_units
  systemctl daemon-reload
  systemctl enable --now propscout-dashboard.service propscout-update.timer propscout-tick.timer
  systemctl list-timers 'propscout-*' --no-pager
  echo
  echo "Done. The tick runs every 10 minutes; logs: journalctl -u propscout-tick -n 50"
}

status() {
  systemctl list-timers 'propscout-*' --no-pager || true
  echo
  journalctl -u propscout-tick.service -n 8 --no-pager -o cat 2>/dev/null | grep -E 'ran:|tick|error|Error' | tail -5 || true
  echo
  sudo docker run --rm --user $APP_UID:$APP_UID --env-file $ENV_FILE -v $STATE:$STATE "$IMAGE" agent status 2>/dev/null | head -25 || true
}

case "${1:-}" in
  check) check ;;
  install) do_install ;;
  status) status ;;
  *) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
