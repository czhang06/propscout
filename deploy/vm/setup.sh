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
# Public demo (GitHub Pages, deploy/demo/README.md):
#   sudo bash setup.sh demo-key                  make the deploy key; prints the public half
#   sudo bash setup.sh demo <owner/repo>         first push, then publish every 30 minutes
#   sudo bash setup.sh demo-now                  newest image, rebuild the Performance data, publish
#
# deploy/vm/migrate.ps1 runs check and install from the Windows PC.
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
  -p 127.0.0.1:8080:8080 -v $STATE:$STATE $IMAGE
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
# 15:30 UTC = 10:30 ET (11:30 in daylight time): after the 05:00 ET nightly run, before the pick windows of all
# but a few early games (tips before 16:45 UTC).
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

# ---------------------------------------------------------------------------
# Public demo: a sanitized copy of the dashboard data (no sportsbook odds, see
# propscout/public_demo.py) is pushed to a separate GitHub repo, whose Actions
# workflow builds the dashboard and publishes it to GitHub Pages. The server can
# only write to that one repo (a deploy key), never to the main code repo.
DEMO_KEY=/etc/propscout/demo_deploy_key
DEMO_REPO_DIR=/opt/propscout-demo
DEMO_OUT=$STATE/demo                 # written by the container (uid $APP_UID)

demo_key() {
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  [ -f "$DEMO_KEY" ] || ssh-keygen -q -t ed25519 -N "" -C "propscout-demo-publisher" -f "$DEMO_KEY"
  chmod 600 "$DEMO_KEY"
  echo "Add this as a deploy key WITH write access on the demo repo (Settings -> Deploy keys):"
  echo
  cat "$DEMO_KEY.pub"
}

publish_script() {
  cat >/usr/local/bin/propscout-publish-demo <<EOF
#!/usr/bin/env bash
# Copy the dashboard export without odds into the demo repo and push if anything changed.
set -euo pipefail
mkdir -p $DEMO_OUT && chown $APP_UID:$APP_UID $DEMO_OUT
docker run --rm --user $APP_UID:$APP_UID -v $STATE:$STATE $IMAGE publish-demo --out $DEMO_OUT/data >/dev/null
cd $DEMO_REPO_DIR
export GIT_SSH_COMMAND="ssh -i $DEMO_KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
git pull -q --rebase origin main || true
rm -rf data && cp -r $DEMO_OUT/data data
git add -A data
if git diff --cached --quiet; then echo "demo: no changes"; exit 0; fi
git commit -q -m "Data \$(date -u +%Y-%m-%dT%H:%MZ)"
git push -q origin main
echo "demo: pushed"
EOF
  chmod 755 /usr/local/bin/propscout-publish-demo

  cat >/etc/systemd/system/propscout-demo.service <<EOF
[Unit]
Description=Publish the PropScout public demo data
Wants=network-online.target
After=network-online.target docker.service

[Service]
Type=oneshot
ExecStart=/usr/local/bin/propscout-publish-demo
EOF
  cat >/etc/systemd/system/propscout-demo.timer <<EOF
[Unit]
Description=Publish the PropScout public demo every 30 minutes

[Timer]
OnCalendar=*:5/30
Persistent=true

[Install]
WantedBy=timers.target
EOF
}

demo() {
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  local repo="${2:?usage: sudo bash setup.sh demo <owner/repo>}"
  [ -f "$DEMO_KEY" ] || { echo "run 'sudo bash setup.sh demo-key' first and add the key on GitHub"; exit 1; }
  command -v git >/dev/null || { apt-get update -q && apt-get install -y -q git; }
  export GIT_SSH_COMMAND="ssh -i $DEMO_KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
  if [ ! -d "$DEMO_REPO_DIR/.git" ]; then
    rm -rf "$DEMO_REPO_DIR"
    git clone -q "git@github.com:$repo.git" "$DEMO_REPO_DIR" 2>/dev/null || {
      mkdir -p "$DEMO_REPO_DIR" && git -C "$DEMO_REPO_DIR" init -q -b main
      git -C "$DEMO_REPO_DIR" remote add origin "git@github.com:$repo.git"; }
  fi
  cd "$DEMO_REPO_DIR"
  git config user.name "propscout-bot"
  git config user.email "propscout-bot@users.noreply.github.com"
  # The Pages workflow and README come from the image (deploy/demo/ in the code repo).
  docker run --rm --entrypoint sh "$IMAGE" -c 'tar -C /app/deploy/demo -cf - .' | tar -xf -
  git add -A && { git diff --cached --quiet || git commit -q -m "Pages workflow"; }
  git push -q -u origin main
  publish_script
  systemctl daemon-reload
  systemctl enable --now propscout-demo.timer
  /usr/local/bin/propscout-publish-demo
  echo "Demo publishing on. Site: https://${repo%%/*}.github.io/${repo#*/}/"
}

# Everything here also happens by itself within a day of a merge (daily image pull, the export
# after each run, the 30-minute publish timer); this does it in one go.
demo_now() {
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  [ -x /usr/local/bin/propscout-publish-demo ] || { echo "run 'sudo bash setup.sh demo <owner/repo>' first"; exit 1; }
  systemctl start propscout-update.service   # waits for the pull; CI publishes only tested images
  docker run --rm --user $APP_UID:$APP_UID --cap-drop ALL --security-opt no-new-privileges \
    -v $STATE:$STATE "$IMAGE" export-performance   # waits up to 2 minutes for a running tick
  /usr/local/bin/propscout-publish-demo
}

case "${1:-}" in
  check) check ;;
  install) do_install ;;
  status) status ;;
  demo-key) demo_key ;;
  demo) demo "$@" ;;
  demo-now) demo_now ;;
  *) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
