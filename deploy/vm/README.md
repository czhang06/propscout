# PropScout on a free VM

This runs PropScout on one always-on Linux VM in place of a PC that has to stay on overnight. It is built for Oracle Cloud's Always Free tier, but any Ubuntu or Debian VM works.

| Unit | What it does |
|---|---|
| `propscout-tick.timer` | Every 10 minutes: `propscout tick`. A tick never starts while one is still running. |
| `propscout-dashboard` | The dashboard on `127.0.0.1:8080` only. Nothing is exposed to the internet. |
| `propscout-update.timer` | Daily at 15:30 UTC (10:30 ET, 11:30 in daylight time): pulls the newest image, which CI publishes only after the tests pass. |

State lives in `/var/lib/propscout`. API keys are in `/etc/propscout/env` (root-only).

## 1. Create the VM (Oracle Cloud)

1. Sign up for an Oracle Cloud account. A card is required to verify the account. Always Free resources aren't charged.
2. **Upgrade the account to Pay As You Go** and set a budget alert of about $1.
   - Free-only accounts lose Always Free servers that look idle for a week. PropScout looks idle: a short tick every 10 minutes, about 1 to 2 GB of RAM.
   - Pay As You Go isn't subject to that reclaim, and usage within the Always Free limits still costs $0.
3. Create an instance:
   - **Image:** Ubuntu 24.04.
   - **Shape:** VM.Standard.A1.Flex (Ampere, arm64). 2 OCPU and 12 GB is plenty; 1 OCPU and 6 GB also works (setup adds 4 GB of swap). The free limit is 4 OCPU and 24 GB.
   - **Boot volume:** the default 50 GB.
   - **SSH key:** download the private key it generates, for example to `$HOME\.ssh\oracle.key`.
   - If it says "out of capacity", try another availability domain, or try again later.
4. Note the instance's public IP. You don't need to open any ports; SSH (22) is enough.

## 2. Check, then move from the PC

From the repo root on the PC:

```powershell
.\deploy\vm\migrate.ps1 -Server ubuntu@<vm-ip> -Key $HOME\.ssh\oracle.key -CheckOnly
```

This tests whether the VM can reach stats.nba.com, the NBA injury PDFs, SharpAPI, Anthropic and GHCR.

**stats.nba.com blocks many cloud IP ranges.** If that check fails, PropScout can't get box scores from this VM, so don't migrate to it. Nothing on the PC has changed at this point.

If the check passes:

```powershell
.\deploy\vm\migrate.ps1 -Server ubuntu@<vm-ip> -Key $HOME\.ssh\oracle.key
```

The script does the following:
1. Disables the PC's "PropScout Tick" task, because two schedulers would spend the API quotas twice.
2. Uploads `data\` (about 950 MB before compression) and `.env` over SSH.
3. Runs `sudo bash setup.sh install` on the VM. That installs Docker, imports the data and keys, runs `propscout status` and `export`, and starts the timers.

## Using it

Open the dashboard through an SSH tunnel, then go to http://localhost:8080:

```powershell
ssh -i $HOME\.ssh\oracle.key -N -L 8080:127.0.0.1:8080 ubuntu@<vm-ip>
```

Check the timers, recent ticks and the bankroll:

```powershell
ssh -i $HOME\.ssh\oracle.key ubuntu@<vm-ip> "bash ~/setup.sh status"
```

Read the tick logs:

```powershell
ssh -i $HOME\.ssh\oracle.key ubuntu@<vm-ip> "journalctl -u propscout-tick -n 100"
```

Run a one-off command:

```bash
sudo docker run --rm --user 10001:10001 --env-file /etc/propscout/env \
  -v /var/lib/propscout:/var/lib/propscout ghcr.io/czhang06/propscout:latest agent status
```

## Weekly model monitor

There is nothing to install: the tick runs it after the first nightly run of each week, so it starts with the first image that contains it. To pull that image now, load the past-season history that ships with the code, and score the weeks so far:

```bash
sudo systemctl start propscout-update.service
for c in load-backfill run; do
  sudo docker run --rm --user 10001:10001 -v /var/lib/propscout:/var/lib/propscout \
    ghcr.io/czhang06/propscout:latest monitor $c
done
```

Both commands can be repeated safely. They hold the database for a few seconds, and a tick that starts in that time skips its turn, so avoid the 90 minutes before a tip-off.

Alerts go to three places:
- `journalctl -u propscout-tick | grep "MONITOR ALERT"`
- `/var/lib/propscout/data/monitor_status.json`: `ok`, `alert`, `no_data` or `error`, with the reasons
- the `monitor_alerts` table

`propscout monitor status` prints the status file and exits 1 on an alert, an error or a check older than 9 days. No email or webhook is set up on the VM, so nothing is pushed to you.

## Going back to the PC

1. On the VM, stop the schedule:
   ```bash
   sudo systemctl disable --now propscout-tick.timer
   ```
2. Copy `/var/lib/propscout/data` back to the PC's `data\`.
3. On the PC, turn the scheduled task back on:
   ```powershell
   Enable-ScheduledTask -TaskName "PropScout Tick"
   ```
