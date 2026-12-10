# AWS safety: budget alerts + auto-stop (do this BEFORE the first launch)

Team budget: **$250 AWS credits** (Ivan + Megha accounts). g5.2xlarge ≈ $1.21/h on-demand, ≈ $0.4–0.85/h spot (check the console for your region).
If you each have your own AWS account, set up both budgets in each account.

Three layers, because each one alone has a gap:

| Layer | What it does | Gap |
|-------|--------------|-----|
| A. AWS Budgets (credit usage 50/80/100% + real-money $1) | Tells you credit burn is climbing / real money started | Cost data lags **8–24 h**; it only emails, never stops anything |
| B. CloudWatch billing alarm | Second email path, independent of Budgets | Also lags ~6 h; only works in `us-east-1` |
| C. Auto-stop on the instance (`scripts/auto_shutdown.sh` + CloudWatch idle alarm + `run_then_stop.sh`) | **Actually stops the instance** when idle / when the job ends | Doesn't help if a job is running but stuck → check logs |

Layer C is the one that saves money. A and B are smoke detectors.

---

## A. AWS Budgets — two budgets (5 min)

You pay with **$250 of AWS credits**. Budgets by default count **net cost (after credits)**, which stays ~$0
while credits cover you, so a normal budget would **never alert**. So make two:

| Budget | Credits box | Amount | Answers |
|--------|-------------|--------|---------|
| A1 `brickgpt-credit-usage` | **unticked** (gross usage) | $250 | "How much credit have I burned?" alerts at 50/80/100% |
| A2 `brickgpt-real-money` (zero-spend style) | **ticked** (net, default) | $1 | "Am I paying real money?" (credits ran out / expired / service not covered, e.g. Marketplace AMI, Support) |

Check first: **Billing → Credits** → confirm amount, **expiry date**, and **Applicable products** (should include EC2).

### A1. Credit-usage budget (console)
1. Console → **Billing and Cost Management** → **Budgets** → **Create budget**.
2. **Customize (advanced)** → **Cost budget** → Next.
3. Name `brickgpt-credit-usage`. Period **Monthly**, **Recurring**, **Fixed**, amount **250** (if Ivan + Megha share one credit pool across 2 accounts, split it).
4. Scope: choose **Filter specific AWS cost dimensions** → Dimension **Charge type** → **exclude Credit and Refund** (or include only **Usage**). Older console: Advanced options → untick Credits/Refunds. Next.
   - Period tip: **Annually + Expiring budget** also works well (counts total burn across months, not reset monthly).
5. **Add alert threshold** ×3: 50 % **Actual**, 80 % **Actual**, 100 % **Forecasted** → your email.
6. (Optional hard stop) on the 100 % alert → **Add action** → *Stop EC2 instances*. Console creates the IAM role.
7. Create → check the **Alerts** tab shows 3 alerts.

### A2. Real-money budget (console)
Either the **Use a template → Zero spend budget** option, or (more explicit, recommended) a custom one:
1. **Create budget → Customize (advanced) → Cost budget**. Name `brickgpt-real-money`, Monthly, Fixed, amount **1**.
2. Scope **All AWS services**, Advanced options: **keep Credits ticked** (default) = net cost after credits.
3. One alert: 100 % **Actual** → your email. Create.
If this email ever arrives: stop instances, open **Billing → Bills** and see what isn't covered.

### Same thing with the AWS CLI (from your Mac, `aws configure` done)
```bash
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
EMAIL=you@andrew.cmu.edu
mk() {  # name amount include_credit thresholds...
  local NAME=$1 AMT=$2 CRED=$3; shift 3
  cat > /tmp/budget.json <<EOF
{"BudgetName":"$NAME","BudgetLimit":{"Amount":"$AMT","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST",
 "CostTypes":{"IncludeCredit":$CRED,"IncludeRefund":false}}
EOF
  local N="[" SEP=""
  for t in "$@"; do  # t like ACTUAL:50
    N+="$SEP{\"Notification\":{\"NotificationType\":\"${t%%:*}\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":${t##*:},\"ThresholdType\":\"PERCENTAGE\"},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$EMAIL\"}]}"; SEP=","
  done
  echo "$N]" > /tmp/notif.json
  aws budgets create-budget --account-id "$ACCOUNT" --budget file:///tmp/budget.json \
    --notifications-with-subscribers file:///tmp/notif.json
}
mk brickgpt-credit-usage 250 false ACTUAL:50 ACTUAL:80 FORECASTED:100   # gross usage
mk brickgpt-real-money   1   true  ACTUAL:100                            # net = real money
aws budgets describe-budgets --account-id "$ACCOUNT" \
  --query 'Budgets[].[BudgetName,BudgetLimit.Amount,CostTypes.IncludeCredit]' --output table   # verify
```

**Test:** you can't force a Budgets email. Verify: A1 shows IncludeCredit **False**, A2 **True**; 3 + 1 alerts; email correct.
After ~1 day of use, A1's "Actual" should show a few $ while A2 stays $0.00 → both work as intended.

---

## B. CloudWatch billing alarm (second email path)

1. **Billing and Cost Management → Billing preferences → Alert preferences → Edit** → tick **Receive CloudWatch billing alerts** → Save. (Needs root or billing permission. Takes ~15 min before the metric exists.)
2. Switch region to **US East (N. Virginia) us-east-1** (billing metrics only live there).
3. CloudWatch → **Alarms → Create alarm → Select metric → Billing → Total Estimated Charge → USD**.
4. Condition: **Static, Greater than 150** (repeat for 250). Period 6 h.
5. Notification: **Create new SNS topic** `billing-alerts`, your email → Create.
6. **Open the "AWS Notification – Subscription Confirmation" email and click Confirm.** Without this, nothing arrives.

CLI version:
```bash
export AWS_REGION=us-east-1
TOPIC=$(aws sns create-topic --name billing-alerts --query TopicArn --output text)
aws sns subscribe --topic-arn "$TOPIC" --protocol email --notification-endpoint you@andrew.cmu.edu  # then click confirm in email
for T in 150 250; do
aws cloudwatch put-metric-alarm --alarm-name "billing-over-$T" \
  --namespace AWS/Billing --metric-name EstimatedCharges --dimensions Name=Currency,Value=USD \
  --statistic Maximum --period 21600 --evaluation-periods 1 --threshold $T \
  --comparison-operator GreaterThanThreshold --alarm-actions "$TOPIC"
done
```

**Test (this one you can test):**
```bash
aws sns publish --topic-arn "$TOPIC" --message "test"          # email should arrive in ~1 min
aws cloudwatch set-alarm-state --alarm-name billing-over-150 --state-value ALARM --state-reason test
# -> alarm email arrives; it flips back to OK on the next evaluation
```

---

## C. Auto-stop (the part that saves money)

### C1. Launch settings that matter
- **Shutdown behavior: Stop** (Advanced details → *Shutdown behavior*). Default is Stop for EBS instances; **never pick Terminate**, you'd lose the disk.
- **Termination protection: Enable** (Advanced details). Stops a mis-click from deleting the disk.
- Security group: SSH 22 from **My IP** only.
- Optional: an IAM instance role with S3 write if you want `run_then_stop.sh` to sync results to S3.

### C2. On-instance idle shutdown — `scripts/auto_shutdown.sh`
Checks every minute (cron). If **GPU ≤ 5 %** and **CPU 5-min load ≤ 0.5** for **30 min in a row** → `shutdown -h now` → instance **stops**.
CPU is checked too because Gurobi labelling uses CPU only (GPU 0 %) and must not be killed.

```bash
# after scripts/setup_g5.sh
bash scripts/auto_shutdown.sh test            # dry run: prints "idle ... DRY_RUN: would shutdown" (nothing running)
sudo bash scripts/auto_shutdown.sh install    # turn it on (change: sudo IDLE_MIN=45 bash scripts/auto_shutdown.sh install)
bash scripts/auto_shutdown.sh status          # what it sees now + idle counter
tail -f /var/log/auto_shutdown.log            # watch the counter
```
- Editing code / reading logs with nothing running? It **will** stop after 30 min. To pause: `touch ~/KEEP_ALIVE` (valid 3 h; `touch` again to extend, `rm ~/KEEP_ALIVE` to resume).
- At 25 idle minutes every SSH terminal gets a `wall` warning.
- Off: `sudo bash scripts/auto_shutdown.sh uninstall`.

**Test it for real once (2 min, costs ~$0.05):**
```bash
sudo IDLE_MIN=2 WARN_MIN=1 bash scripts/auto_shutdown.sh install
# do nothing for ~3 min -> SSH drops, console shows instance "stopped" (not terminated)
# Start it again in console (public IP changes unless you use an Elastic IP), then:
sudo bash scripts/auto_shutdown.sh install    # back to 30 min
```
While a job runs, `status` should say `busy: gpu=..%` (generation/DPO) or `busy: cpu load5=..` (Gurobi).

### C3. Stop when the job ends — `scripts/run_then_stop.sh`
```bash
tmux new -s run
bash scripts/run_then_stop.sh uv run python -m brickrl.train_dpo --pairs data/pairs_local_m5.jsonl --out runs/dpo_local_m5
# with S3 backup first:
S3_DST=s3://<bucket>/brickgpt bash scripts/run_then_stop.sh <cmd...>
```
Logs to `logs/run_<time>.log`, syncs `runs/ data/ logs/` to S3 if `S3_DST` set, waits 60 s (Ctrl-C to cancel), then stops. Stops **even if the job crashes** (that's when you'd otherwise burn money).
Test without stopping: `NO_STOP=1 bash scripts/run_then_stop.sh echo hi`.

### C4. Backup: CloudWatch idle alarm (works even if the instance hangs)
CloudWatch doesn't see GPU by default, so this uses CPU only and a longer window (2 h < 3 % CPU). It's a safety net for the case where the box is wedged and cron is dead.

Console: EC2 → select instance → **Actions → Monitor and troubleshoot → Manage CloudWatch alarms** → *Create* → Alarm action **Stop** → metric **CPU utilization**, **Average ≤ 3 %**, period 1 h, **2 consecutive periods** → Create.

CLI:
```bash
REGION=us-east-1; IID=i-xxxxxxxx
aws cloudwatch put-metric-alarm --region $REGION --alarm-name "idle-stop-$IID" \
  --namespace AWS/EC2 --metric-name CPUUtilization --dimensions Name=InstanceId,Value=$IID \
  --statistic Average --period 3600 --evaluation-periods 2 --threshold 3 \
  --comparison-operator LessThanOrEqualToThreshold \
  --alarm-actions arn:aws:automate:$REGION:ec2:stop
```
Note: Gurobi labelling keeps CPU > 3 %, so it won't fire during real work.

---

## Daily habits (cheap insurance)
- End of session: `aws ec2 describe-instances --query 'Reservations[].Instances[].[InstanceId,State.Name,InstanceType]' --output table` → nothing `running` you forgot.
- Check **Billing → Bills** (or Cost Explorer) every 2–3 days, not only the emails (they lag).
- Stopped instance still costs EBS: 100 GB gp3 ≈ $8/month. Terminate (after copying results off) when the project is done. Also delete leftover **EBS snapshots** and **Elastic IPs** (an unattached EIP is billed).
- `.pem` → `chmod 400`, never in git. Never put AWS keys in code/notebooks.
