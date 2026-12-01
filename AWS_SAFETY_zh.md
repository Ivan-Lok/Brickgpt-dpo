# AWS 安全設定：budget alert + auto-stop（第一次開機**之前**做）

> 中文版。英文原版：`AWS_SAFETY.md`（兩份內容一樣，command 完全相同）。

Team 預算：**$250 AWS credit**（Ivan + Megha 的 account）。g5.2xlarge 大約 $1.21/h（on-demand），spot 大約 $0.4–0.85/h（以 console 顯示的 region 價錢為準）。
如果你們各自用不同 AWS account，每個 account 都要設這兩個 budget。

一共三層保護，因為每一層單獨用都有漏洞：

| 層 | 作用 | 漏洞 |
|----|------|------|
| A. AWS Budgets（credit 用量 50/80/100% + 真錢 $1） | 通知你 credit 燒得快 / 開始付真錢 | Cost data 延遲 **8–24 小時**；只會 email，不會幫你關機 |
| B. CloudWatch billing alarm | 第二條 email 通道，獨立於 Budgets | 都會延遲約 6 小時；只在 `us-east-1` 有效 |
| C. Instance 上的 auto-stop（`scripts/auto_shutdown.sh` + CloudWatch idle alarm + `run_then_stop.sh`） | **真正把 instance stop 掉**（idle 時 / job 完成時） | Job 在跑但卡死了就幫不到 → 要自己看 log |

**C 層才是真正幫你省錢的。** A 和 B 只是煙霧警報器。

---

## A. AWS Budgets — 兩個 budget（5 分鐘）

你是用 **$250 AWS credit** 付款。Budgets 預設計 **net cost（扣除 credit 後）**，只要 credit 夠用就一直是 ~$0，
所以普通 budget **永遠不會 alert**。因此要開兩個：

| Budget | Credits 選項 | 金額 | 回答的問題 |
|--------|-------------|------|-----------|
| A1 `brickgpt-credit-usage` | **剔走**（gross usage） | $250 | 「我燒了多少 credit？」50/80/100% alert |
| A2 `brickgpt-real-money`（zero-spend 類） | **保留剔選**（net，預設） | $1 | 「我是否開始付真錢？」（credit 用完 / 過期 / 不 cover 的服務，例如 Marketplace AMI、Support） |

先檢查：**Billing → Credits** → 確認金額、**到期日（expiry date）**、**Applicable products**（要包括 EC2）。

### A1. Credit 用量 budget（console）
1. Console → **Billing and Cost Management** → **Budgets** → **Create budget**。
2. **Customize (advanced)** → **Cost budget** → Next。
3. Name `brickgpt-credit-usage`。Period **Monthly**、**Recurring**、**Fixed**，金額 **250**（如果 Ivan + Megha 兩個 account 共用一份 credit，就分開設）。
4. Scope：選 **Filter specific AWS cost dimensions** → Dimension 選 **Charge type** → **exclude Credit 和 Refund**（或者只 include **Usage**）。舊版 console：Advanced options → 剔走 Credits/Refunds。Next。
   - Period 小貼士：**Annually + Expiring budget** 都很好（計跨月總消耗，不會每月重設）。
5. **Add alert threshold** ×3：50 % **Actual**、80 % **Actual**、100 % **Forecasted** → 你的 email。
6. （可選 hard stop）在 100 % alert → **Add action** → *Stop EC2 instances*。Console 會幫你建 IAM role。
7. Create → 到 **Alerts** tab 確認有 3 個 alert。

### A2. 真錢 budget（console）
可以用 **Use a template → Zero spend budget**，或者（更清楚，推薦）自己開：
1. **Create budget → Customize (advanced) → Cost budget**。Name `brickgpt-real-money`，Monthly，Fixed，金額 **1**。
2. Scope **All AWS services**，Advanced options：**保留剔選 Credits**（預設）= 扣除 credit 後的 net cost。
3. 一個 alert：100 % **Actual** → 你的 email。Create。
如果收到這封 email：先 stop instance，再到 **Billing → Bills** 看哪項沒有被 credit cover。

### CLI 版（在你的 Mac 跑，先做好 `aws configure`）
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

**Test：** Budgets email 無法強制觸發。改為檢查：A1 顯示 IncludeCredit **False**、A2 顯示 **True**；共 3 + 1 個 alert；email 正確。
用了約 1 日之後，A1 的 "Actual" 應該有幾蚊，A2 仍然是 $0.00 → 兩個都正常運作。

---

## B. CloudWatch billing alarm（第二條 email 通道）

1. **Billing and Cost Management → Billing preferences → Alert preferences → Edit** → 剔 **Receive CloudWatch billing alerts** → Save。（需要 root 或 billing 權限。開了之後約 15 分鐘 metric 才會出現。）
2. Region 切換到 **US East (N. Virginia) us-east-1**（billing metric 只存在這個 region）。
3. CloudWatch → **Alarms → Create alarm → Select metric → Billing → Total Estimated Charge → USD**。
4. Condition：**Static, Greater than 150**（再重複一次設 250）。Period 6 小時。
5. Notification：**Create new SNS topic**，名稱 `billing-alerts`，填你的 email → Create。
6. **打開 "AWS Notification – Subscription Confirmation" 那封 email，按 Confirm。** 不按的話什麼都收不到。

CLI 版：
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

**Test（這個可以真的測）：**
```bash
aws sns publish --topic-arn "$TOPIC" --message "test"          # email should arrive in ~1 min
aws cloudwatch set-alarm-state --alarm-name billing-over-150 --state-value ALARM --state-reason test
# -> alarm email arrives; it flips back to OK on the next evaluation
```

---

## C. Auto-stop（真正省錢的部分）

### C1. 開 instance 時要注意的設定
- **Shutdown behavior: Stop**（Advanced details → *Shutdown behavior*）。EBS instance 預設就是 Stop；**千萬不要選 Terminate**，否則 disk 會沒了。
- **Termination protection: Enable**（Advanced details）。防止手滑把 disk 刪掉。
- Security group：SSH 22 只開給 **My IP**。
- 可選：如果想 `run_then_stop.sh` 把結果 sync 去 S3，要給 instance 一個有 S3 write 權限的 IAM role。

### C2. Instance 上的 idle shutdown — `scripts/auto_shutdown.sh`
每分鐘（cron）檢查一次。如果 **GPU ≤ 5 %** 而且 **CPU 5 分鐘 load ≤ 0.5**，**連續 30 分鐘** → `shutdown -h now` → instance **stop**。
連 CPU 也要檢查，因為 Gurobi labelling 只用 CPU（GPU 0 %），不能把它誤殺。

```bash
# after scripts/setup_g5.sh
bash scripts/auto_shutdown.sh test            # dry run: prints "idle ... DRY_RUN: would shutdown" (nothing running)
sudo bash scripts/auto_shutdown.sh install    # turn it on (change: sudo IDLE_MIN=45 bash scripts/auto_shutdown.sh install)
bash scripts/auto_shutdown.sh status          # what it sees now + idle counter
tail -f /var/log/auto_shutdown.log            # watch the counter
```
- 只是改 code / 看 log、沒有 job 在跑？30 分鐘後**一定會** stop。想暫停：`touch ~/KEEP_ALIVE`（有效 3 小時；再 `touch` 一次就延長，`rm ~/KEEP_ALIVE` 就恢復）。
- Idle 到第 25 分鐘，所有 SSH terminal 會收到一個 `wall` 警告。
- 關掉：`sudo bash scripts/auto_shutdown.sh uninstall`。

**真機測一次（2 分鐘，約 $0.05）：**
```bash
sudo IDLE_MIN=2 WARN_MIN=1 bash scripts/auto_shutdown.sh install
# do nothing for ~3 min -> SSH drops, console shows instance "stopped" (not terminated)
# Start it again in console (public IP changes unless you use an Elastic IP), then:
sudo bash scripts/auto_shutdown.sh install    # back to 30 min
```
Job 在跑的時候，`status` 應該顯示 `busy: gpu=..%`（generation/DPO）或 `busy: cpu load5=..`（Gurobi）。

### C3. Job 完成就 stop — `scripts/run_then_stop.sh`
```bash
tmux new -s run
bash scripts/run_then_stop.sh uv run python -m brickrl.train_dpo --pairs data/pairs_local_m5.jsonl --out runs/dpo_local_m5
# with S3 backup first:
S3_DST=s3://<bucket>/brickgpt bash scripts/run_then_stop.sh <cmd...>
```
Log 寫到 `logs/run_<時間>.log`；如果設了 `S3_DST`，就把 `runs/ data/ logs/` sync 去 S3；等 60 秒（可以 Ctrl-C 取消）然後 stop。**Job crash 了也照樣 stop**（crash 正正是最容易燒錢的情況）。
不 stop 的測試：`NO_STOP=1 bash scripts/run_then_stop.sh echo hi`。

### C4. 後備：CloudWatch idle alarm（instance 卡死都有效）
CloudWatch 預設看不到 GPU，所以這個只看 CPU，而且窗口較長（2 小時 CPU < 3 %）。用途是當機器卡死、cron 都不動時的安全網。

Console：EC2 → 選 instance → **Actions → Monitor and troubleshoot → Manage CloudWatch alarms** → *Create* → Alarm action 選 **Stop** → metric **CPU utilization**，**Average ≤ 3 %**，period 1 小時，**連續 2 個 period** → Create。

CLI：
```bash
REGION=us-east-1; IID=i-xxxxxxxx
aws cloudwatch put-metric-alarm --region $REGION --alarm-name "idle-stop-$IID" \
  --namespace AWS/EC2 --metric-name CPUUtilization --dimensions Name=InstanceId,Value=$IID \
  --statistic Average --period 3600 --evaluation-periods 2 --threshold 3 \
  --comparison-operator LessThanOrEqualToThreshold \
  --alarm-actions arn:aws:automate:$REGION:ec2:stop
```
注意：Gurobi labelling 會令 CPU > 3 %，所以真正工作時不會誤觸發。

---

## 每日習慣（便宜的保險）
- 每次收工：`aws ec2 describe-instances --query 'Reservations[].Instances[].[InstanceId,State.Name,InstanceType]' --output table` → 確認沒有忘記關、仍然 `running` 的 instance。
- 每 2–3 日看一次 **Billing → Bills**（或 Cost Explorer），不要只靠 email（會延遲）。
- Stop 了的 instance 仍然收 EBS 費：100 GB gp3 約 $8/月。Project 完成後（先把結果 copy 走）就 Terminate。另外記得刪掉剩下的 **EBS snapshot** 和 **Elastic IP**（沒有 attach 的 EIP 會收費）。
- `.pem` → `chmod 400`，絕對不要 commit 進 git。AWS key 絕對不要寫進 code / notebook。
