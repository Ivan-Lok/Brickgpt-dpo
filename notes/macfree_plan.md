# 唔使靠 Mac 控制 EC2 嘅方案（AI 生成，2026-11-30，只係設計）

## 建議：SSM + S3 + nightwatch repo（唔使開新 controller box）

今日喺 cloud thread 實測：AWS 嘅 `ec2`、`ssm`、`s3`、`sts` endpoint 經 HTTPS 全部通；SSH（port 22）被封；
GitHub Actions API 被 proxy 封。即係 cloud thread 可以直接 call AWS API，但 SSH 唔到。
**SSM Run Command** = 經 AWS API（HTTPS）喺 box 上面行 shell：唔使 SSH、唔使 Mac、唔使 RC，冇「每個 folder 得一個 session」限制。

| | A. 細 EC2 controller（喺上面開 RC） | SSM + S3 + repo（建議） |
|---|---|---|
| 你要親手做 | 約 1–2 個鐘（開機、裝 claude CLI、login、copy keys/data） | 約 30–40 分鐘撳 console |
| 穩唔穩 | 同 Mac 一樣會 RC 斷線、每 folder 一個 session，只係搬咗地方 | 冇 RC；純 AWS API call，幾個 thread 可以同時用 |
| 成本（4 日） | 約 $4 | SSM Run Command 免費；S3 < $1 |
| 會唔會影響行緊嘅 jobs | 唔會 | 唔會（IAM role 可以即時 attach，唔使 reboot） |

## 你要親手做嘅步驟（AWS console，用 root/admin login）

1. **開 S3 bucket**（us-east-1）：名 `brickgpt-results-<隨便加啲獨特字>`，Block Public Access 保持開。（2 分鐘）
2. **開 instance role**：IAM → Roles → Create → trusted entity 揀 EC2 → attach `AmazonSSMManagedInstanceCore`
   → 名 `brickgpt-ec2-ssm`。再加一個 inline policy（下面 "BoxS3"）。（8 分鐘）
3. **將 role attach 落兩部 box**：EC2 → 揀 instance → Actions → Security → Modify IAM role → `brickgpt-ec2-ssm`。
   East（us-east-1，i-REDACTED）同 West（us-west-2，i-REDACTED）。運行中直接做，唔使 reboot。（3 分鐘）
4. **擴展 `brickgpt` IAM user 嘅 policy**：保留原本 start/stop/describe，加下面 "SSM"、"SSMDoc"、"SSMRead"、"CloudS3"。（5 分鐘）
5. **為 `brickgpt` user 開一條新 access key**（description 寫 "claude-cloud"），同 Mac 嗰條分開，有事可以單獨 revoke。
   加去 [Project settings → environment] → Cloud environment → 齒輪 → **Environment variables**
   （唔好放 Network secrets：AWS request 要 SigV4 簽名，用唔到）：
   `AWS_ACCESS_KEY_ID=…`、`AWS_SECRET_ACCESS_KEY=…`、`AWS_DEFAULT_REGION=us-east-1`、`BRICKGPT_BUCKET=<bucket 名>`。
   key 唔好貼落 chat。注意：用呢個 environment 嘅所有 session 都讀到呢啲變數。（5 分鐘）
6. 同任何一個 thread 講「done」。新開嘅 thread 會自動讀到。

Policy statements（將 `<bucket>` 換成你個 bucket 名）：

```json
{"Sid":"SSM","Effect":"Allow","Action":"ssm:SendCommand",
 "Resource":"arn:aws:ec2:*:*:instance/*",
 "Condition":{"StringEquals":{"ssm:resourceTag/Project":"brickgpt"}}},
{"Sid":"SSMDoc","Effect":"Allow","Action":"ssm:SendCommand",
 "Resource":"arn:aws:ssm:*::document/AWS-RunShellScript"},
{"Sid":"SSMRead","Effect":"Allow","Action":["ssm:GetCommandInvocation","ssm:ListCommandInvocations",
 "ssm:ListCommands","ssm:DescribeInstanceInformation","ssm:CancelCommand"],"Resource":"*"},
{"Sid":"CloudS3","Effect":"Allow","Action":["s3:ListBucket","s3:GetObject","s3:PutObject"],
 "Resource":["arn:aws:s3:::<bucket>","arn:aws:s3:::<bucket>/*"]}
```
Instance role 嘅 inline policy（"BoxS3"）：同 CloudS3 一樣。全部都冇 `s3:DeleteObject`（harvest-once：乜都唔刪）。
依然冇 RunInstances / TerminateInstances。

## Step 0（Mac online 嗰陣，由一個 Mac thread 做，約 10 分鐘，喺第 5 步之後）
`aws s3 sync project/ s3://<bucket>/mac/project/ --exclude ".venv/*"`
（約 0.4 GB，只係 copy 上去，Mac 上面嘅檔案完全唔改。呢步係跟 Builder 嘅提醒加嘅。）

## 之後 cloud thread 點操作

- **開／關／睇狀態**：thread 直接行 `aws ec2 start-instances|stop-instances|describe-instances --region …`
  （你嘅規則：開機唔使問。）
- **喺 box 行任何指令**：`aws ssm send-command --document-name AWS-RunShellScript --instance-ids … --region …
  --parameters commands=["…"]`，再用 `get-command-invocation` 攞結果（stdout 最多 24 KB；長啲就輸出去 S3）。
  Job 用 `tmux new -d -s nw-<job> '…'` 開，咁 call 即刻返回。
- **新 code**：commit 去 `brickgpt-nightwatch` 嘅 `jobs/`，box `git pull`（deploy key 已經有）。
- **狀態**：唔變，nightwatch 每 5 分鐘寫 `status/<box>.txt`（俾平嘅 Sonnet 讀）。
- **結果同 data sync**：每部 box 加 cron，每 15 分鐘
  `aws s3 sync ~/project/runs s3://<bucket>/<box>/runs --exclude "*.safetensors"`（經 SSM 裝一次）。
  East↔West 傳 pairs / adapters 經 S3。Poster 要用嘅細檔（per_build.jsonl、表）由 cloud thread 從 S3 攞落 `/mnt/project-files/`。
- **Queue / state**：`QUEUE.md` 同 `master_results.md` 由 Mac 搬入 nightwatch repo 嘅 `main`，只得一個來源。
- **Mac**：之後只係做最後 archive。online 嗰陣行 `aws s3 sync s3://<bucket> project/runs_cloud/`（只加唔刪）。

## 同 Builder 嘅 Option A 比較（/mnt/project-files/macfree_builder_notes.md）
- Job scripts 本身已經喺 box 上面用 tmux 行，要改嘅只係 Mac 嗰邊嘅 `ssh box '…'` / `scp`，換成
  `ssm send-command` / S3。唔使重寫 job scripts。
- Option A 保留 RC：headless Linux 未測試過、斷線約 10 分鐘就退出、login 要 terminal、每 folder 一個 session，
  approval 經 relay 傳都仲會甩；另外要改 security group 同加 Elastic IP。
- 後備：如果 SSM agent 點都唔 Online，之後再轉 Option A 都得，兩個唔衝突。

## 你做完之後我呢邊做嘅嘢（約 30–45 分鐘，唔會打斷 jobs）

1. 喺兩個 region 行 `describe-instance-information`，確認兩部 box 都係 `Online`。30 分鐘後都唔得：可能冇裝 agent
   或者要重啟。後備 = 由 Mac SSH 入去一次（`sudo snap restart amazon-ssm-agent`），或者等 box jobs 完、自己 stop 咗再 start
   （開機時 agent 會讀新 role）。
2. Smoke test：喺每部 box `send-command 'nvidia-smi; tmux ls'`。
3. 經 SSM 裝 S3 sync cron；兩部 box 嘅 `runs/`（logs、harvest、per_build）做第一次完整 sync。
4. 寫 `boxctl.sh`（start/stop/run/fetch helper）同一個短 skill，等所有 thread 用同一套指令。

## 成本
額外 AWS 成本 4 日約 $0–1。GPU 計劃不變（估計到星期四約 $145；上限 $250，已用約 $86）。
