# Building Production-Grade Data Science & ML Projects as AWS-Native Applications

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [The 6-Stage Universal Architecture](#2-the-6-stage-universal-architecture)
3. [Three Reference Architectures](#3-three-reference-architectures)
4. [MLOps on AWS](#4-mlops-on-aws)
5. [Security Checklist](#5-security-checklist)
6. [Cost Engineering](#6-cost-engineering)
7. [CI/CD Blueprint](#7-cicd-blueprint)
8. [Standard Repository Structure & README Template](#8-standard-repository-structure--readme-template)
9. [Project Grading Rubric](#9-project-grading-rubric)

---

## 1. Executive Summary

Production-grade data science and machine learning on AWS is not a collection of ad hoc notebooks and one-off SageMaker experiments. It is a **repeatable application architecture** that decomposes every project—batch churn scoring, real-time fraud detection, or a GenAI document assistant—into six stages: **ingest, store, process, train, serve, and monitor**. Each stage maps to managed AWS services with clear pricing dimensions, operational trade-offs, and known failure modes.

This handbook targets mid-level Python engineers (3.11+) who can train a scikit-learn or PyTorch model locally but have not yet wired that model into a VPC-bound, IAM-scoped, cost-bounded AWS deployment. The goal is not to memorize every service name, but to internalize a **decision framework**: when to choose Kinesis over Firehose, SageMaker Serverless over a real-time endpoint, Athena over Redshift, and Step Functions over cron-on-EC2.

Three project shapes cover the majority of portfolio and production workloads:

| Shape | Latency target | Typical monthly cost (small) | Primary risk |
|-------|----------------|------------------------------|--------------|
| Batch analytics + ML | Hours to daily | $25–$80 | Stale models, silent data drift |
| Real-time streaming inference | Sub-second to seconds | $80–$350 | Cold starts, Kinesis shard hot spots |
| GenAI RAG application | Seconds (LLM-bound) | $40–$200 | Retrieval quality, token cost runaway |

Across all shapes, six non-negotiables separate demo projects from production-grade work:

1. **Infrastructure as Code (IaC)** — Terraform or CDK; one `terraform apply` reproduces the environment.
2. **CI/CD** — GitHub Actions: lint → test → plan → manual approval → apply → model deploy.
3. **Security by default** — Private subnets, least-privilege IAM, Secrets Manager, encryption everywhere.
4. **Cost guardrails** — AWS Budgets, Spot training, serverless-first inference, S3 lifecycle rules.
5. **MLOps loop** — Versioned data and models, drift detection, automated retraining triggers.
6. **Observability + demo surface** — CloudWatch dashboards, alarms, and a recruiter-visible API or UI.

The sections that follow provide service-by-service guidance, three end-to-end reference architectures with ASCII data-flow diagrams, a complete GitHub Actions workflow, a README template, a 20-criterion grading rubric, and monthly cost estimates at small, medium, and large scale. Read Section 2 first if you are new to AWS ML; skip to Section 3 if you already know the six stages and need concrete patterns to copy.

**Key takeaway:** Treat every ML project as an AWS-native application with the same skeleton. Swap services at each stage based on latency, volume, and budget—but never skip security, MLOps, or cost guardrails.

---

## 2. The 6-Stage Universal Architecture

Every DS/ML workload decomposes into six stages. The diagram below is the mental model; the tables that follow are the decision guide.

```
INGEST ──► STORE ──► PROCESS ──► TRAIN ──► SERVE ──► MONITOR
  │          │          │          │         │          │
  │          │          │          │         │          └── CloudWatch, Model Monitor,
  │          │          │          │         │              EventBridge, Budgets
  │          │          │          │         └── SageMaker Endpoint, Lambda, ECS,
  │          │          │          │             Bedrock, Batch Transform
  │          │          │          └── SageMaker Training, Autopilot, Bedrock FT
  │          │          └── Glue, EMR, Lambda, Step Functions
  │          └── S3, RDS, DynamoDB, OpenSearch, Redshift
  └── Kinesis, DMS, AppFlow, API Gateway, IoT Core
```

### 2.1 Stage Summary Matrix

| Stage | Primary services | Choose when | Pricing model | Gotcha |
|-------|------------------|-------------|---------------|--------|
| **Ingest** | Kinesis Data Streams, Firehose, DMS, AppFlow, API Gateway | Real-time events → Streams; batch SaaS export → AppFlow; DB replication → DMS | Streams: per shard-hour + PUT payload units; Firehose: per GB ingested; DMS: per replication instance hour | Kinesis Streams requires you to right-size shards; under-provisioning causes `ProvisionedThroughputExceeded` |
| **Store** | S3, Lake Formation, RDS/Aurora, DynamoDB, Redshift | Raw/curated lake → S3; transactional features → RDS; key-value lookups → DynamoDB; heavy BI → Redshift | S3: per GB-month + requests; RDS: instance hours + storage; DynamoDB: RCU/WCU or on-demand | S3 has no query engine—pair with Athena/Glue Catalog or queries feel "slow" despite cheap storage |
| **Process** | Glue ETL, Glue DataBrew, EMR, Lambda, Step Functions | Managed Spark ETL → Glue; visual prep → DataBrew; heavy/custom Spark → EMR; orchestration → Step Functions | Glue: DPU-hours; EMR: EC2 + EMR premium; Lambda: per ms + requests; Step Functions: per state transition | Glue 4.x jobs cold-start; bookmarking must be enabled or reruns duplicate data |
| **Train** | SageMaker Training, Autopilot, Spot, Bedrock fine-tuning | Custom algorithms → Training jobs; AutoML baseline → Autopilot; LLM adaptation → Bedrock | Training: instance hours (Spot ~70% off); Autopilot: search compute + training; Bedrock FT: per token + storage | SageMaker Studio/notebook instances left running burn budget—use `StopNotebookInstance` in lifecycle hooks |
| **Serve** | SageMaker real-time/async/serverless, Batch Transform, Lambda, ECS Fargate, Bedrock | Low QPS bursty → Serverless; steady high QPS → real-time endpoint; bulk scoring → Batch Transform; LLM apps → Bedrock | Real-time: instance hours 24/7; Serverless: per ms + memory; Lambda: per invocation; Bedrock: per input/output token | SageMaker Serverless max memory **6 GB** and **15-minute** max concurrency ramp—unsuitable for large models |
| **Monitor** | CloudWatch, SageMaker Model Monitor, EventBridge, Budgets, X-Ray | Metrics/logs → CloudWatch; ML drift → Model Monitor; cost → Budgets; pipeline triggers → EventBridge | CloudWatch: per metric/alarm/log GB; Model Monitor: monitoring instance hours + S3 | Model Monitor baseline must be captured at deploy time—deploying without baseline disables drift checks |

### 2.2 Per-Stage Service Deep Dive

| Stage | Service | Pricing dimension | When NOT to use | Gotcha |
|-------|---------|-------------------|-----------------|--------|
| Ingest | Kinesis Streams | Shard hour + PUT units | Simple S3 dump only | Default **500 shard** quota—request increase early |
| Ingest | Firehose | Per GB ingested | Custom multi-consumer fan-out | Buffer interval (60–900 s) adds irreducible latency |
| Ingest | DMS / AppFlow | Instance hour / flow run | Sub-second streaming | CDC on large tables needs proper source indexes |
| Store | S3 + Lake Formation | GB-month + requests | Low-latency random reads | Partition with Hive prefixes (`year=2026/month=06/`) |
| Store | DynamoDB / RDS | RCU-WCU / instance hours | Complex joins / petabyte analytics | Hot DynamoDB keys; RDS overwhelmed by ML read storms |
| Process | Glue / EMR | DPU-hour / EC2 hours | Sub-minute jobs | Glue min **2 DPU**; EMR clusters left running burn budget |
| Process | Lambda / Step Functions | GB-second / state transitions | >15 min or >10 GB RAM | Lambda **15-min max**; pick Express SFN for high volume |
| Train | SageMaker Training + Spot | Instance hours (~70% Spot off) | Hard real-time deadline | `/opt/ml/input/data` path convention is mandatory |
| Train | Autopilot / Bedrock FT | Search hours / tokens | Full custom architecture | Autopilot = leaderboard; Bedrock FT is region-specific |
| Serve | Real-time endpoint | 24/7 instance hours | Sporadic demo traffic | `ml.m5.large` ≈ **$165/mo** per instance |
| Serve | Serverless / Batch Transform | GB-ms / job hours | Models >6 GB / online API | Serverless cold start; Batch Transform payload splitting |
| Serve | Lambda / Bedrock / Fargate | Invocations / tokens / vCPU-hrs | GPU / full weight control | Lambda **10 GB max**, no GPU; Bedrock token quotas |
| Monitor | CloudWatch / Model Monitor | Metrics + log GB + monitor hours | Deep drift without baseline | DEBUG logs spike cost; baseline must match schema |
| Monitor | EventBridge / Budgets / X-Ray | Events / budget / traces | Real-time cost blocking | Budget alerts lag; X-Ray at 100% adds latency |

---

## 3. Three Reference Architectures

### 3.1 Batch Analytics + ML — Customer Churn Prediction

**Profile:** Nightly batch scoring of 2M customers; training weekly on 12 months of history; BI dashboards for marketing.

**Data flow:**

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│  CRM / App  │───►│  DMS / AppFlow│───►│  S3 Raw     │───►│  Glue ETL    │
│  (source)   │    │  (daily sync) │    │  s3://raw/  │    │  (Spark job) │
└─────────────┘    └──────────────┘    └─────────────┘    └──────┬───────┘
                                                                    │
                    ┌──────────────┐    ┌─────────────┐             ▼
                    │  QuickSight  │◄───│  Athena     │◄─── s3://curated/
                    │  (dashboard) │    │  (SQL)      │     features/
                    └──────────────┘    └─────────────┘
                           ▲
                           │
┌──────────────┐    ┌──────┴───────┐    ┌─────────────┐    ┌──────────────┐
│  S3 scores/  │◄───│  Batch       │◄───│  SageMaker  │◄───│  SageMaker   │
│  churn/      │    │  Transform   │    │  Model      │    │  Training    │
└──────────────┘    └──────────────┘    └─────────────┘    │  (weekly)    │
                                                            └──────────────┘
```

| Step | Action | Service | Output |
|------|--------|---------|--------|
| 1 | Extract CRM/account events | DMS or AppFlow | `s3://raw/churn/` |
| 2 | Clean, aggregate features (RFM, tenure, usage) | Glue ETL job | `s3://curated/features/` |
| 3 | Ad hoc exploration | Athena + Glue Catalog | SQL validation queries |
| 4 | Train XGBoost or built-in algorithm | SageMaker Training (Spot) | `model.tar.gz` in S3 |
| 5 | Register approved model | SageMaker Model Registry | Versioned model package |
| 6 | Score all customers nightly | Batch Transform | `s3://scores/churn/dt=YYYY-MM-DD/` |
| 7 | Visualize churn risk tiers | QuickSight SPICE | Marketing dashboard |

**Orchestration:** EventBridge rule `cron(0 2 * * ? *)` triggers Step Functions: `GlueStartJobRun` → `SageMakerCreateTransformJob` → SNS notify on failure.

**Python 3.11 training entry point (SageMaker script mode):**

```python
# ml/training/train.py
import argparse
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import joblib

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, default=os.environ["SM_CHANNEL_TRAIN"])
    parser.add_argument("--model-dir", type=str, default=os.environ["SM_MODEL_DIR"])
    args = parser.parse_args()

    df = pd.read_csv(os.path.join(args.train, "features.csv"))
    feature_cols = [c for c in df.columns if c not in ("customer_id", "churned")]
    X_train, X_val, y_train, y_val = train_test_split(
        df[feature_cols], df["churned"], test_size=0.2, random_state=42
    )

    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric="auc"
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    print(f"validation_auc={auc:.4f}")

    joblib.dump({"model": model, "features": feature_cols}, os.path.join(args.model_dir, "model.joblib"))
```

---

### 3.2 Real-Time Streaming Inference — Fraud Detection

**Profile:** Card authorization stream at 5K TPS peak; <100 ms inference budget; alert on score > 0.85.

**Data flow:**

```
┌──────────────┐    ┌─────────────────┐    ┌──────────────────┐
│ Payment API  │───►│ Kinesis Data    │───►│ Lambda / Flink   │
│ (auth events)│    │ Streams         │    │ (feature enrich) │
└──────────────┘    │ partition:      │    └────────┬─────────┘
                    │ card_id         │             │
                    └─────────────────┘             ▼
                                          ┌──────────────────┐
                                          │ DynamoDB         │
                                          │ (velocity feats) │
                                          └────────┬─────────┘
                                                   │
                    ┌──────────────────┐             ▼
                    │ SNS / PagerDuty  │◄─── SageMaker real-time
                    │ (high-risk alert)│     endpoint (XGBoost)
                    └──────────────────┘             ▲
                    ┌──────────────────┐             │
                    │ DynamoDB         │◄────────────┘
                    │ (decision cache) │   score + decision
                    └──────────────────┘
                           ▲
                           │
                    ┌──────┴───────────┐
                    │ Firehose (archive)│───► S3 (compliance)
                    └──────────────────┘
```

| Step | Action | Service | Latency note |
|------|--------|---------|--------------|
| 1 | Publish auth event | Kinesis Producer (SDK) | Partition by `card_id` for ordering |
| 2 | Enrich with velocity features | Lambda consumer or Managed Flink | Keep state in DynamoDB TTL table |
| 3 | Invoke model | SageMaker Runtime `invoke_endpoint` | Target p99 < 50 ms on ml.c6i.xlarge |
| 4 | Persist decision | DynamoDB `PutItem` | Single-digit ms |
| 5 | Alert if fraud score high | SNS → email/Slack/PagerDuty | Async, off critical path |
| 6 | Archive all events | Firehose → S3 | Adds 60–300 s buffer latency (acceptable) |

**Lambda enricher (Python 3.11):**

```python
# data/streaming/enricher.py
import json
import os
from datetime import datetime, timezone
import boto3

dynamodb = boto3.resource("dynamodb")
sagemaker = boto3.client("sagemaker-runtime")
table = dynamodb.Table(os.environ["VELOCITY_TABLE"])
ENDPOINT = os.environ["SAGEMAKER_ENDPOINT"]

def handler(event, context):
    outputs = []
    for record in event["Records"]:
        payload = json.loads(record["kinesis"]["data"])
        card_id = payload["card_id"]
        amount = float(payload["amount"])

        resp = table.update_item(
            Key={"card_id": card_id},
            UpdateExpression="ADD txn_count :one, amount_sum :amt SET last_seen = :ts",
            ExpressionAttributeValues={
                ":one": 1, ":amt": amount,
                ":ts": datetime.now(timezone.utc).isoformat(),
            },
            ReturnValues="UPDATED_NEW",
        )
        features = {
            "amount": amount,
            "txn_count_1h": int(resp["Attributes"]["txn_count"]),
            "amount_sum_1h": float(resp["Attributes"]["amount_sum"]),
            "merchant_category": payload.get("mcc", "unknown"),
        }

        sm_resp = sagemaker.invoke_endpoint(
            EndpointName=ENDPOINT,
            ContentType="application/json",
            Body=json.dumps(features).encode(),
        )
        score = json.loads(sm_resp["Body"].read())["score"]
        outputs.append({"card_id": card_id, "score": score, "decision": "block" if score > 0.85 else "allow"})
    return {"batchItemFailures": []}
```

**Gotcha:** SageMaker endpoint must sit in the **same VPC** as Lambda if you disable public access—configure VPC endpoints for SageMaker Runtime and DynamoDB.

---

### 3.3 GenAI RAG Application — Document Assistant

**Profile:** Internal HR policy Q&A over 10K PDF pages; citations required; 50 concurrent users.

**Data flow:**

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│ User upload │───►│ S3 docs/     │───►│ Textract /  │───►│ Chunk + embed│
│ (PDF)       │    │              │    │ pdf parse   │    │ (Lambda)     │
└─────────────┘    └──────────────┘    └─────────────┘    └──────┬───────┘
                                                                    │
                                                                    ▼
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│ Streamlit / │◄───│ API Gateway  │◄───│ Lambda or   │◄───│ OpenSearch   │
│ React UI    │    │ + Lambda     │    │ ECS FastAPI │    │ k-NN index   │
└─────────────┘    └──────────────┘    └──────┬──────┘    └──────────────┘
                                              │
                                              ▼
                                       ┌──────────────┐
                                       │ Amazon       │
                                       │ Bedrock      │
                                       │ (Claude 3)   │
                                       └──────────────┘
```

| Step | Action | Service | Detail |
|------|--------|---------|--------|
| 1 | Store raw PDFs | S3 `docs/` | Enable SSE-KMS encryption |
| 2 | Extract text | Textract or `pypdf` in Lambda | Textract for scanned docs |
| 3 | Chunk (512 tokens, 50 overlap) | Lambda | Store chunks in S3 metadata sidecar |
| 4 | Embed chunks | Bedrock Titan Embeddings | `amazon.titan-embed-text-v2:0` |
| 5 | Index vectors | OpenSearch k-NN | HNSW `ef_search` tuned for recall |
| 6 | Retrieve top-k | OpenSearch query | k=5 with MMR reranking optional |
| 7 | Generate answer | Bedrock Converse API | System prompt enforces citations |
| 8 | Log Q&A | CloudWatch Logs + S3 audit | Redact PII at ingest |

**RAG handler core (Python 3.11):**

```python
# api/rag_handler.py
import json
import os
import boto3

bedrock = boto3.client("bedrock-runtime")
os_client = boto3.client("opensearchserverless")
OPENSEARCH_ENDPOINT = os.environ["OPENSEARCH_ENDPOINT"]
INDEX = os.environ["OPENSEARCH_INDEX"]
MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"

def embed(text: str) -> list[float]:
    resp = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": text}),
    )
    return json.loads(resp["body"].read())["embedding"]

def retrieve(query: str, k: int = 5) -> list[dict]:
    vector = embed(query)
    # Use opensearch-py in production; simplified HTTP via signed requests omitted for brevity
    from opensearchpy import OpenSearch, RequestsHttpConnection
    from requests_aws4auth import AWS4Auth
    import boto3
    creds = boto3.Session().get_credentials()
    auth = AWS4Auth(creds.access_key, creds.secret_key, os.environ["AWS_REGION"], "aoss", session_token=creds.token)
    client = OpenSearch(hosts=[{"host": OPENSEARCH_ENDPOINT, "port": 443}], http_auth=auth, use_ssl=True, connection_class=RequestsHttpConnection)
    body = {"size": k, "query": {"knn": {"embedding": {"vector": vector, "k": k}}}}
    hits = client.search(index=INDEX, body=body)["hits"]["hits"]
    return [{"text": h["_source"]["text"], "source": h["_source"]["doc_id"]} for h in hits]

def generate(query: str, contexts: list[dict]) -> str:
    context_block = "\n\n".join(f"[{c['source']}] {c['text']}" for c in contexts)
    prompt = f"Answer using only the context. Cite sources.\n\nContext:\n{context_block}\n\nQuestion: {query}"
    resp = bedrock.converse(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 1024, "temperature": 0.2},
    )
    return resp["output"]["message"]["content"][0]["text"]

def handler(event, context):
    body = json.loads(event.get("body") or "{}")
    query = body["query"]
    contexts = retrieve(query)
    answer = generate(query, contexts)
    return {"statusCode": 200, "body": json.dumps({"answer": answer, "sources": [c["source"] for c in contexts]})}
```

**Gotcha:** OpenSearch Serverless collections have **minimum OCUs** billing (~$350/mo for production)—for portfolio scale, consider pgvector on Aurora Serverless v2 instead.

---

## 4. MLOps on AWS

MLOps closes the loop between experimentation and governed production deployment.

### 4.1 Experiment Tracking

| Option | When to use | Integration | Gotcha |
|--------|-------------|-------------|--------|
| SageMaker Experiments | Native SageMaker training | `Run` context in SDK v2 | Not ideal for non-SageMaker trainers without manual logging |
| MLflow on SageMaker | Team already uses MLflow | Managed MLflow tracking server | Server costs ~$150+/mo if always on—tear down for demos |
| Custom S3 + manifest | Portfolio/minimal | JSON metrics per run in `s3://experiments/` | You build the UI |

```python
# ml/training/track.py — SageMaker Experiments
from sagemaker.experiments.run import Run

with Run(experiment_name="churn-xgb", run_name="lr0.1-depth6") as run:
    run.log_parameter("learning_rate", 0.1)
    run.log_parameter("max_depth", 6)
    # ... train ...
    run.log_metric("validation_auc", 0.912)
    run.log_file("confusion_matrix", "outputs/confusion.png")
```

### 4.2 Model Registry

| Capability | SageMaker Model Registry | Implementation |
|------------|-------------------------|----------------|
| Versioning | Model package groups | Each approved artifact gets `ModelPackageVersion` |
| Approval gate | Manual `Approved` / `Rejected` status | CI/CD promotes only `Approved` |
| Lineage | Links to training job, dataset hash | Audit for compliance |
| Deploy trigger | EventBridge on status change | Auto-deploy to staging endpoint |

```python
import boto3
sm = boto3.client("sagemaker")

sm.create_model_package(
    ModelPackageGroupName="churn-models",
    ModelPackageDescription="XGB churn v1.2 — AUC 0.91",
    InferenceSpecification={
        "Containers": [{
            "Image": "246618743249.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1",
            "ModelDataUrl": "s3://my-ml-artifacts/churn/model.tar.gz",
        }],
        "SupportedContentTypes": ["application/json"],
        "SupportedResponseMIMETypes": ["application/json"],
    },
    ModelApprovalStatus="PendingManualApproval",
)
```

### 4.3 Deployment Strategies

| Strategy | How it works on SageMaker | Risk profile | Best for |
|----------|---------------------------|--------------|----------|
| **All-at-once** | Update endpoint `ProductionVariants` to new model | Downtime during swap | Batch-only, dev/staging |
| **Blue/green** | Create `ProductionVariant` B, shift traffic 100% via variant weights | Rollback = revert weights | Major model version bumps |
| **Canary** | Linear traffic shift (e.g., 10% → 50% → 100%) over hours | Limits blast radius | Production with SLA |
| **Shadow** | Shadow variant receives copy of traffic; responses discarded | Zero user impact | Validate new model on live data |

SageMaker deployment configuration (canary via variant weights):

```python
sm.update_endpoint_weights_and_capacities(
    EndpointName="churn-prod",
    DesiredWeightsAndCapacities=[
        {"VariantName": "blue-v1", "DesiredWeight": 90},
        {"VariantName": "green-v2", "DesiredWeight": 10},
    ],
)
```

### 4.4 Drift Detection

| Monitor type | What it detects | Schedule | Action on breach |
|--------------|-----------------|----------|------------------|
| Data quality | Missing columns, type violations | Hourly | SNS alert, block deploy |
| Model quality | AUC/RMSE degradation vs baseline | Daily | Trigger retraining |
| Bias drift | Demographic parity shift | Weekly | Human review |
| Feature attribution | SHAP distribution shift | Daily | Investigate upstream ETL |

Enable Model Monitor at deploy:

```python
from sagemaker.model_monitor import DefaultModelMonitor

monitor = DefaultModelMonitor(
    role=role,
    instance_count=1,
    instance_type="ml.m5.xlarge",
    volume_size_in_gb=20,
    max_runtime_in_seconds=3600,
)
monitor.create_monitoring_schedule(
    monitor_schedule_name="churn-data-drift",
    endpoint_input="churn-prod",
    output_s3_uri="s3://my-ml-monitoring/reports/",
    statistics=monitor.baseline_statistics(),
    constraints=monitor.suggested_constraints(),
    schedule_cron_expression="cron(0 * * * ? *)",
)
```

### 4.5 Automated Retraining Pipeline

```
EventBridge (weekly) ──► Step Functions ──► Glue (refresh features)
                              │
                              ├──► SageMaker Training (Spot)
                              ├──► Model Evaluation (Lambda: AUC > 0.88?)
                              ├──► Register Model (Pending approval)
                              └──► SNS notify ML team
```

Human approves in registry → second Step Function deploys canary endpoint update.

**Terraform snippet — EventBridge → Step Functions:**

```hcl
resource "aws_cloudwatch_event_rule" "retrain_weekly" {
  name                = "churn-weekly-retrain"
  schedule_expression = "cron(0 3 ? * SUN *)"
}

resource "aws_cloudwatch_event_target" "retrain_sfn" {
  rule      = aws_cloudwatch_event_rule.retrain_weekly.name
  target_id = "StartRetrainPipeline"
  arn       = aws_sfn_state_machine.retrain.arn
  role_arn  = aws_iam_role.eventbridge_sfn.arn
}
```

---

## 5. Security Checklist

Use this checklist before any public demo or production launch.

### 5.1 IAM Least Privilege

| Pattern | Implementation | Anti-pattern |
|---------|----------------|--------------|
| Service-specific roles | `SageMakerExecutionRole` with S3 prefix scoped to project bucket | `AdministratorAccess` on training role |
| PassRole scoping | CI role may `iam:PassRole` only to known role ARNs | `PassRole *` |
| Condition keys | `"StringEquals": {"aws:SourceAccount": "123456789012"}` | Cross-account without external ID |
| Session tags | ABAC for multi-team Studio | Shared single IAM user |

**Example IAM policy fragment (training role):**

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
      "Resource": [
        "arn:aws:s3:::my-ml-project",
        "arn:aws:s3:::my-ml-project/*"
      ]
    },
    {
      "Effect": "Allow",
      "Action": ["logs:CreateLogStream", "logs:PutLogEvents"],
      "Resource": "arn:aws:logs:us-east-1:123456789012:log-group:/aws/sagemaker/*"
    }
  ]
}
```

### 5.2 VPC Design for ML

| Component | Recommendation | Reason |
|-----------|----------------|--------|
| SageMaker Studio | Private subnets + VPC endpoints | No public internet egress for data |
| Endpoints required | S3 (Gateway), SageMaker API/Runtime, ECR, CloudWatch Logs, STS | Avoid NAT costs where possible |
| NAT Gateway | One per AZ max for egress to PyPI | NAT is ~$32/mo/AZ + data processing |
| Security groups | Endpoint SG allows 443 from app SG only | No `0.0.0.0/0` ingress on endpoints |
| Network ACLs | Default + deny unexpected CIDRs | Defense in depth |

### 5.3 Secrets & Encryption

| Item | Service | Requirement |
|------|---------|-------------|
| API keys, DB passwords | Secrets Manager | Rotation enabled for RDS |
| S3 data lake | SSE-KMS with CMK | Separate key per environment |
| Model artifacts | SSE-S3 minimum; KMS for regulated | Bucket policy denies unencrypted puts |
| In transit | TLS 1.2+ everywhere | Disable HTTP on S3 bucket policy |
| SageMaker private endpoint | `EnableNetworkIsolation` + VPC config | No internet on training job |

```hcl
resource "aws_s3_bucket_server_side_encryption_configuration" "ml_bucket" {
  bucket = aws_s3_bucket.ml.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.ml.arn
    }
    bucket_key_enabled = true
  }
}
```

### 5.4 Pre-Launch Security Checklist

| # | Check | Pass criteria |
|---|-------|---------------|
| 1 | No long-lived access keys in Git | Gitleaks/secret scan clean |
| 2 | IMDSv2 required on EC2/EMR | `HttpTokens=required` |
| 3 | S3 buckets block public access | All four BPA settings true |
| 4 | CloudTrail enabled | Multi-region trail to encrypted S3 |
| 5 | SageMaker endpoint not public | `VpcConfig` set when required |
| 6 | KMS key policies least-privilege | No `Principal: *` |
| 7 | GitHub OIDC to AWS | No static AWS keys in CI |
| 8 | Model input validation | Reject oversized/malformed payloads |
| 9 | GuardDuty enabled | Findings routed to SNS |
| 10 | Data classification tags | PII columns encrypted/masked at ingest |

---

## 6. Cost Engineering

### 6.1 Service Pricing Dimensions

| Service | Pricing dimension | Typical cost driver |
|---------|-------------------|---------------------|
| S3 Standard | GB-month + PUT/GET requests | Storing full history unpartitioned |
| Kinesis Streams | Shard-hour + PUT payload units | Over-sharding |
| Glue | DPU-hour | Running large DPUs for tiny jobs |
| SageMaker Training | Instance hour (On-Demand or Spot) | GPU instances left running |
| SageMaker Endpoint | Instance hour 24/7 | Real-time endpoint for demo traffic |
| SageMaker Serverless | GB-ms + requests | High QPS sustained |
| Lambda | GB-second + requests | High memory + long duration |
| Athena | Data scanned ($5/TB) | Unpartitioned queries |
| OpenSearch Serverless | OCU-hour | Minimum OCUs for dev |
| Bedrock | Input/output tokens | Long context windows |
| NAT Gateway | Hour + per GB processed | All egress through NAT |
| CloudWatch Logs | Ingestion + storage | Verbose logging |

### 6.2 Monthly Estimates by Architecture

Assumptions: **us-east-1**, moderate data volumes, no free tier. Ranges include compute + storage + transfer; exclude one-time setup labor.

#### Batch Churn (small / medium / large)

| Component | Small | Medium | Large |
|-----------|-------|--------|-------|
| S3 (raw + curated + scores) | $5 | $25 | $120 |
| Glue ETL (daily) | $15 | $60 | $200 |
| Athena queries | $3 | $15 | $80 |
| SageMaker Training (weekly Spot) | $8 | $40 | $180 |
| Batch Transform (nightly) | $10 | $45 | $150 |
| QuickSight (1 author) | $24 | $24 | $48 |
| CloudWatch + alarms | $5 | $15 | $40 |
| **Total** | **~$70/mo** | **~$224/mo** | **~$818/mo** |

#### Real-Time Fraud (small / medium / large)

| Component | Small | Medium | Large |
|-----------|-------|--------|-------|
| Kinesis (2 / 8 / 40 shards) | $22 | $88 | $440 |
| Lambda consumers | $5 | $35 | $180 |
| DynamoDB on-demand | $8 | $45 | $250 |
| SageMaker endpoint (1 / 2 / 6 instances) | $165 | $330 | $990 |
| Firehose + S3 archive | $5 | $20 | $90 |
| NAT + VPC endpoints | $35 | $70 | $140 |
| CloudWatch | $8 | $25 | $80 |
| **Total** | **~$248/mo** | **~$613/mo** | **~$2,170/mo** |

#### GenAI RAG (small / medium / large)

| Component | Small | Medium | Large |
|-----------|-------|--------|-------|
| S3 documents | $3 | $12 | $50 |
| Lambda ingest + API | $5 | $25 | $100 |
| OpenSearch Serverless (min OCUs) | $175 | $350 | $700 |
| Bedrock embeddings + inference | $15 | $120 | $600 |
| API Gateway | $1 | $5 | $25 |
| CloudWatch | $5 | $15 | $40 |
| **Total** | **~$204/mo** | **~$527/mo** | **~$1,515/mo** |

*Portfolio tip:* A **small** RAG demo can drop to **~$40/mo** using Aurora Serverless v2 + pgvector instead of OpenSearch Serverless.

### 6.3 Ten Cost-Cutting Tactics

| # | Tactic | Savings mechanism | Applies to |
|---|--------|-------------------|------------|
| 1 | SageMaker Spot Training | ~70% off instance hours | Train stage |
| 2 | Tear down endpoints with `terraform destroy` after demos | Eliminates 24/7 instance cost | Serve stage |
| 3 | SageMaker Serverless vs real-time endpoint | Pay per ms idle | Low-QPS APIs |
| 4 | S3 Intelligent-Tiering + lifecycle to Glacier | Storage class automation | Store stage |
| 5 | Athena partition projection + Parquet | Scan less data per query | Process/analytics |
| 6 | Right-size Kinesis shards (start at 1–2) | Shard-hour linear cost | Ingest |
| 7 | VPC Gateway Endpoint for S3 | Avoid NAT data processing | Network |
| 8 | Batch Transform instead of real-time for churn | Instance hours only during job | Batch ML |
| 9 | Bedrock prompt caching + shorter context | Fewer input tokens | GenAI |
| 10 | AWS Budgets + Cost Anomaly Detection at $50 threshold | Prevent surprise bills | All stages |

**AWS Budgets Terraform:**

```hcl
resource "aws_budgets_budget" "ml_project" {
  name         = "ml-project-monthly"
  budget_type  = "COST"
  limit_amount = "150"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = ["ml-team@example.com"]
  }
}
```

---

## 7. CI/CD Blueprint

Full GitHub Actions workflow: lint Python, run tests, Terraform plan with manual approval, apply, deploy approved SageMaker model.

**Prerequisites:** GitHub OIDC provider in AWS, IAM role `arn:aws:iam::123456789012:role/github-actions-ml`, Terraform state in S3 backend.

```yaml
# .github/workflows/ci-cd.yml
name: ML Project CI/CD

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  workflow_dispatch:

permissions:
  id-token: write
  contents: read
  pull-requests: write

env:
  AWS_REGION: us-east-1
  TF_VERSION: 1.7.5
  PYTHON_VERSION: "3.11"
  TF_WORKING_DIR: infra
  MODEL_PACKAGE_GROUP: churn-models

jobs:
  lint-and-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install ruff pytest boto3 sagemaker pandas scikit-learn xgboost
          pip install -r ml/requirements.txt

      - name: Ruff lint
        run: ruff check ml/ data/ api/

      - name: Ruff format check
        run: ruff format --check ml/ data/ api/

      - name: Unit tests
        run: pytest ml/tests/ -v --tb=short

  terraform-plan:
    needs: lint-and-test
    runs-on: ubuntu-latest
    if: github.event_name == 'pull_request' || github.ref == 'refs/heads/main'
    defaults:
      run:
        working-directory: ${{ env.TF_WORKING_DIR }}
    steps:
      - uses: actions/checkout@v4

      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          role-to-assume: arn:aws:iam::123456789012:role/github-actions-ml
          aws-region: ${{ env.AWS_REGION }}

      - name: Setup Terraform
        uses: hashicorp/setup-terraform@v3
        with:
          terraform_version: ${{ env.TF_VERSION }}

      - name: Terraform Init
        run: terraform init -input=false

      - name: Terraform Validate
        run: terraform validate

      - name: Terraform Plan
        id: plan
        run: |
          terraform plan -input=false -out=tfplan -no-color | tee plan.txt
        env:
          TF_VAR_environment: staging

      - name: Comment plan on PR
        if: github.event_name == 'pull_request'
        uses: actions/github-script@v7
        with:
          script: |
            const fs = require('fs');
            const plan = fs.readFileSync('infra/plan.txt', 'utf8').slice(0, 65000);
            github.rest.issues.createComment({
              issue_number: context.issue.number,
              owner: context.repo.owner,
              repo: context.repo.repo,
              body: `## Terraform Plan\n\`\`\`\n${plan}\n\`\`\``
            });

      - name: Upload plan artifact
        uses: actions/upload-artifact@v4
        with:
          name: tfplan
          path: infra/tfplan

  terraform-apply:
    needs: terraform-plan
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main' && github.event_name != 'pull_request'
    environment: production
    defaults:
      run:
        working-directory: ${{ env.TF_WORKING_DIR }}
    steps:
      - uses: actions/checkout@v4

      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          role-to-assume: arn:aws:iam::123456789012:role/github-actions-ml
          aws-region: ${{ env.AWS_REGION }}

      - name: Setup Terraform
        uses: hashicorp/setup-terraform@v3
        with:
          terraform_version: ${{ env.TF_VERSION }}

      - name: Download plan artifact
        uses: actions/download-artifact@v4
        with:
          name: tfplan
          path: infra

      - name: Terraform Init
        run: terraform init -input=false

      - name: Terraform Apply
        run: terraform apply -input=false -auto-approve tfplan

  deploy-model:
    needs: terraform-apply
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    environment: production
    steps:
      - uses: actions/checkout@v4

      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          role-to-assume: arn:aws:iam::123456789012:role/github-actions-ml
          aws-region: ${{ env.AWS_REGION }}

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}

      - name: Install SageMaker SDK
        run: pip install boto3 sagemaker

      - name: Deploy latest approved model
        env:
          ENDPOINT_NAME: churn-prod
        run: |
          python <<'PYEOF'
          import boto3
          import os

          sm = boto3.client("sagemaker")
          group = os.environ.get("MODEL_PACKAGE_GROUP", "churn-models")
          endpoint = os.environ["ENDPOINT_NAME"]

          packages = sm.list_model_packages(
              ModelPackageGroupName=group,
              ModelApprovalStatus="Approved",
              SortBy="CreationTime",
              SortOrder="Descending",
              MaxResults=1,
          )["ModelPackageSummaryList"]

          if not packages:
              raise SystemExit("No approved model package found")

          model_package_arn = packages[0]["ModelPackageArn"]

          # Create model from registry
          model_name = f"deploy-{packages[0]['ModelPackageVersion']}"
          sm.create_model(
              ModelName=model_name,
              Containers=[{
                  "ModelPackageName": model_package_arn,
              }],
              ExecutionRoleArn="arn:aws:iam::123456789012:role/SageMakerExecutionRole",
          )

          # Update endpoint with new production variant (blue/green pattern)
          config_name = f"{model_name}-config"
          sm.create_endpoint_config(
              EndpointConfigName=config_name,
              ProductionVariants=[{
                  "VariantName": "primary",
                  "ModelName": model_name,
                  "InitialInstanceCount": 1,
                  "InstanceType": "ml.m5.large",
                  "InitialVariantWeight": 1,
              }],
          )

          sm.update_endpoint(
              EndpointName=endpoint,
              EndpointConfigName=config_name,
          )

          waiter = sm.get_waiter("endpoint_in_service")
          waiter.wait(EndpointName=endpoint)
          print(f"Deployed {model_package_arn} to {endpoint}")
          PYEOF
```

**Manual approval gate:** The `environment: production` blocks on `terraform-apply` and `deploy-model` require GitHub Environment protection rules with required reviewers.

---

## 8. Standard Repository Structure & README Template

### 8.1 Repository Layout

```
churn-prediction-aws/
├── README.md                 # Problem, architecture, cost, demo instructions
├── .github/
│   └── workflows/
│       └── ci-cd.yml         # Lint, test, plan, apply, deploy
├── infra/                    # Terraform (or CDK)
│   ├── backend.tf            # S3 remote state
│   ├── providers.tf
│   ├── variables.tf
│   ├── vpc.tf
│   ├── s3.tf
│   ├── iam.tf
│   ├── glue.tf
│   ├── sagemaker.tf
│   ├── stepfunctions.tf
│   └── outputs.tf
├── data/
│   ├── ingestion/            # DMS task configs, AppFlow definitions
│   └── etl/
│       └── glue_job.py       # Spark ETL script
├── ml/
│   ├── requirements.txt
│   ├── notebooks/            # EDA only — not production path
│   ├── training/
│   │   ├── train.py
│   │   └── Dockerfile        # Custom container if needed
│   ├── inference/
│   │   └── inference.py      # SageMaker entry point
│   ├── evaluation/
│   │   └── evaluate.py
│   └── tests/
│       └── test_features.py
├── api/
│   └── handler.py            # Lambda or FastAPI app
├── app/                      # Optional Streamlit/React demo
│   └── streamlit_app.py
├── docs/
│   └── architecture.png
├── Makefile                  # `make test`, `make plan`, `make deploy`
└── .env.example              # Never commit secrets
```

### 8.2 README Template

```markdown
# Project Name — One-Line Value Proposition

> Batch churn prediction (or: real-time fraud / RAG assistant) built as an AWS-native ML application.

## Problem

Describe the business problem, dataset, and success metric (e.g., AUC ≥ 0.88, p99 latency < 100 ms).

## Architecture

![Architecture](docs/architecture.png)

| Stage | AWS services used |
|-------|-------------------|
| Ingest | DMS → S3 |
| Store | S3 data lake + Glue Catalog |
| Process | Glue ETL |
| Train | SageMaker Training (Spot) |
| Serve | Batch Transform / Endpoint / Bedrock |
| Monitor | CloudWatch + Model Monitor |

## Prerequisites

- AWS account with admin access (or scoped deploy role)
- Terraform >= 1.5, Python 3.11, Docker (optional)
- AWS CLI v2 configured

## Quick start

```bash
git clone https://github.com/you/project.git
cd project
cp .env.example .env
cd infra && terraform init && terraform apply
```

## Demo

- **API:** `curl -X POST https://API_ID.execute-api.us-east-1.amazonaws.com/prod/predict -d '{"features": {...}}'`
- **UI:** `streamlit run app/streamlit_app.py`

## Estimated monthly cost

| Scale | Estimate |
|-------|----------|
| Demo (tear down nightly) | ~$15 |
| Small production | ~$70 |

## MLOps

- Experiments: SageMaker Experiments (`churn-xgb`)
- Registry: `churn-models` model package group
- Retrain: weekly EventBridge → Step Functions

## Security

- Private VPC, no public S3, Secrets Manager for credentials
- See [SECURITY.md](docs/SECURITY.md)

## License

MIT
```

---

## 9. Project Grading Rubric

Score each criterion **1 (missing)** to **5 (production-grade)**. Total ≥ 80/100 indicates portfolio-ready; ≥ 90 indicates senior-level craft.

| # | Criterion | 1 — Poor | 3 — Adequate | 5 — Excellent |
|---|-----------|----------|--------------|---------------|
| 1 | **Problem definition** | No metric or baseline | Metric stated | Metric + business context + baseline comparison |
| 2 | **Architecture diagram** | Missing | Hand-drawn boxes | End-to-end labeled diagram matching deployed resources |
| 3 | **IaC coverage** | Console-only | Partial Terraform | Full reproducible stack + remote state |
| 4 | **Repo structure** | Flat notebook | Partial layout | Standard layout (infra/data/ml/api/workflows) |
| 5 | **Data versioning** | Latest CSV only | Dated S3 prefixes | Manifest + hash + catalog integration |
| 6 | **Feature engineering** | Ad hoc in notebook | Scripted ETL | Tested pipeline with schema contracts |
| 7 | **Training reproducibility** | Random seeds missing | Seeded training | Container + locked deps + experiment logs |
| 8 | **Model evaluation** | Accuracy only | Multiple metrics | Confusion matrix + slice analysis + error cases |
| 9 | **Model registry** | Pickle in repo | S3 artifact | SageMaker Model Registry with approval status |
| 10 | **Deployment** | Local `predict()` | Manual endpoint | CI/CD deploy with rollback path |
| 11 | **Inference latency** | Not measured | Average reported | p50/p99 under stated SLA |
| 12 | **Batch vs real-time fit** | Wrong pattern chosen | Works but over-provisioned | Right-sized pattern with justification |
| 13 | **Monitoring** | None | CloudWatch logs | Dashboards + alarms + Model Monitor |
| 14 | **Drift detection** | Not mentioned | Manual re-check plan | Automated baseline + scheduled monitor |
| 15 | **Security** | Public buckets | Private S3 | VPC + IAM least privilege + encryption |
| 16 | **Secrets management** | Keys in code | Env vars | Secrets Manager + OIDC in CI |
| 17 | **Cost transparency** | Unknown | Rough guess | Itemized table + Budgets alarm |
| 18 | **Cost optimization** | Always-on GPU | Spot training | Serverless/Spot + lifecycle + teardown docs |
| 19 | **Demo usability** | README only | curl example | UI or Swagger + sample data + GIF |
| 20 | **Documentation** | Sparse | README covers setup | README + runbook + architecture decision records |

### Scoring guide

| Total score | Interpretation |
|-------------|----------------|
| 20–39 | Tutorial exercise — not portfolio-ready |
| 40–59 | Proof of concept — gaps in ops/security |
| 60–79 | Solid portfolio piece — polish MLOps and cost |
| 80–89 | Production-minded — recruiter-ready |
| 90–100 | Staff-level craft — cite in interviews confidently |

---

*Report version 1.0 — AWS us-east-1 pricing references as of 2026. Validate current pricing on the AWS Pricing Calculator before budgeting.*
