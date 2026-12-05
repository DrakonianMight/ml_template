# Optional AWS resources

Terraform here provisions a private S3 artifact bucket and private ECR repository only. It does not deploy compute or expose a model endpoint. Train first, then build the image from the repository root and push it to ECR. Deploy using your organization's approved compute platform and IAM/networking design.

```bash
uv run tsml train-demo --config configs/experiments/demo.yaml
docker build --build-arg MODEL_DIR=artifacts/demo -f deploy/Dockerfile -t timeseries-ml:latest .
```

Set `name` and `region` in a `terraform.tfvars` file that is not committed, or pass them with `-var`. Review all plans and configure a remote, encrypted Terraform state backend before team use. The example creates no IAM users or access keys; use role-based credentials.
