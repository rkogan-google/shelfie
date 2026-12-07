# Shelfie Terraform Infrastructure as Code

This module declaratively provisions all Google Cloud resources needed to run Shelfie in production:

- **Enabled APIs**: Cloud Run, Artifact Registry, Secret Manager, Cloud Trace, and Vertex AI
- **Least-Privilege Identity**: Dedicated runtime service account with minimal IAM bindings
- **Artifact Registry**: Docker repository for Shelfie container images
- **Secret Manager**: Secret container for `GOOGLE_API_KEY` (secret values are never stored in Terraform state or Git)
- **Cloud Run v2 Service**: Non-root container running `adk api_server`, startup/liveness probes on `/list-apps`, Secret Manager injection, and strategic model-routing env vars

## Usage

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your GCP project ID and container image URI

terraform init
terraform fmt -check
terraform validate
terraform plan
terraform apply
```

After the secret container is created, upload your Google AI Studio API key version out-of-band:

```bash
printf '%s' "$GOOGLE_API_KEY" | gcloud secrets versions add shelfie-google-api-key --data-file=-
```
