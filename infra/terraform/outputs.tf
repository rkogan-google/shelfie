output "cloud_run_url" {
  description = "HTTPS endpoint URL of the deployed Shelfie Cloud Run service."
  value       = google_cloud_run_v2_service.shelfie.uri
}

output "artifact_registry_repository" {
  description = "Docker image repository path in Artifact Registry."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.shelfie.repository_id}"
}

output "runtime_service_account_email" {
  description = "Least-privilege service account email assigned to Cloud Run."
  value       = google_service_account.shelfie_runtime.email
}

output "google_api_key_secret_id" {
  description = "Secret Manager secret ID where GOOGLE_API_KEY versions should be added."
  value       = google_secret_manager_secret.google_api_key.secret_id
}
