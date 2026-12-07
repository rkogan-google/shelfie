locals {
  required_apis = toset([
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com",
    "cloudtrace.googleapis.com",
    "aiplatform.googleapis.com",
  ])

  runtime_iam_roles = toset([
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
    "roles/aiplatform.user",
  ])
}

resource "google_project_service" "enabled_apis" {
  for_each = local.required_apis

  project                    = var.project_id
  service                    = each.value
  disable_dependent_services = false
  disable_on_destroy         = false
}

resource "google_service_account" "shelfie_runtime" {
  project      = var.project_id
  account_id   = "${var.service_name}-runtime"
  display_name = "Shelfie Cloud Run Runtime Service Account"
  description  = "Least-privilege runtime identity for the Shelfie ADK service."

  depends_on = [google_project_service.enabled_apis]
}

resource "google_project_iam_member" "runtime_roles" {
  for_each = local.runtime_iam_roles

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.shelfie_runtime.email}"
}

resource "google_artifact_registry_repository" "shelfie" {
  project       = var.project_id
  location      = var.region
  repository_id = var.service_name
  description   = "Container images for the Shelfie multi-agent concierge."
  format        = "DOCKER"
  labels        = var.labels

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret" "google_api_key" {
  project   = var.project_id
  secret_id = "${var.service_name}-google-api-key"
  labels    = var.labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret_iam_member" "api_key_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.google_api_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.shelfie_runtime.email}"
}

resource "google_cloud_run_v2_service" "shelfie" {
  name                = var.service_name
  location            = var.region
  project             = var.project_id
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false
  labels              = var.labels

  template {
    service_account = google_service_account.shelfie_runtime.email

    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }

      env {
        name  = "SHELFIE_FAST_MODEL"
        value = var.fast_model
      }

      env {
        name  = "SHELFIE_REASONING_MODEL"
        value = var.reasoning_model
      }

      env {
        name  = "SHELFIE_MEMORY_BACKEND"
        value = var.memory_backend
      }

      env {
        name  = "SHELFIE_APPROVAL_THRESHOLD_USD"
        value = tostring(var.approval_threshold_usd)
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }

      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }

      dynamic "env" {
        for_each = var.vertex_agent_engine_id != "" ? [1] : []
        content {
          name  = "VERTEX_AGENT_ENGINE_ID"
          value = var.vertex_agent_engine_id
        }
      }

      env {
        name = "GOOGLE_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.google_api_key.secret_id
            version = "latest"
          }
        }
      }

      startup_probe {
        http_get {
          path = "/list-apps"
        }
      }

      liveness_probe {
        http_get {
          path = "/list-apps"
        }
      }
    }
  }

  traffic {
    type    = "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST"
    percent = 100
  }

  depends_on = [
    google_project_service.enabled_apis,
    google_secret_manager_secret_iam_member.api_key_accessor,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  count = var.allow_unauthenticated ? 1 : 0

  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.shelfie.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
