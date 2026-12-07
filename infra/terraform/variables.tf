variable "project_id" {
  description = "Google Cloud project ID where Shelfie resources are provisioned."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run and Artifact Registry."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Base name for the Cloud Run service, Artifact Registry repo, and service account."
  type        = string
  default     = "shelfie"
}

variable "container_image" {
  description = "Full Artifact Registry container image URI to deploy to Cloud Run."
  type        = string
}

variable "fast_model" {
  description = "Fast-tier Gemini model used for routing, tool calls, and formatting."
  type        = string
  default     = "gemini-3.8-flash"
}

variable "reasoning_model" {
  description = "Reasoning-tier Gemini model used for meal planning and critic loops."
  type        = string
  default     = "gemini-3.8-pro"
}

variable "memory_backend" {
  description = "ADK MemoryService backend ('in_memory' or 'vertex_ai')."
  type        = string
  default     = "in_memory"

  validation {
    condition     = contains(["in_memory", "vertex_ai"], var.memory_backend)
    error_message = "memory_backend must be either 'in_memory' or 'vertex_ai'."
  }
}

variable "vertex_agent_engine_id" {
  description = "Optional Vertex AI Agent Engine ID when memory_backend is 'vertex_ai'."
  type        = string
  default     = ""
}

variable "approval_threshold_usd" {
  description = "Net grocery spend threshold in USD above which HITL approval is required."
  type        = number
  default     = 30
}

variable "min_instances" {
  description = "Minimum Cloud Run instance count (0 enables scale-to-zero)."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Maximum Cloud Run instance count for burst protection."
  type        = number
  default     = 3
}

variable "allow_unauthenticated" {
  description = "Whether to grant public unauthenticated access to Cloud Run (false by default)."
  type        = bool
  default     = false
}

variable "labels" {
  description = "Common resource labels applied across provisioned GCP resources."
  type        = map(string)
  default = {
    app        = "shelfie"
    managed_by = "terraform"
  }
}
