variable "name" {
  description = "Lowercase project identifier used in resource names."
  type        = string

  validation {
    condition     = can(regex("^[a-z0-9-]{3,30}$", var.name))
    error_message = "name must be 3-30 lowercase letters, digits, or hyphens."
  }
}

variable "region" {
  description = "AWS region for the optional artifact resources."
  type        = string
  default     = "ap-southeast-2"
}
