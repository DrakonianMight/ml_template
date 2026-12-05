output "artifact_bucket" {
  description = "S3 bucket for model artifacts."
  value       = aws_s3_bucket.artifacts.id
}

output "ecr_repository_url" {
  description = "ECR repository URL for the inference container."
  value       = aws_ecr_repository.inference.repository_url
}
