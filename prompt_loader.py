"""
prompt_loader.py
────────────────
S3-backed versioned prompt loader with in-memory (per-container) cache.

Environment variables:
  PROMPT_BUCKET   (required) S3 bucket that holds prompt templates.
  PROMPT_VERSION  (optional) Default version to load. Defaults to "v1.0".

S3 key convention:
  prompts/{version}/{template_name}.txt
  e.g. prompts/v1.0/general_guardrails_v1.0.txt

Usage:
  from prompt_loader import PromptLoader

  loader = PromptLoader()
  base   = loader.load("general_guardrails")
  module = loader.load("column_mapping")
  full   = loader.compose("column_mapping")   # base + module concatenated
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from typing import Dict, Optional
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

_BASE_TEMPLATE   = "general_guardrails"
_DEFAULT_VERSION = "v1.0"
_TEMPLATE_SUFFIX = ".txt"
_S3_PREFIX       = "prompts"

# In-memory cache: { cache_key → (prompt_text, loaded_at_epoch) }
_CACHE: Dict[str, tuple[str, float]] = {}

# ── Exceptions ─────────────────────────────────────────────────────────────────

class PromptNotFoundError(Exception):
    """Raised when a prompt template cannot be found in S3."""

class PromptLoadError(Exception):
    """Raised when a prompt template cannot be loaded (permissions, decode, etc.)."""

# ── Loader ─────────────────────────────────────────────────────────────────────

class PromptLoader:
    """
    Loads and caches versioned prompt templates from S3.

    Parameters
    ----------
    bucket : str, optional
        S3 bucket name. Falls back to PROMPT_BUCKET env var.
    version : str, optional
        Prompt version string (e.g. "v1.0"). Falls back to PROMPT_VERSION env var,
        then to _DEFAULT_VERSION.
    region : str, optional
        AWS region for the S3 client. Falls back to AWS_DEFAULT_REGION or "eu-west-1".
    cache_ttl_seconds : int
        How long (seconds) a cached prompt is considered fresh. 0 = cache forever
        within the container lifetime (recommended for Lambda). Default: 0.
    """

    def __init__(
        self,
        bucket: Optional[str]  = None,
        version: Optional[str] = None,
        region: Optional[str]  = None,
        cache_ttl_seconds: int = 0,
    ) -> None:

        raw_bucket = bucket or os.environ.get("PROMPT_BUCKET", "")

        if not raw_bucket:
            raise ValueError(
                "PromptLoader requires PROMPT_BUCKET (bucket name or S3 URI)."
            )

        # ── NEW: Accept full S3 URI ───────────────────────────────
        if raw_bucket.startswith("s3://"):
            parsed = urlparse(raw_bucket)
            self.bucket = parsed.netloc
            self.prefix = parsed.path.lstrip("/")  # e.g. prompt_template/
        else:
            self.bucket = raw_bucket
            self.prefix = ""  # no extra prefix
        # ──────────────────────────────────────────────────────────

        self.version = version or os.environ.get(
            "PROMPT_VERSION",
            _DEFAULT_VERSION,
        )

        self.region = region or os.environ.get(
            "AWS_DEFAULT_REGION",
            "eu-west-1",
        )

        self.cache_ttl = cache_ttl_seconds

        self._s3 = boto3.client("s3", region_name=self.region)

        logger.info(
            "PromptLoader initialised | bucket=%s prefix=%s version=%s",
            self.bucket, self.prefix, self.version,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def load(
        self,
        template_name: str,
        version: Optional[str] = None,
    ) -> str:
        """
        Load a single prompt template by name.

        Parameters
        ----------
        template_name : str
            Template base name, e.g. "column_mapping" or "general_guardrails".
            The version suffix in the filename is appended automatically.
        version : str, optional
            Override the loader's default version for this call.

        Returns
        -------
        str
            The full text content of the prompt template.

        Raises
        ------
        PromptNotFoundError
            If the S3 object does not exist.
        PromptLoadError
            If the object cannot be read (permissions, decode error, etc.).
        """

        # Priority:
        # 1) explicit parameter
        # 2) TEMPLATE_NAME_PROMPT_VERSION env var
        # 3) PROMPT_VERSION env var
        # 4) default

        env_var = f"{template_name.upper()}_PROMPT_VERSION"

        ver = (
            version
            or os.environ.get(env_var)
            or self.version
        )

        s3_key     = self._build_key(template_name, ver)
        cache_key  = f"{self.bucket}/{s3_key}"

        # Return from cache if still fresh
        cached = _CACHE.get(cache_key)
        if cached:
            text, loaded_at = cached
            age = time.time() - loaded_at
            if self.cache_ttl == 0 or age < self.cache_ttl:
                logger.debug("PromptLoader cache HIT | key=%s age=%.1fs", cache_key, age)
                return text
            logger.debug("PromptLoader cache STALE | key=%s age=%.1fs", cache_key, age)

        # Fetch from S3
        text = self._fetch_from_s3(s3_key)
        _CACHE[cache_key] = (text, time.time())
        logger.info("PromptLoader loaded | key=%s chars=%d", s3_key, len(text))
        return text

    def compose(
        self,
        module_template: str,
        version: Optional[str] = None,
        separator: str = "\n\n",
    ) -> str:
        """
        Compose a full prompt by concatenating the base guardrails template
        with a module-specific template.

        Parameters
        ----------
        module_template : str
            Module template name, e.g. "column_mapping".
        version : str, optional
            Version override applied to BOTH templates.
        separator : str
            String inserted between the two templates. Default: double newline.

        Returns
        -------
        str
            base_prompt + separator + module_prompt
        """
        ver    = version or self.version
        base   = self.load(_BASE_TEMPLATE, version=ver)
        module = self.load(module_template, version=ver)
        composed = base + separator + module
        logger.info(
            "PromptLoader composed | module=%s version=%s total_chars=%d",
            module_template, ver, len(composed),
        )
        return composed

    def fingerprint(self, template_name: str, version: Optional[str] = None) -> str:
        """
        Return an MD5 hex digest of the loaded prompt — useful for audit logs.
        """
        text = self.load(template_name, version=version)
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def invalidate_cache(self, template_name: Optional[str] = None) -> None:
        """
        Evict one or all entries from the in-memory cache.

        Parameters
        ----------
        template_name : str, optional
            If given, evict only the cache entries for this template (all versions).
            If None, clear the entire cache.
        """
        global _CACHE
        if template_name is None:
            evicted = len(_CACHE)
            _CACHE = {}
            logger.info("PromptLoader cache CLEARED | evicted=%d", evicted)
        else:
            keys_to_del = [k for k in _CACHE if f"/{template_name}" in k]
            for k in keys_to_del:
                del _CACHE[k]
            logger.info(
                "PromptLoader cache EVICTED | template=%s evicted=%d",
                template_name, len(keys_to_del),
            )

    def list_versions(self, template_name: str) -> list[str]:
        """
        List all available versions of a template in S3.

        Returns a sorted list of version strings, e.g. ["v1.0", "v1.1", "v2.0"].
        """
        prefix = f"{_S3_PREFIX}/"
        versions: list[str] = []

        try:
            paginator = self._s3.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    # Expected pattern: prompts/v1.0/column_mapping_v1.0.txt
                    parts = key.replace(prefix, "").split("/")
                    if len(parts) == 2:
                        ver_dir, filename = parts
                        if template_name in filename:
                            versions.append(ver_dir)
        except ClientError as e:
            raise PromptLoadError(
                f"Could not list versions for '{template_name}': {e}"
            ) from e

        return sorted(set(versions))

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _build_key(self, template_name: str, version: str) -> str:
        """
        Pattern:
        {prefix}/{template_name}_{version}.txt

        Example:
        prompt_template/general_guardrails_v1.0.txt
        """

        filename = f"{template_name}_{version}{_TEMPLATE_SUFFIX}"

        if self.prefix:
            return f"{self.prefix.rstrip('/')}/{filename}"

        return filename

    def _fetch_from_s3(self, s3_key: str) -> str:
        """Download and decode a text object from S3."""
        try:
            resp = self._s3.get_object(Bucket=self.bucket, Key=s3_key)
            raw  = resp["Body"].read()
            return raw.decode("utf-8")
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in ("NoSuchKey", "404"):
                raise PromptNotFoundError(
                    f"Prompt template not found: s3://{self.bucket}/{s3_key}"
                ) from e
            raise PromptLoadError(
                f"S3 error loading s3://{self.bucket}/{s3_key}: {e}"
            ) from e
        except UnicodeDecodeError as e:
            raise PromptLoadError(
                f"UTF-8 decode error for s3://{self.bucket}/{s3_key}: {e}"
            ) from e


# ── Module-level convenience singleton ────────────────────────────────────────
# Lazily created on first use. Lambdas share this across warm invocations.

_default_loader: Optional[PromptLoader] = None


def get_loader(**kwargs) -> PromptLoader:
    """
    Return (or lazily create) the module-level default PromptLoader.
    kwargs are forwarded to PromptLoader() on first call only.
    """
    global _default_loader
    if _default_loader is None:
        _default_loader = PromptLoader(**kwargs)
    return _default_loader