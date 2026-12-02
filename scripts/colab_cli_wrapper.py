#!/usr/bin/env python3
"""Compatibility wrapper for Colab CLI execution.

Colab CLI 0.6.0 currently expects `jupyter_kernel_client.KernelClient`, while the
installed dependency exposes `JupyterKernelClient`. This wrapper adds the alias
before invoking the CLI. Use it for `colab exec` until the upstream package fixes
that mismatch.
"""
from __future__ import annotations

import sys

import jupyter_kernel_client

if not hasattr(jupyter_kernel_client, "KernelClient") and hasattr(
    jupyter_kernel_client, "JupyterKernelClient"
):
    jupyter_kernel_client.KernelClient = jupyter_kernel_client.JupyterKernelClient

from colab_cli.cli import main

if __name__ == "__main__":
    sys.exit(main())
