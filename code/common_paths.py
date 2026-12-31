#!/usr/bin/env python3
"""Central path and environment configuration for the FreeWater Brain Charts pipeline.

Override any directory via environment variables before running pipeline scripts:
  FWBC_DATA_DIR    Root workspace for preprocessed inputs and caches (default: ./workspace)
  FWBC_RAW_DIR     Root directory for BIDS/raw anatomical & diffusion datasets (default: ./raw_data)
  FWBC_ATLAS_DIR   Directory containing MNI152 2-mm & 72-tract atlas files (default: ./atlases)
  FWBC_OUT_DIR     Output directory for normative models and audit tables (default: ./outputs)
  FWBC_APP_DIR     Web application repository root containing data/ (default: repo root)
  FWBC_FIG_DIR     Output directory for publication figures (default: ./figures)
  FSLDIR           Standard FSL installation directory (default: /usr/local/fsl)
  MRTRIX_SIF       Optional Apptainer/Singularity image for MRtrix3 (empty -> native PATH)
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR  = Path(os.environ.get("FWBC_DATA_DIR", str(REPO_ROOT / "workspace")))
RAW_DIR   = Path(os.environ.get("FWBC_RAW_DIR", str(DATA_DIR / "raw")))
ATLAS_DIR = Path(os.environ.get("FWBC_ATLAS_DIR", str(DATA_DIR / "atlases")))
OUT_DIR   = Path(os.environ.get("FWBC_OUT_DIR", str(DATA_DIR / "outputs")))
APP_DIR   = Path(os.environ.get("FWBC_APP_DIR", str(REPO_ROOT)))
FIG_DIR   = Path(os.environ.get("FWBC_FIG_DIR", str(REPO_ROOT / "figures")))
FSL_DIR   = Path(os.environ.get("FSLDIR", "/usr/local/fsl"))
MRTRIX_SIF = os.environ.get("MRTRIX_SIF", "")
