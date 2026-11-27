"""Bind real runner inputs to their authorized membership without opening held-out labels."""
import json
from pathlib import Path

from krugradeai.real_data import canonical, digest


COHORT = "dcc95e1d713e32e9dff9ac32818318bf4f3ffa4ec90c75de263e6647d4e70507"
REAL_SOURCES = {"zip", "untitled", "human319", "zip320"}


def trusted_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf8"))
    fingerprint = manifest.pop("cohort_fingerprint", None)
    if fingerprint != COHORT or digest(canonical(manifest).encode()) != COHORT:
        raise ValueError("Unauthorized cohort manifest")
    return manifest


def check_cohort(records, dataset, configured_manifest, allowed):
    path = Path(configured_manifest) if configured_manifest else Path(dataset).with_name("manifest.json")
    real = any((r.provenance and (r.provenance.source_dataset or r.provenance.source in REAL_SOURCES))
               or r.id.startswith(("untitled:", "zip:", "human319:", "zip320:")) for r in records)
    if not (real or configured_manifest or path.exists()):
        return
    if not path.is_file():
        raise ValueError("Real records require the authorized cohort manifest")
    manifest = trusted_manifest(path)
    for r in records:
        membership = manifest["records"].get(r.id, {})
        if membership.get("partition") not in allowed:
            raise ValueError("Record outside authorized partition")
        row = r.model_dump(mode="json")
        row["split"] = membership["partition"]
        if digest(canonical(row).encode()) != membership["sha256"]:
            raise ValueError("Record differs from authorized cohort manifest")

def check_validation_visual_evidence(records):
    """Refuse the frozen record with incomplete visual evidence by its full hash."""
    for record in records:
        # The full-record hash already binds the exact record ID and contents.
        if (digest(canonical(record.model_dump(mode="json")).encode()) ==
                "b46b22618d4ffd82f5a72e2f376f1267b825f236421c5ca6d4ed0a064aae1925"):
            raise ValueError("Validation record lacks required visual evidence; "
                             "the full fixed Validation population cannot be scored from this OCR.")
