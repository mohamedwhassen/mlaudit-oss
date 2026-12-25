"""mlaudit: Zero-dependency static supply-chain security scanner for AI/ML models."""

from mlaudit.engine import scan_bytes, scan_file, scan_path
from mlaudit.models import FileScanResult, Finding, ScanPolicy, ScanReport, Severity
from mlaudit.sarif import report_to_sarif, write_sarif

__version__ = "0.1.0"

__all__ = [
    "FileScanResult",
    "Finding",
    "ScanPolicy",
    "ScanReport",
    "Severity",
    "__version__",
    "report_to_sarif",
    "scan_bytes",
    "scan_file",
    "scan_path",
    "write_sarif",
]
