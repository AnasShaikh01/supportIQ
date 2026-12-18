from dataclasses import dataclass
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

@dataclass
class SupportIQRuntimeContext:
    db: Optional[Session] = None
    timings_out: Optional[Dict[str, float]] = None
    diagnostics_out: Optional[Dict[str, Any]] = None
    pipeline_start_time: Optional[float] = None