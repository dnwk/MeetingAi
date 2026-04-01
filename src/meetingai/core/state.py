from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class AppState(str, Enum):
    IDLE = "idle"
    MONITORING = "monitoring"
    RECORDING = "recording"
    PROCESSING = "processing"
    ERROR = "error"
    DISABLED = "disabled"


@dataclass
class RuntimeStatus:
    state: AppState = AppState.IDLE
    last_message: str = "Ready"
    updated_at: datetime = field(default_factory=datetime.now)

    def set_state(self, state: AppState, message: str) -> None:
        self.state = state
        self.last_message = message
        self.updated_at = datetime.now()
