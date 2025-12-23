import logging
import json
import time
from datetime import datetime
from typing import Any, Dict

journey_logger = logging.getLogger("agent_journey")
journey_logger.setLevel(logging.INFO)

class AgentLogger:
    @staticmethod
    def log_event(session_id: str, agent_name: str, event_type: str, data: Dict[str, Any]):
        # Convert any ms values to seconds if passed, otherwise just log
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "session_id": session_id,
            "agent": agent_name,
            "event": event_type,
            **data
        }
        journey_logger.info(json.dumps(log_entry))

    @staticmethod
    def log_error(session_id: str, agent_name: str, error: Exception):
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "session_id": session_id,
            "agent": agent_name,
            "event": "ERROR",
            "message": str(error)
        }
        journey_logger.error(json.dumps(log_entry))