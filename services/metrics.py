"""
Metrics and Observability Layer
-------------------------------
Provides the EvaluationMetrics class for tracking latency, execution metadata,
quality signals, and structural logging utilities.
"""
import time
import threading
from typing import Dict, Any, Optional

class EvaluationMetrics:
    def __init__(self):
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.tool: str = "unknown"
        self.retries: int = 0
        self.result_count: int = 0
        self.relevance_score: float = 0.0
        self.success_flag: bool = False
        self.error: Optional[str] = None
        self.extra: Dict[str, Any] = {}

    def start_timer(self):
        """Starts the execution global timer."""
        self.start_time = time.time()

    def end_timer(self):
        """Ends the execution global timer."""
        self.end_time = time.time()

    def get_latency_ms(self) -> float:
        """Returns latency in milliseconds."""
        if self.start_time > 0 and self.end_time > 0:
            return round((self.end_time - self.start_time) * 1000, 2)
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the metrics for API inclusion."""
        base = {
            "tool_latency_ms": self.get_latency_ms(),
            "selected_tool": self.tool,
            "retries": self.retries,
            "result_count": self.result_count,
            "relevance_score": self.relevance_score,
            "success_flag": self.success_flag,
        }
        if self.error:
            base["error_message"] = self.error
            
        # Merge tool-specific extra properties
        base.update(self.extra)
        return base

class GlobalMetricsAggregator:
    """A thread-safe in-memory metrics aggregator."""
    def __init__(self, max_history: int = 100):
        self._lock = threading.Lock()
        self.history = []
        self.max_history = max_history

    def add_metric(self, metric: Dict[str, Any]):
        """Store an execution metric record safely."""
        with self._lock:
            self.history.append(metric)
            if len(self.history) > self.max_history:
                self.history.pop(0)

    def get_stats(self) -> Dict[str, Any]:
        """Calculates global average latencies and success metrics."""
        with self._lock:
            total = len(self.history)
            stats = {
                "total_queries": total,
                "tool_averages_ms": {},
                "avg_latency_ms": 0.0,
                "success_rate": 0.0,
                "last_tool": "N/A",
                "recent_history": list(reversed(self.history))
            }
            if total == 0:
                return stats

            tool_sums = {}
            tool_counts = {}
            total_latency = 0.0
            success_count = 0

            for m in self.history:
                tool = m.get("selected_tool", "unknown").lower()
                latency = m.get("total_latency_ms", m.get("tool_latency_ms", 0.0))
                total_latency += latency
                if m.get("success_flag"):
                    success_count += 1
                
                tool_sums[tool] = tool_sums.get(tool, 0.0) + latency
                tool_counts[tool] = tool_counts.get(tool, 0) + 1

            for tool, total_time in tool_sums.items():
                stats["tool_averages_ms"][tool] = round(total_time / tool_counts[tool], 2)
            
            stats["avg_latency_ms"] = round(total_latency / total, 2)
            stats["success_rate"] = round(success_count / total, 2)
            stats["last_tool"] = self.history[-1].get("selected_tool", "N/A")
                
            return stats

global_metrics = GlobalMetricsAggregator()
