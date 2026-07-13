from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog

from app.evaluation.base import EvaluationResult

logger = structlog.get_logger(__name__)


class EvaluationReport:
    """Generate and save evaluation reports."""

    def __init__(self, results: list[EvaluationResult]) -> None:
        self.results = results
        self.timestamp = datetime.utcnow()

    def summary(self) -> dict[str, Any]:
        if not self.results:
            return {"error": "No results to summarize"}

        avg_scores: dict[str, list[float]] = {}
        for result in self.results:
            for metric in result.metrics:
                avg_scores.setdefault(metric.name, []).append(metric.score)

        return {
            "timestamp": self.timestamp.isoformat(),
            "total_evaluations": len(self.results),
            "pass_count": sum(1 for r in self.results if r.is_pass),
            "fail_count": sum(1 for r in self.results if not r.is_pass),
            "pass_rate": sum(1 for r in self.results if r.is_pass) / max(len(self.results), 1),
            "average_scores": {
                name: sum(scores) / len(scores)
                for name, scores in avg_scores.items()
            },
            "overall_score": sum(r.total_score for r in self.results) / max(len(self.results), 1),
            "total_hallucinations": sum(r.num_hallucinations for r in self.results),
        }

    def to_json(self, filepath: str | Path | None = None) -> str:
        data = {
            "summary": self.summary(),
            "results": [r.to_dict() for r in self.results],
        }
        json_str = json.dumps(data, indent=2, default=str)
        if filepath:
            Path(filepath).write_text(json_str)
            logger.info("report_saved", path=str(filepath))
        return json_str

    def to_markdown(self) -> str:
        summary = self.summary()
        lines = [
            "# Evaluation Report",
            f"\n**Timestamp:** {self.timestamp.isoformat()}",
            f"**Total Evaluations:** {summary['total_evaluations']}",
            f"**Pass Rate:** {summary['pass_rate']:.1%}",
            f"**Overall Score:** {summary['overall_score']:.3f}",
            f"**Total Hallucinations:** {summary['total_hallucinations']}",
            "\n## Average Scores\n",
        ]
        for name, score in summary.get("average_scores", {}).items():
            lines.append(f"- **{name}:** {score:.3f}")
        lines.append("\n## Individual Results\n")
        for i, result in enumerate(self.results):
            lines.append(f"### Result {i + 1}")
            lines.append(f"- **Total Score:** {result.total_score:.3f}")
            lines.append(f"- **Pass:** {result.is_pass}")
            lines.append(f"- **Hallucinations:** {result.num_hallucinations}")
            for metric in result.metrics:
                lines.append(f"  - {metric.name}: {metric.score:.3f}")
            lines.append("")
        return "\n".join(lines)
