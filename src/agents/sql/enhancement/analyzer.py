# src/agents/sql/enhancement/analyzer.py
"""
Enhancement Service
Generates insights and recommendations from query results
Adapted from modules/enhanced_response.py for LangGraph integration
"""

from typing import Dict, List, Any
import logging
import statistics

from src.agents.sql.schemas import DataInsight, TemplateMatch

logger = logging.getLogger(__name__)


class EnhancementService:
    """
    Result enhancement service for generating insights

    Adapted from your existing enhanced_response.py module
    """

    def __init__(self, enabled: bool = True):
        """
        Initialize enhancement service

        Args:
            enabled: Enable/disable enhancement features
        """
        self.enabled = enabled
        logger.info(f"Enhancement service initialized (enabled: {enabled})")

    def enhance(
        self, results: Dict[str, Any], query: str, template_match: TemplateMatch
    ) -> Dict[str, Any]:
        """
        Generate insights, recommendations, and data quality notes

        Args:
            results: Query execution results
            query: Original user query
            template_match: Template matching details

        Returns:
            Dict with:
            - insights: List[DataInsight]
            - recommendations: List[str]
            - data_quality_notes: List[str]
        """
        if not self.enabled:
            return {"insights": [], "recommendations": [], "data_quality_notes": []}

        data = results.get("rows", [])

        if not data:
            return {
                "insights": [],
                "recommendations": [
                    "No data returned - try broadening your search criteria"
                ],
                "data_quality_notes": [],
            }

        logger.info(f"Generating enhancements for {len(data)} rows")

        # Generate different types of analysis
        insights = []
        recommendations = []
        quality_notes = []

        # Distribution analysis
        distribution_insights = self._analyze_distribution(data)
        insights.extend(distribution_insights)

        # Ranking analysis
        ranking_insights = self._analyze_ranking(data)
        insights.extend(ranking_insights)

        # Anomaly detection
        anomaly_insights = self._detect_anomalies(data)
        insights.extend(anomaly_insights)

        # Data quality checks
        quality_notes = self._check_data_quality(data)

        # Generate recommendations
        recommendations = self._generate_recommendations(data, query, template_match)

        logger.info(
            f"Generated {len(insights)} insights, {len(recommendations)} recommendations"
        )

        return {
            "insights": insights,
            "recommendations": recommendations,
            "data_quality_notes": quality_notes,
        }

    def _analyze_distribution(self, data: List[Dict]) -> List[DataInsight]:
        """
        Analyze data distribution patterns

        Detects concentration, imbalance, etc.
        """
        insights = []

        if len(data) < 5:
            return insights

        # Find numeric columns
        numeric_cols = self._find_numeric_columns(data)

        for col in numeric_cols:
            try:
                values = [row[col] for row in data if row.get(col) is not None]
                if not values:
                    continue

                # Calculate concentration (top 20% share)
                sorted_values = sorted(values, reverse=True)
                top_20_count = max(1, len(sorted_values) // 5)
                top_20_sum = sum(sorted_values[:top_20_count])
                total_sum = sum(values)

                if total_sum > 0:
                    concentration = (top_20_sum / total_sum) * 100

                    if concentration > 70:
                        insights.append(
                            DataInsight(
                                type="distribution",
                                description=f"High concentration: top 20% accounts for {concentration:.1f}% of total {col}",
                                confidence=0.85,
                                supporting_data={
                                    "column": col,
                                    "concentration_pct": concentration,
                                    "top_20_count": top_20_count,
                                },
                            )
                        )
            except Exception as e:
                logger.debug(f"Distribution analysis failed for {col}: {str(e)}")

        return insights

    def _analyze_ranking(self, data: List[Dict]) -> List[DataInsight]:
        """Analyze ranking patterns (top performers, etc.)"""
        insights = []

        if len(data) < 3:
            return insights

        # Find numeric columns for ranking
        numeric_cols = self._find_numeric_columns(data)

        for col in numeric_cols:
            try:
                # Get top value
                values_with_rows = [
                    (row, row.get(col)) for row in data if row.get(col) is not None
                ]
                if not values_with_rows:
                    continue

                sorted_data = sorted(values_with_rows, key=lambda x: x[1], reverse=True)
                top_row, top_value = sorted_data[0]

                # Find identifier column (first string column)
                identifier = None
                for key, val in top_row.items():
                    if isinstance(val, str) and key.lower() not in ["date", "quarter"]:
                        identifier = f"{key}: {val}"
                        break

                if identifier:
                    insights.append(
                        DataInsight(
                            type="ranking",
                            description=f"{identifier} leads with {self._format_number(top_value)} {col}",
                            confidence=0.90,
                            supporting_data={
                                "column": col,
                                "top_value": top_value,
                                "identifier": identifier,
                            },
                        )
                    )
                    break  # Only one ranking insight

            except Exception as e:
                logger.debug(f"Ranking analysis failed for {col}: {str(e)}")

        return insights

    def _detect_anomalies(self, data: List[Dict]) -> List[DataInsight]:
        """Detect statistical anomalies (outliers)"""
        insights = []

        if len(data) < 10:
            return insights

        numeric_cols = self._find_numeric_columns(data)

        for col in numeric_cols:
            try:
                values = [row[col] for row in data if row.get(col) is not None]
                if len(values) < 10:
                    continue

                # Calculate mean and std dev
                mean_val = statistics.mean(values)
                std_dev = statistics.stdev(values)

                if std_dev == 0:
                    continue

                # Find outliers (> 2 standard deviations)
                outliers = [v for v in values if abs(v - mean_val) > 2 * std_dev]

                if outliers:
                    insights.append(
                        DataInsight(
                            type="anomaly",
                            description=f"Detected {len(outliers)} outlier(s) in {col}",
                            confidence=0.75,
                            supporting_data={
                                "column": col,
                                "outlier_count": len(outliers),
                                "mean": mean_val,
                                "std_dev": std_dev,
                            },
                        )
                    )

            except Exception as e:
                logger.debug(f"Anomaly detection failed for {col}: {str(e)}")

        return insights

    def _check_data_quality(self, data: List[Dict]) -> List[str]:
        """Check for data quality issues"""
        notes = []

        if not data:
            return notes

        # Check for NULL values
        for col in data[0].keys():
            null_count = sum(1 for row in data if row.get(col) is None)
            if null_count > 0:
                null_pct = (null_count / len(data)) * 100
                if null_pct > 10:
                    notes.append(
                        f"{col} has {null_pct:.1f}% NULL values ({null_count}/{len(data)} rows)"
                    )

        # Check for zero values
        numeric_cols = self._find_numeric_columns(data)
        for col in numeric_cols:
            zero_count = sum(1 for row in data if row.get(col) == 0)
            if zero_count > 0:
                zero_pct = (zero_count / len(data)) * 100
                if zero_pct > 20:
                    notes.append(f"{col} has {zero_pct:.1f}% zero values")

        return notes

    def _generate_recommendations(
        self, data: List[Dict], query: str, template_match: TemplateMatch
    ) -> List[str]:
        """Generate follow-up recommendations"""
        recommendations = []

        # Based on template type
        if "waterfall" in template_match.template_id.lower():
            recommendations.append(
                "Try comparing this across multiple quarters for trend analysis"
            )
            recommendations.append(
                "Consider breaking down by additional dimensions like channel or organization"
            )

        elif "ranking" in template_match.template_id.lower() or "top" in query.lower():
            recommendations.append(
                "Drill down into the top performer for detailed analysis"
            )
            recommendations.append("Compare against historical data to identify trends")

        elif "comparison" in template_match.template_id.lower():
            recommendations.append("Extend the comparison to include more entities")
            recommendations.append("Add time-based comparison to see trends")

        # Based on data characteristics
        if len(data) > 50:
            recommendations.append("Consider filtering results for focused analysis")

        return recommendations[:3]  # Limit to 3 recommendations

    def _find_numeric_columns(self, data: List[Dict]) -> List[str]:
        """Find columns with numeric values"""
        if not data:
            return []

        numeric_cols = []
        for col, value in data[0].items():
            if isinstance(value, (int, float)) and value is not None:
                numeric_cols.append(col)

        return numeric_cols

    def _format_number(self, value: float) -> str:
        """Format number for display"""
        if value >= 1_000_000_000:
            return f"${value / 1_000_000_000:.1f}B"
        elif value >= 1_000_000:
            return f"${value / 1_000_000:.1f}M"
        elif value >= 1_000:
            return f"${value / 1_000:.1f}K"
        else:
            return f"${value:.2f}"
