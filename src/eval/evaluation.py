"""
Evaluation metrics and performance assessment for project risk assessment models.

This module provides comprehensive evaluation capabilities including business KPIs,
model performance metrics, and risk assessment validation.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, mean_absolute_error, mean_squared_error,
    r2_score, mean_absolute_percentage_error
)

logger = logging.getLogger(__name__)


class RiskAssessmentEvaluator:
    """
    Comprehensive evaluator for project risk assessment models.
    
    Provides both technical ML metrics and business-relevant KPIs
    for risk assessment performance evaluation.
    """
    
    def __init__(self) -> None:
        """Initialize the evaluator."""
        self.results: Dict[str, Any] = {}
        
    def evaluate_risk_scoring(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        risk_threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Evaluate risk scoring performance.
        
        Args:
            y_true: True risk scores
            y_pred: Predicted risk scores
            risk_threshold: Threshold for binary risk classification
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Convert to binary classification
        y_true_binary = (y_true >= risk_threshold).astype(int)
        y_pred_binary = (y_pred >= risk_threshold).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y_true_binary, y_pred_binary),
            'precision': precision_score(y_true_binary, y_pred_binary, zero_division=0),
            'recall': recall_score(y_true_binary, y_pred_binary, zero_division=0),
            'f1_score': f1_score(y_true_binary, y_pred_binary, zero_division=0),
            'roc_auc': roc_auc_score(y_true_binary, y_pred) if len(np.unique(y_true_binary)) > 1 else 0.5,
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mape': mean_absolute_percentage_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred)
        }
        
        return metrics
        
    def evaluate_project_outcomes(
        self, 
        predictions: pd.DataFrame,
        actual_outcomes: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Evaluate project outcome predictions.
        
        Args:
            predictions: DataFrame with predictions
            actual_outcomes: DataFrame with actual outcomes
            
        Returns:
            Dictionary with evaluation results
        """
        # Merge predictions with actual outcomes
        merged = pd.merge(
            predictions, 
            actual_outcomes, 
            on='project_id', 
            suffixes=('_pred', '_actual')
        )
        
        results = {}
        
        # Success prediction evaluation
        if 'success_pred' in merged.columns and 'success_actual' in merged.columns:
            success_metrics = self.evaluate_risk_scoring(
                merged['success_actual'].values,
                merged['success_pred'].values
            )
            results['success_prediction'] = success_metrics
            
        # Delay prediction evaluation
        if 'delay_pred' in merged.columns and 'delay_actual' in merged.columns:
            delay_metrics = {
                'mae': mean_absolute_error(merged['delay_actual'], merged['delay_pred']),
                'mse': mean_squared_error(merged['delay_actual'], merged['delay_pred']),
                'rmse': np.sqrt(mean_squared_error(merged['delay_actual'], merged['delay_pred'])),
                'mape': mean_absolute_percentage_error(merged['delay_actual'], merged['delay_pred']),
                'r2': r2_score(merged['delay_actual'], merged['delay_pred'])
            }
            results['delay_prediction'] = delay_metrics
            
        # Cost overrun prediction evaluation
        if 'cost_overrun_pred' in merged.columns and 'cost_overrun_actual' in merged.columns:
            cost_metrics = {
                'mae': mean_absolute_error(merged['cost_overrun_actual'], merged['cost_overrun_pred']),
                'mse': mean_squared_error(merged['cost_overrun_actual'], merged['cost_overrun_pred']),
                'rmse': np.sqrt(mean_squared_error(merged['cost_overrun_actual'], merged['cost_overrun_pred'])),
                'mape': mean_absolute_percentage_error(merged['cost_overrun_actual'], merged['cost_overrun_pred']),
                'r2': r2_score(merged['cost_overrun_actual'], merged['cost_overrun_pred'])
            }
            results['cost_overrun_prediction'] = cost_metrics
            
        return results
        
    def calculate_business_kpis(
        self, 
        risk_assessments: List[Dict[str, Any]],
        actual_outcomes: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, float]:
        """
        Calculate business-relevant KPIs for risk assessment.
        
        Args:
            risk_assessments: List of risk assessment results
            actual_outcomes: Optional actual project outcomes
            
        Returns:
            Dictionary with business KPIs
        """
        kpis = {}
        
        # Risk identification metrics
        total_risks = sum(len(assessment.get('risks', [])) for assessment in risk_assessments)
        high_risk_count = sum(
            len([r for r in assessment.get('risks', []) if r.get('risk_score', 0) > 0.6])
            for assessment in risk_assessments
        )
        
        kpis['risk_identification_rate'] = high_risk_count / total_risks if total_risks > 0 else 0
        
        # Risk distribution metrics
        risk_scores = []
        for assessment in risk_assessments:
            for risk in assessment.get('risks', []):
                risk_scores.append(risk.get('risk_score', 0))
                
        if risk_scores:
            kpis['avg_risk_score'] = np.mean(risk_scores)
            kpis['risk_score_std'] = np.std(risk_scores)
            kpis['high_risk_percentage'] = sum(1 for score in risk_scores if score > 0.6) / len(risk_scores)
            
        # Mitigation effectiveness metrics
        mitigation_costs = []
        mitigation_effectiveness = []
        
        for assessment in risk_assessments:
            for risk in assessment.get('risks', []):
                if risk.get('mitigation_cost') is not None:
                    mitigation_costs.append(risk['mitigation_cost'])
                if risk.get('mitigation_effectiveness') is not None:
                    mitigation_effectiveness.append(risk['mitigation_effectiveness'])
                    
        if mitigation_costs:
            kpis['avg_mitigation_cost'] = np.mean(mitigation_costs)
            kpis['total_mitigation_budget'] = sum(mitigation_costs)
            
        if mitigation_effectiveness:
            kpis['avg_mitigation_effectiveness'] = np.mean(mitigation_effectiveness)
            
        # Outcome-based metrics (if actual outcomes provided)
        if actual_outcomes:
            kpis.update(self._calculate_outcome_kpis(risk_assessments, actual_outcomes))
            
        return kpis
        
    def _calculate_outcome_kpis(
        self, 
        assessments: List[Dict[str, Any]], 
        outcomes: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """Calculate outcome-based KPIs."""
        kpis = {}
        
        # Create mapping of project outcomes
        outcome_map = {outcome['project_id']: outcome for outcome in outcomes}
        
        # Calculate prediction accuracy metrics
        success_predictions = []
        success_actuals = []
        delay_predictions = []
        delay_actuals = []
        
        for assessment in assessments:
            project_id = assessment.get('project_id')
            if project_id in outcome_map:
                outcome = outcome_map[project_id]
                
                # Success prediction
                predicted_success = assessment.get('success_probability', 0.5)
                actual_success = outcome.get('project_success', False)
                success_predictions.append(predicted_success)
                success_actuals.append(1 if actual_success else 0)
                
                # Delay prediction
                predicted_delay = assessment.get('expected_delay_percentage', 0)
                actual_delay = outcome.get('delay_percentage', 0)
                delay_predictions.append(predicted_delay)
                delay_actuals.append(actual_delay)
                
        if success_predictions and success_actuals:
            kpis['success_prediction_accuracy'] = accuracy_score(
                success_actuals, 
                [1 if p > 0.5 else 0 for p in success_predictions]
            )
            
        if delay_predictions and delay_actuals:
            kpis['delay_prediction_mae'] = mean_absolute_error(delay_actuals, delay_predictions)
            kpis['delay_prediction_mape'] = mean_absolute_percentage_error(delay_actuals, delay_predictions)
            
        return kpis
        
    def evaluate_monte_carlo_simulation(
        self, 
        simulation_results: Dict[str, Any],
        actual_outcomes: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate Monte Carlo simulation performance.
        
        Args:
            simulation_results: Results from Monte Carlo simulation
            actual_outcomes: Optional actual project outcomes
            
        Returns:
            Dictionary with simulation evaluation metrics
        """
        evaluation = {}
        
        # Simulation quality metrics
        total_risks = simulation_results.get('simulation_data', {}).get('total_risks', [])
        
        if total_risks:
            evaluation['simulation_statistics'] = {
                'mean_total_risk': np.mean(total_risks),
                'std_total_risk': np.std(total_risks),
                'risk_range': np.max(total_risks) - np.min(total_risks),
                'confidence_interval_95': np.percentile(total_risks, [2.5, 97.5]).tolist()
            }
            
        # Risk factor contribution analysis
        contributions = simulation_results.get('risk_factor_contributions', {})
        if contributions:
            contribution_values = [contrib['mean_contribution'] for contrib in contributions.values()]
            evaluation['risk_concentration'] = {
                'max_contribution': max(contribution_values),
                'min_contribution': min(contribution_values),
                'contribution_std': np.std(contribution_values),
                'top_risk_factor': max(contributions.keys(), key=lambda k: contributions[k]['mean_contribution'])
            }
            
        # Validation against actual outcomes (if available)
        if actual_outcomes:
            evaluation['validation'] = self._validate_simulation_accuracy(
                simulation_results, actual_outcomes
            )
            
        return evaluation
        
    def _validate_simulation_accuracy(
        self, 
        simulation_results: Dict[str, Any], 
        actual_outcomes: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """Validate simulation accuracy against actual outcomes."""
        validation = {}
        
        # Compare predicted vs actual risk levels
        predicted_risks = simulation_results.get('total_risk_mean', 0)
        actual_risk_scores = []
        
        for outcome in actual_outcomes:
            # Calculate actual risk score from outcomes
            success = outcome.get('project_success', True)
            delay = outcome.get('delay_percentage', 0)
            cost_overrun = outcome.get('cost_overrun_percentage', 0)
            
            # Simple risk score calculation
            actual_risk = (1 - success) * 0.5 + delay * 0.3 + cost_overrun * 0.2
            actual_risk_scores.append(actual_risk)
            
        if actual_risk_scores:
            validation['prediction_error'] = abs(predicted_risks - np.mean(actual_risk_scores))
            validation['correlation'] = np.corrcoef([predicted_risks] * len(actual_risk_scores), actual_risk_scores)[0, 1]
            
        return validation
        
    def generate_evaluation_report(
        self, 
        model_results: Dict[str, Any],
        actual_outcomes: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Args:
            model_results: Results from risk assessment models
            actual_outcomes: Optional actual project outcomes
            
        Returns:
            Comprehensive evaluation report
        """
        report = {
            'evaluation_timestamp': pd.Timestamp.now().isoformat(),
            'model_performance': {},
            'business_kpis': {},
            'simulation_evaluation': {},
            'recommendations': []
        }
        
        # Evaluate model performance
        if 'predictions' in model_results:
            report['model_performance'] = self.evaluate_project_outcomes(
                model_results['predictions'],
                pd.DataFrame(actual_outcomes) if actual_outcomes else pd.DataFrame()
            )
            
        # Calculate business KPIs
        if 'risk_assessments' in model_results:
            report['business_kpis'] = self.calculate_business_kpis(
                model_results['risk_assessments'],
                actual_outcomes
            )
            
        # Evaluate Monte Carlo simulation
        if 'monte_carlo_results' in model_results:
            report['simulation_evaluation'] = self.evaluate_monte_carlo_simulation(
                model_results['monte_carlo_results'],
                actual_outcomes
            )
            
        # Generate recommendations
        report['recommendations'] = self._generate_recommendations(report)
        
        return report
        
    def _generate_recommendations(self, report: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on evaluation results."""
        recommendations = []
        
        # Model performance recommendations
        model_perf = report.get('model_performance', {})
        if 'success_prediction' in model_perf:
            f1 = model_perf['success_prediction'].get('f1_score', 0)
            if f1 < 0.7:
                recommendations.append("Improve success prediction model - F1 score below 0.7")
                
        if 'delay_prediction' in model_perf:
            mape = model_perf['delay_prediction'].get('mape', 100)
            if mape > 20:
                recommendations.append("Improve delay prediction accuracy - MAPE above 20%")
                
        # Business KPI recommendations
        business_kpis = report.get('business_kpis', {})
        high_risk_pct = business_kpis.get('high_risk_percentage', 0)
        if high_risk_pct > 0.3:
            recommendations.append("High percentage of high-risk projects - consider risk mitigation strategies")
            
        avg_mitigation_cost = business_kpis.get('avg_mitigation_cost', 0)
        if avg_mitigation_cost > 100000:
            recommendations.append("High average mitigation costs - optimize risk mitigation strategies")
            
        return recommendations


def create_leaderboard(
    model_results: Dict[str, Dict[str, Any]],
    metric_weights: Optional[Dict[str, float]] = None
) -> pd.DataFrame:
    """
    Create a model performance leaderboard.
    
    Args:
        model_results: Dictionary with model names and their results
        metric_weights: Optional weights for different metrics
        
    Returns:
        DataFrame with model rankings
    """
    if metric_weights is None:
        metric_weights = {
            'f1_score': 0.3,
            'roc_auc': 0.2,
            'mae': -0.2,  # Negative weight for error metrics
            'mape': -0.2,
            'r2': 0.1
        }
        
    leaderboard_data = []
    
    for model_name, results in model_results.items():
        score = 0
        metrics = {}
        
        # Extract metrics from results
        if 'success_prediction' in results:
            success_metrics = results['success_prediction']
            metrics.update({
                f'success_{k}': v for k, v in success_metrics.items()
            })
            
        if 'delay_prediction' in results:
            delay_metrics = results['delay_prediction']
            metrics.update({
                f'delay_{k}': v for k, v in delay_metrics.items()
            })
            
        # Calculate weighted score
        for metric, weight in metric_weights.items():
            if metric in metrics:
                score += metrics[metric] * weight
                
        leaderboard_data.append({
            'model': model_name,
            'score': score,
            **metrics
        })
        
    df = pd.DataFrame(leaderboard_data)
    df = df.sort_values('score', ascending=False)
    df['rank'] = range(1, len(df) + 1)
    
    return df
