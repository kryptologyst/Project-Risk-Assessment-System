"""
Project Risk Assessment System

This module provides advanced risk assessment capabilities for project management,
including Monte Carlo simulation, scenario analysis, and risk optimization.

DISCLAIMER: This is an experimental research/educational tool. Do not use for
automated decision-making without human review and validation.
"""

import logging
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

logger = logging.getLogger(__name__)


@dataclass
class RiskFactor:
    """Represents a single risk factor in a project."""
    
    name: str
    probability: float  # 0-1 scale
    impact: float  # 0-1 scale (can be monetary or normalized)
    category: str
    mitigation_cost: Optional[float] = None
    mitigation_effectiveness: Optional[float] = None
    dependencies: Optional[List[str]] = None
    
    def __post_init__(self) -> None:
        """Validate risk factor parameters."""
        if not 0 <= self.probability <= 1:
            raise ValueError("Probability must be between 0 and 1")
        if not 0 <= self.impact <= 1:
            raise ValueError("Impact must be between 0 and 1")
        if self.mitigation_cost is not None and self.mitigation_cost < 0:
            raise ValueError("Mitigation cost cannot be negative")
        if self.mitigation_effectiveness is not None and not 0 <= self.mitigation_effectiveness <= 1:
            raise ValueError("Mitigation effectiveness must be between 0 and 1")


class RiskAssessmentEngine:
    """
    Advanced risk assessment engine with Monte Carlo simulation and optimization.
    
    This class provides comprehensive risk analysis capabilities including:
    - Basic risk scoring
    - Monte Carlo simulation for risk scenarios
    - Risk correlation analysis
    - Mitigation strategy optimization
    - Sensitivity analysis
    """
    
    def __init__(self, random_state: int = 42) -> None:
        """
        Initialize the risk assessment engine.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
        random.seed(random_state)
        
        self.risk_factors: List[RiskFactor] = []
        self.correlation_matrix: Optional[np.ndarray] = None
        self.scaler = StandardScaler()
        
    def add_risk_factor(self, risk: RiskFactor) -> None:
        """Add a risk factor to the assessment."""
        self.risk_factors.append(risk)
        logger.info(f"Added risk factor: {risk.name}")
        
    def add_risk_factors(self, risks: List[RiskFactor]) -> None:
        """Add multiple risk factors to the assessment."""
        for risk in risks:
            self.add_risk_factor(risk)
            
    def calculate_basic_risk_score(self) -> pd.DataFrame:
        """
        Calculate basic risk scores (probability × impact).
        
        Returns:
            DataFrame with risk factors and their scores
        """
        if not self.risk_factors:
            raise ValueError("No risk factors added to assessment")
            
        data = []
        for risk in self.risk_factors:
            risk_score = risk.probability * risk.impact
            data.append({
                'Risk': risk.name,
                'Category': risk.category,
                'Probability': risk.probability,
                'Impact': risk.impact,
                'Risk Score': risk_score,
                'Mitigation Cost': risk.mitigation_cost,
                'Mitigation Effectiveness': risk.mitigation_effectiveness
            })
            
        df = pd.DataFrame(data)
        df = df.sort_values('Risk Score', ascending=False)
        
        return df
        
    def monte_carlo_simulation(
        self, 
        n_simulations: int = 10000,
        correlation_strength: float = 0.3
    ) -> Dict[str, Any]:
        """
        Perform Monte Carlo simulation of project risks.
        
        Args:
            n_simulations: Number of simulation runs
            correlation_strength: Strength of correlations between risks
            
        Returns:
            Dictionary with simulation results
        """
        if not self.risk_factors:
            raise ValueError("No risk factors added to assessment")
            
        n_risks = len(self.risk_factors)
        
        # Generate correlated random variables
        if self.correlation_matrix is None:
            # Create a simple correlation matrix
            self.correlation_matrix = np.eye(n_risks)
            for i in range(n_risks):
                for j in range(i + 1, n_risks):
                    if (self.risk_factors[i].dependencies and 
                        self.risk_factors[j].name in self.risk_factors[i].dependencies):
                        self.correlation_matrix[i, j] = correlation_strength
                        self.correlation_matrix[j, i] = correlation_strength
                        
        # Generate multivariate normal samples
        mean = np.array([risk.probability for risk in self.risk_factors])
        samples = np.random.multivariate_normal(mean, self.correlation_matrix, n_simulations)
        
        # Clip probabilities to valid range
        samples = np.clip(samples, 0, 1)
        
        # Calculate total project risk for each simulation
        impacts = np.array([risk.impact for risk in self.risk_factors])
        total_risks = np.sum(samples * impacts, axis=1)
        
        # Calculate statistics
        results = {
            'total_risk_mean': np.mean(total_risks),
            'total_risk_std': np.std(total_risks),
            'total_risk_percentiles': {
                '5th': np.percentile(total_risks, 5),
                '25th': np.percentile(total_risks, 25),
                '50th': np.percentile(total_risks, 50),
                '75th': np.percentile(total_risks, 75),
                '95th': np.percentile(total_risks, 95)
            },
            'risk_factor_contributions': {},
            'simulation_data': {
                'total_risks': total_risks,
                'individual_risks': samples
            }
        }
        
        # Calculate individual risk contributions
        for i, risk in enumerate(self.risk_factors):
            risk_contributions = samples[:, i] * impacts[i]
            results['risk_factor_contributions'][risk.name] = {
                'mean_contribution': np.mean(risk_contributions),
                'std_contribution': np.std(risk_contributions),
                'max_contribution': np.max(risk_contributions)
            }
            
        return results
        
    def optimize_mitigation_strategy(
        self, 
        budget_constraint: float,
        optimization_method: str = 'greedy'
    ) -> Dict[str, Any]:
        """
        Optimize risk mitigation strategy given budget constraints.
        
        Args:
            budget_constraint: Maximum budget for mitigation
            optimization_method: Method to use ('greedy', 'linear_programming')
            
        Returns:
            Dictionary with optimization results
        """
        if not self.risk_factors:
            raise ValueError("No risk factors added to assessment")
            
        # Filter risks with mitigation options
        mitigatable_risks = [
            risk for risk in self.risk_factors 
            if risk.mitigation_cost is not None and risk.mitigation_effectiveness is not None
        ]
        
        if not mitigatable_risks:
            return {'message': 'No risks have mitigation options defined'}
            
        if optimization_method == 'greedy':
            return self._greedy_mitigation_optimization(mitigatable_risks, budget_constraint)
        elif optimization_method == 'linear_programming':
            return self._lp_mitigation_optimization(mitigatable_risks, budget_constraint)
        else:
            raise ValueError(f"Unknown optimization method: {optimization_method}")
            
    def _greedy_mitigation_optimization(
        self, 
        risks: List[RiskFactor], 
        budget: float
    ) -> Dict[str, Any]:
        """Greedy optimization for mitigation strategy."""
        # Calculate cost-effectiveness ratio (risk reduction per dollar)
        risk_reductions = []
        for risk in risks:
            risk_reduction = risk.probability * risk.impact * risk.mitigation_effectiveness
            cost_effectiveness = risk_reduction / risk.mitigation_cost
            risk_reductions.append({
                'risk': risk,
                'risk_reduction': risk_reduction,
                'cost_effectiveness': cost_effectiveness
            })
            
        # Sort by cost-effectiveness
        risk_reductions.sort(key=lambda x: x['cost_effectiveness'], reverse=True)
        
        # Select risks to mitigate
        selected_risks = []
        remaining_budget = budget
        total_risk_reduction = 0
        
        for item in risk_reductions:
            if item['risk'].mitigation_cost <= remaining_budget:
                selected_risks.append(item['risk'])
                remaining_budget -= item['risk'].mitigation_cost
                total_risk_reduction += item['risk_reduction']
                
        return {
            'selected_risks': [risk.name for risk in selected_risks],
            'total_cost': budget - remaining_budget,
            'total_risk_reduction': total_risk_reduction,
            'remaining_budget': remaining_budget,
            'cost_effectiveness': total_risk_reduction / (budget - remaining_budget) if (budget - remaining_budget) > 0 else 0
        }
        
    def _lp_mitigation_optimization(
        self, 
        risks: List[RiskFactor], 
        budget: float
    ) -> Dict[str, Any]:
        """Linear programming optimization for mitigation strategy."""
        try:
            import cvxpy as cp
        except ImportError:
            logger.warning("CVXPY not available, falling back to greedy optimization")
            return self._greedy_mitigation_optimization(risks, budget)
            
        n = len(risks)
        
        # Decision variables (binary: mitigate or not)
        x = cp.Variable(n, boolean=True)
        
        # Objective: maximize risk reduction
        risk_reductions = [
            risk.probability * risk.impact * risk.mitigation_effectiveness 
            for risk in risks
        ]
        objective = cp.Maximize(cp.sum(cp.multiply(risk_reductions, x)))
        
        # Constraint: budget limit
        costs = [risk.mitigation_cost for risk in risks]
        constraints = [cp.sum(cp.multiply(costs, x)) <= budget]
        
        # Solve
        problem = cp.Problem(objective, constraints)
        problem.solve()
        
        if problem.status == cp.OPTIMAL:
            selected_indices = [i for i in range(n) if x.value[i] > 0.5]
            selected_risks = [risks[i] for i in selected_indices]
            
            total_cost = sum(risks[i].mitigation_cost for i in selected_indices)
            total_risk_reduction = sum(risk_reductions[i] for i in selected_indices)
            
            return {
                'selected_risks': [risk.name for risk in selected_risks],
                'total_cost': total_cost,
                'total_risk_reduction': total_risk_reduction,
                'remaining_budget': budget - total_cost,
                'cost_effectiveness': total_risk_reduction / total_cost if total_cost > 0 else 0
            }
        else:
            return {'error': f'Optimization failed with status: {problem.status}'}
            
    def sensitivity_analysis(self) -> pd.DataFrame:
        """
        Perform sensitivity analysis on risk factors.
        
        Returns:
            DataFrame with sensitivity metrics
        """
        if not self.risk_factors:
            raise ValueError("No risk factors added to assessment")
            
        # Calculate partial derivatives (finite differences)
        base_score = sum(risk.probability * risk.impact for risk in self.risk_factors)
        
        sensitivity_data = []
        for i, risk in enumerate(self.risk_factors):
            # Vary probability
            delta = 0.01
            new_prob = min(1.0, risk.probability + delta)
            new_score_prob = base_score - (risk.probability * risk.impact) + (new_prob * risk.impact)
            sensitivity_prob = (new_score_prob - base_score) / delta
            
            # Vary impact
            new_impact = min(1.0, risk.impact + delta)
            new_score_impact = base_score - (risk.probability * risk.impact) + (risk.probability * new_impact)
            sensitivity_impact = (new_score_impact - base_score) / delta
            
            sensitivity_data.append({
                'Risk': risk.name,
                'Probability_Sensitivity': sensitivity_prob,
                'Impact_Sensitivity': sensitivity_impact,
                'Total_Sensitivity': abs(sensitivity_prob) + abs(sensitivity_impact)
            })
            
        df = pd.DataFrame(sensitivity_data)
        df = df.sort_values('Total_Sensitivity', ascending=False)
        
        return df
        
    def generate_risk_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive risk assessment report.
        
        Returns:
            Dictionary with complete risk analysis
        """
        if not self.risk_factors:
            raise ValueError("No risk factors added to assessment")
            
        # Basic risk scores
        basic_scores = self.calculate_basic_risk_score()
        
        # Monte Carlo simulation
        mc_results = self.monte_carlo_simulation()
        
        # Sensitivity analysis
        sensitivity = self.sensitivity_analysis()
        
        # Risk categories summary
        category_summary = basic_scores.groupby('Category').agg({
            'Risk Score': ['count', 'sum', 'mean', 'std']
        }).round(3)
        
        return {
            'basic_risk_scores': basic_scores,
            'monte_carlo_results': mc_results,
            'sensitivity_analysis': sensitivity,
            'category_summary': category_summary,
            'total_risks': len(self.risk_factors),
            'risk_categories': basic_scores['Category'].unique().tolist()
        }
