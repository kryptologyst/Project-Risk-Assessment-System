"""
Test suite for Project Risk Assessment System.

This module contains comprehensive tests for all components of the
risk assessment system including unit tests and integration tests.
"""

import logging
import unittest
from unittest.mock import Mock, patch
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

# Import modules to test
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.risk_assessment import RiskAssessmentEngine, RiskFactor
from data.data_generator import ProjectRiskDataGenerator
from eval.evaluation import RiskAssessmentEvaluator
from viz.visualization import RiskVisualizer

logger = logging.getLogger(__name__)


class TestRiskFactor(unittest.TestCase):
    """Test cases for RiskFactor class."""
    
    def setUp(self) -> None:
        """Set up test fixtures."""
        self.valid_risk = RiskFactor(
            name="Test Risk",
            probability=0.5,
            impact=0.7,
            category="Technical"
        )
    
    def test_valid_risk_creation(self) -> None:
        """Test creating a valid risk factor."""
        self.assertEqual(self.valid_risk.name, "Test Risk")
        self.assertEqual(self.valid_risk.probability, 0.5)
        self.assertEqual(self.valid_risk.impact, 0.7)
        self.assertEqual(self.valid_risk.category, "Technical")
    
    def test_invalid_probability(self) -> None:
        """Test invalid probability values."""
        with self.assertRaises(ValueError):
            RiskFactor(
                name="Test Risk",
                probability=1.5,  # Invalid: > 1
                impact=0.7,
                category="Technical"
            )
        
        with self.assertRaises(ValueError):
            RiskFactor(
                name="Test Risk",
                probability=-0.1,  # Invalid: < 0
                impact=0.7,
                category="Technical"
            )
    
    def test_invalid_impact(self) -> None:
        """Test invalid impact values."""
        with self.assertRaises(ValueError):
            RiskFactor(
                name="Test Risk",
                probability=0.5,
                impact=1.2,  # Invalid: > 1
                category="Technical"
            )
    
    def test_mitigation_parameters(self) -> None:
        """Test mitigation parameters."""
        risk_with_mitigation = RiskFactor(
            name="Test Risk",
            probability=0.5,
            impact=0.7,
            category="Technical",
            mitigation_cost=10000,
            mitigation_effectiveness=0.8
        )
        
        self.assertEqual(risk_with_mitigation.mitigation_cost, 10000)
        self.assertEqual(risk_with_mitigation.mitigation_effectiveness, 0.8)


class TestRiskAssessmentEngine(unittest.TestCase):
    """Test cases for RiskAssessmentEngine class."""
    
    def setUp(self) -> None:
        """Set up test fixtures."""
        self.engine = RiskAssessmentEngine(random_state=42)
        
        # Create test risks
        self.test_risks = [
            RiskFactor("Risk 1", 0.3, 0.5, "Technical"),
            RiskFactor("Risk 2", 0.7, 0.4, "Resource"),
            RiskFactor("Risk 3", 0.5, 0.8, "Schedule"),
            RiskFactor("Risk 4", 0.2, 0.6, "Budget", 5000, 0.7),
            RiskFactor("Risk 5", 0.8, 0.3, "External", 10000, 0.5)
        ]
        
        for risk in self.test_risks:
            self.engine.add_risk_factor(risk)
    
    def test_add_risk_factors(self) -> None:
        """Test adding risk factors."""
        self.assertEqual(len(self.engine.risk_factors), 5)
        
        # Test adding multiple risks at once
        new_engine = RiskAssessmentEngine()
        new_engine.add_risk_factors(self.test_risks)
        self.assertEqual(len(new_engine.risk_factors), 5)
    
    def test_calculate_basic_risk_score(self) -> None:
        """Test basic risk score calculation."""
        scores_df = self.engine.calculate_basic_risk_score()
        
        self.assertIsInstance(scores_df, pd.DataFrame)
        self.assertEqual(len(scores_df), 5)
        self.assertIn('Risk Score', scores_df.columns)
        
        # Check that scores are calculated correctly
        expected_scores = [0.15, 0.28, 0.40, 0.12, 0.24]  # probability * impact
        actual_scores = scores_df['Risk Score'].tolist()
        
        for expected, actual in zip(expected_scores, actual_scores):
            self.assertAlmostEqual(expected, actual, places=2)
    
    def test_monte_carlo_simulation(self) -> None:
        """Test Monte Carlo simulation."""
        results = self.engine.monte_carlo_simulation(n_simulations=1000)
        
        self.assertIn('total_risk_mean', results)
        self.assertIn('total_risk_std', results)
        self.assertIn('total_risk_percentiles', results)
        self.assertIn('risk_factor_contributions', results)
        self.assertIn('simulation_data', results)
        
        # Check that mean is reasonable
        self.assertGreater(results['total_risk_mean'], 0)
        self.assertLess(results['total_risk_mean'], 5)  # Should be less than sum of all risks
    
    def test_optimize_mitigation_strategy(self) -> None:
        """Test mitigation strategy optimization."""
        # Test greedy optimization
        results = self.engine.optimize_mitigation_strategy(
            budget_constraint=15000,
            optimization_method='greedy'
        )
        
        self.assertIn('selected_risks', results)
        self.assertIn('total_cost', results)
        self.assertIn('total_risk_reduction', results)
        
        # Check that budget constraint is respected
        self.assertLessEqual(results['total_cost'], 15000)
    
    def test_sensitivity_analysis(self) -> None:
        """Test sensitivity analysis."""
        sensitivity_df = self.engine.sensitivity_analysis()
        
        self.assertIsInstance(sensitivity_df, pd.DataFrame)
        self.assertEqual(len(sensitivity_df), 5)
        self.assertIn('Probability_Sensitivity', sensitivity_df.columns)
        self.assertIn('Impact_Sensitivity', sensitivity_df.columns)
        self.assertIn('Total_Sensitivity', sensitivity_df.columns)
    
    def test_generate_risk_report(self) -> None:
        """Test comprehensive risk report generation."""
        report = self.engine.generate_risk_report()
        
        self.assertIn('basic_risk_scores', report)
        self.assertIn('monte_carlo_results', report)
        self.assertIn('sensitivity_analysis', report)
        self.assertIn('category_summary', report)
        self.assertIn('total_risks', report)
        self.assertIn('risk_categories', report)


class TestProjectRiskDataGenerator(unittest.TestCase):
    """Test cases for ProjectRiskDataGenerator class."""
    
    def setUp(self) -> None:
        """Set up test fixtures."""
        self.generator = ProjectRiskDataGenerator(random_state=42)
    
    def test_generate_project_risks(self) -> None:
        """Test project risk generation."""
        risks = self.generator.generate_project_risks(n_risks=10, project_complexity='medium')
        
        self.assertEqual(len(risks), 10)
        
        for risk in risks:
            self.assertIn('name', risk)
            self.assertIn('category', risk)
            self.assertIn('probability', risk)
            self.assertIn('impact', risk)
            
            # Check value ranges
            self.assertGreaterEqual(risk['probability'], 0)
            self.assertLessEqual(risk['probability'], 1)
            self.assertGreaterEqual(risk['impact'], 0)
            self.assertLessEqual(risk['impact'], 1)
    
    def test_generate_project_scenarios(self) -> None:
        """Test project scenario generation."""
        scenarios = self.generator.generate_project_scenarios(n_projects=5)
        
        self.assertEqual(len(scenarios), 5)
        
        for scenario in scenarios:
            self.assertIn('project_id', scenario)
            self.assertIn('name', scenario)
            self.assertIn('scenario_type', scenario)
            self.assertIn('complexity', scenario)
            self.assertIn('risks', scenario)
            
            # Check that risks are included
            self.assertGreater(len(scenario['risks']), 0)
    
    def test_generate_historical_data(self) -> None:
        """Test historical data generation."""
        historical_df = self.generator.generate_historical_data(n_projects=50)
        
        self.assertIsInstance(historical_df, pd.DataFrame)
        self.assertEqual(len(historical_df), 50)
        
        required_columns = [
            'project_id', 'project_type', 'complexity', 'start_date',
            'end_date', 'duration_days', 'team_size', 'budget',
            'total_risk_score', 'n_risks', 'project_success',
            'delay_percentage', 'cost_overrun_percentage', 'quality_score'
        ]
        
        for col in required_columns:
            self.assertIn(col, historical_df.columns)


class TestRiskAssessmentEvaluator(unittest.TestCase):
    """Test cases for RiskAssessmentEvaluator class."""
    
    def setUp(self) -> None:
        """Set up test fixtures."""
        self.evaluator = RiskAssessmentEvaluator()
        
        # Create test data
        self.y_true = np.array([0.2, 0.8, 0.3, 0.9, 0.1])
        self.y_pred = np.array([0.3, 0.7, 0.4, 0.8, 0.2])
    
    def test_evaluate_risk_scoring(self) -> None:
        """Test risk scoring evaluation."""
        metrics = self.evaluator.evaluate_risk_scoring(self.y_true, self.y_pred)
        
        required_metrics = [
            'accuracy', 'precision', 'recall', 'f1_score',
            'roc_auc', 'mae', 'mse', 'rmse', 'mape', 'r2'
        ]
        
        for metric in required_metrics:
            self.assertIn(metric, metrics)
            self.assertIsInstance(metrics[metric], (int, float))
    
    def test_calculate_business_kpis(self) -> None:
        """Test business KPI calculation."""
        risk_assessments = [
            {
                'risks': [
                    {'risk_score': 0.3},
                    {'risk_score': 0.7},
                    {'risk_score': 0.5}
                ]
            },
            {
                'risks': [
                    {'risk_score': 0.2},
                    {'risk_score': 0.8}
                ]
            }
        ]
        
        kpis = self.evaluator.calculate_business_kpis(risk_assessments)
        
        self.assertIn('risk_identification_rate', kpis)
        self.assertIn('avg_risk_score', kpis)
        self.assertIn('high_risk_percentage', kpis)
    
    def test_evaluate_monte_carlo_simulation(self) -> None:
        """Test Monte Carlo simulation evaluation."""
        simulation_results = {
            'simulation_data': {
                'total_risks': np.random.normal(1.0, 0.2, 1000)
            },
            'risk_factor_contributions': {
                'Risk 1': {'mean_contribution': 0.3},
                'Risk 2': {'mean_contribution': 0.5},
                'Risk 3': {'mean_contribution': 0.2}
            }
        }
        
        evaluation = self.evaluator.evaluate_monte_carlo_simulation(simulation_results)
        
        self.assertIn('simulation_statistics', evaluation)
        self.assertIn('risk_concentration', evaluation)


class TestRiskVisualizer(unittest.TestCase):
    """Test cases for RiskVisualizer class."""
    
    def setUp(self) -> None:
        """Set up test fixtures."""
        self.visualizer = RiskVisualizer()
        
        # Create test data
        self.risk_data = pd.DataFrame({
            'Risk': ['Risk 1', 'Risk 2', 'Risk 3'],
            'Category': ['Technical', 'Resource', 'Schedule'],
            'Probability': [0.3, 0.7, 0.5],
            'Impact': [0.5, 0.4, 0.8],
            'Risk Score': [0.15, 0.28, 0.40],
            'Mitigation Cost': [5000, 10000, None],
            'Mitigation Effectiveness': [0.7, 0.8, None]
        })
    
    def test_plot_risk_matrix(self) -> None:
        """Test risk matrix plotting."""
        fig = self.visualizer.plot_risk_matrix(self.risk_data)
        
        self.assertIsNotNone(fig)
        # Additional assertions could be added to check plot properties
    
    def test_plot_risk_distribution(self) -> None:
        """Test risk distribution plotting."""
        fig = self.visualizer.plot_risk_distribution(self.risk_data)
        
        self.assertIsNotNone(fig)
    
    def test_create_interactive_dashboard(self) -> None:
        """Test interactive dashboard creation."""
        simulation_results = {
            'simulation_data': {
                'total_risks': np.random.normal(1.0, 0.2, 1000)
            },
            'risk_factor_contributions': {
                'Risk 1': {'mean_contribution': 0.3},
                'Risk 2': {'mean_contribution': 0.5}
            }
        }
        
        optimization_results = {
            'selected_risks': ['Risk 1'],
            'total_cost': 5000
        }
        
        fig = self.visualizer.create_interactive_dashboard(
            self.risk_data, simulation_results, optimization_results
        )
        
        self.assertIsNotNone(fig)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    def test_end_to_end_workflow(self) -> None:
        """Test complete end-to-end workflow."""
        # Generate data
        generator = ProjectRiskDataGenerator(random_state=42)
        risks_data = generator.generate_project_risks(n_risks=10)
        
        # Create risk assessment engine
        engine = RiskAssessmentEngine(random_state=42)
        
        # Add risks
        for risk_data in risks_data:
            risk_factor = RiskFactor(
                name=risk_data['name'],
                probability=risk_data['probability'],
                impact=risk_data['impact'],
                category=risk_data['category'],
                mitigation_cost=risk_data['mitigation_cost'],
                mitigation_effectiveness=risk_data['mitigation_effectiveness']
            )
            engine.add_risk_factor(risk_factor)
        
        # Run assessment
        basic_scores = engine.calculate_basic_risk_score()
        mc_results = engine.monte_carlo_simulation(n_simulations=1000)
        sensitivity = engine.sensitivity_analysis()
        optimization = engine.optimize_mitigation_strategy(budget_constraint=50000)
        
        # Evaluate results
        evaluator = RiskAssessmentEvaluator()
        kpis = evaluator.calculate_business_kpis([{'risks': risks_data}])
        
        # Create visualizations
        visualizer = RiskVisualizer()
        fig = visualizer.plot_risk_matrix(basic_scores)
        
        # Assertions
        self.assertIsInstance(basic_scores, pd.DataFrame)
        self.assertIsInstance(mc_results, dict)
        self.assertIsInstance(sensitivity, pd.DataFrame)
        self.assertIsInstance(optimization, dict)
        self.assertIsInstance(kpis, dict)
        self.assertIsNotNone(fig)


if __name__ == '__main__':
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Run tests
    unittest.main(verbosity=2)
