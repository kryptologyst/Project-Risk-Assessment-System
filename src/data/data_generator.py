"""
Data generation and management for project risk assessment.

This module provides utilities for generating synthetic project risk datasets
and managing real project data with proper anonymization.
"""

import logging
import random
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from faker import Faker

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

logger = logging.getLogger(__name__)

# Initialize Faker for generating realistic data
fake = Faker()
Faker.seed(42)


class ProjectRiskDataGenerator:
    """
    Generator for synthetic project risk assessment data.
    
    Creates realistic project scenarios with various risk factors,
    dependencies, and mitigation options for testing and demonstration.
    """
    
    def __init__(self, random_state: int = 42) -> None:
        """
        Initialize the data generator.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
        random.seed(random_state)
        Faker.seed(random_state)
        
        # Define risk categories and their characteristics
        self.risk_categories = {
            'Technical': {
                'base_probability': 0.3,
                'base_impact': 0.4,
                'mitigation_cost_range': (5000, 50000),
                'mitigation_effectiveness_range': (0.3, 0.8)
            },
            'Resource': {
                'base_probability': 0.4,
                'base_impact': 0.5,
                'mitigation_cost_range': (10000, 100000),
                'mitigation_effectiveness_range': (0.4, 0.9)
            },
            'Schedule': {
                'base_probability': 0.5,
                'base_impact': 0.3,
                'mitigation_cost_range': (2000, 30000),
                'mitigation_effectiveness_range': (0.2, 0.7)
            },
            'Budget': {
                'base_probability': 0.2,
                'base_impact': 0.6,
                'mitigation_cost_range': (5000, 75000),
                'mitigation_effectiveness_range': (0.3, 0.8)
            },
            'External': {
                'base_probability': 0.1,
                'base_impact': 0.7,
                'mitigation_cost_range': (10000, 200000),
                'mitigation_effectiveness_range': (0.1, 0.5)
            },
            'Quality': {
                'base_probability': 0.3,
                'base_impact': 0.4,
                'mitigation_cost_range': (3000, 40000),
                'mitigation_effectiveness_range': (0.4, 0.8)
            }
        }
        
        # Define specific risk types for each category
        self.risk_types = {
            'Technical': [
                'Technology Failure', 'Integration Issues', 'Performance Problems',
                'Security Vulnerabilities', 'Scalability Issues', 'Compatibility Problems'
            ],
            'Resource': [
                'Key Personnel Unavailability', 'Skill Shortage', 'Equipment Failure',
                'Vendor Delays', 'Resource Overallocation', 'Training Requirements'
            ],
            'Schedule': [
                'Scope Creep', 'Delayed Dependencies', 'Testing Delays',
                'Approval Delays', 'Change Requests', 'Milestone Delays'
            ],
            'Budget': [
                'Cost Overrun', 'Currency Fluctuation', 'Inflation Impact',
                'Unexpected Expenses', 'Budget Cuts', 'Payment Delays'
            ],
            'External': [
                'Regulatory Changes', 'Market Conditions', 'Natural Disasters',
                'Political Instability', 'Economic Downturn', 'Competitor Actions'
            ],
            'Quality': [
                'Defect Rate Increase', 'Customer Satisfaction Issues',
                'Compliance Violations', 'Performance Degradation',
                'Usability Problems', 'Reliability Issues'
            ]
        }
        
    def generate_project_risks(
        self, 
        n_risks: int = 20,
        project_complexity: str = 'medium'
    ) -> List[Dict[str, Any]]:
        """
        Generate a set of project risks.
        
        Args:
            n_risks: Number of risks to generate
            project_complexity: 'low', 'medium', or 'high'
            
        Returns:
            List of risk dictionaries
        """
        complexity_multipliers = {
            'low': {'prob': 0.7, 'impact': 0.6, 'cost': 0.5},
            'medium': {'prob': 1.0, 'impact': 1.0, 'cost': 1.0},
            'high': {'prob': 1.3, 'impact': 1.4, 'cost': 1.5}
        }
        
        multiplier = complexity_multipliers[project_complexity]
        
        risks = []
        categories = list(self.risk_categories.keys())
        
        for _ in range(n_risks):
            # Select random category
            category = np.random.choice(categories)
            risk_type = np.random.choice(self.risk_types[category])
            
            # Get category characteristics
            cat_config = self.risk_categories[category]
            
            # Generate risk parameters with some randomness
            base_prob = cat_config['base_probability'] * multiplier['prob']
            base_impact = cat_config['base_impact'] * multiplier['impact']
            
            # Add some variation
            probability = np.clip(
                base_prob + np.random.normal(0, 0.1), 0, 1
            )
            impact = np.clip(
                base_impact + np.random.normal(0, 0.1), 0, 1
            )
            
            # Generate mitigation options (70% chance)
            mitigation_cost = None
            mitigation_effectiveness = None
            
            if np.random.random() < 0.7:
                cost_range = cat_config['mitigation_cost_range']
                mitigation_cost = np.random.uniform(
                    cost_range[0] * multiplier['cost'],
                    cost_range[1] * multiplier['cost']
                )
                
                eff_range = cat_config['mitigation_effectiveness_range']
                mitigation_effectiveness = np.random.uniform(eff_range[0], eff_range[1])
            
            # Generate dependencies (30% chance)
            dependencies = None
            if np.random.random() < 0.3 and len(risks) > 0:
                n_deps = np.random.randint(1, min(3, len(risks) + 1))
                dep_indices = np.random.choice(len(risks), n_deps, replace=False)
                dependencies = [risks[i]['name'] for i in dep_indices]
            
            risk = {
                'name': f"{risk_type} - {fake.word().title()}",
                'category': category,
                'probability': round(probability, 3),
                'impact': round(impact, 3),
                'mitigation_cost': round(mitigation_cost, 2) if mitigation_cost else None,
                'mitigation_effectiveness': round(mitigation_effectiveness, 3) if mitigation_effectiveness else None,
                'dependencies': dependencies,
                'description': self._generate_risk_description(risk_type, category)
            }
            
            risks.append(risk)
            
        return risks
        
    def _generate_risk_description(self, risk_type: str, category: str) -> str:
        """Generate a realistic risk description."""
        descriptions = {
            'Technical': f"Potential {risk_type.lower()} that could impact system performance or functionality.",
            'Resource': f"Risk of {risk_type.lower()} affecting project resource availability or allocation.",
            'Schedule': f"Potential {risk_type.lower()} that may cause project timeline delays.",
            'Budget': f"Risk of {risk_type.lower()} impacting project financial performance.",
            'External': f"External factor of {risk_type.lower()} beyond project control.",
            'Quality': f"Potential {risk_type.lower()} affecting deliverable quality standards."
        }
        
        return descriptions.get(category, f"Risk related to {risk_type.lower()}.")
        
    def generate_project_scenarios(
        self, 
        n_projects: int = 10,
        scenario_types: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate multiple project scenarios with different characteristics.
        
        Args:
            n_projects: Number of projects to generate
            scenario_types: List of scenario types to include
            
        Returns:
            List of project scenario dictionaries
        """
        if scenario_types is None:
            scenario_types = ['software', 'construction', 'manufacturing', 'research']
            
        projects = []
        
        for i in range(n_projects):
            scenario_type = np.random.choice(scenario_types)
            complexity = np.random.choice(['low', 'medium', 'high'], p=[0.3, 0.5, 0.2])
            
            # Generate project-specific risks
            n_risks = np.random.randint(8, 25)
            risks = self.generate_project_risks(n_risks, complexity)
            
            # Calculate project metrics
            total_risk_score = sum(risk['probability'] * risk['impact'] for risk in risks)
            avg_probability = np.mean([risk['probability'] for risk in risks])
            avg_impact = np.mean([risk['impact'] for risk in risks])
            
            # Generate project metadata
            project = {
                'project_id': f"PROJ_{i+1:03d}",
                'name': f"{scenario_type.title()} Project - {fake.company()}",
                'scenario_type': scenario_type,
                'complexity': complexity,
                'start_date': fake.date_between(start_date='-1y', end_date='today'),
                'expected_duration_days': np.random.randint(30, 365),
                'budget': np.random.randint(100000, 5000000),
                'team_size': np.random.randint(5, 50),
                'risks': risks,
                'total_risk_score': round(total_risk_score, 3),
                'avg_probability': round(avg_probability, 3),
                'avg_impact': round(avg_impact, 3),
                'risk_categories': list(set(risk['category'] for risk in risks))
            }
            
            projects.append(project)
            
        return projects
        
    def generate_historical_data(
        self, 
        n_projects: int = 100,
        time_range_months: int = 24
    ) -> pd.DataFrame:
        """
        Generate historical project risk data for model training.
        
        Args:
            n_projects: Number of historical projects
            time_range_months: Time range for historical data
            
        Returns:
            DataFrame with historical project risk outcomes
        """
        historical_data = []
        
        for i in range(n_projects):
            # Generate project characteristics
            complexity = np.random.choice(['low', 'medium', 'high'], p=[0.4, 0.4, 0.2])
            project_type = np.random.choice(['software', 'construction', 'manufacturing', 'research'])
            
            # Generate risks
            n_risks = np.random.randint(5, 20)
            risks = self.generate_project_risks(n_risks, complexity)
            
            # Simulate project outcomes
            total_risk_score = sum(risk['probability'] * risk['impact'] for risk in risks)
            
            # Project success probability based on risk score
            success_prob = max(0.1, 1 - total_risk_score * 0.8)
            project_success = np.random.random() < success_prob
            
            # Calculate actual outcomes
            if project_success:
                delay_percentage = np.random.exponential(total_risk_score * 0.2)
                cost_overrun = np.random.exponential(total_risk_score * 0.15)
            else:
                delay_percentage = np.random.exponential(total_risk_score * 0.5)
                cost_overrun = np.random.exponential(total_risk_score * 0.4)
                
            # Generate timestamps
            start_date = fake.date_between(
                start_date=f'-{time_range_months}m', 
                end_date=f'-{time_range_months//2}m'
            )
            duration_days = np.random.randint(30, 365)
            end_date = start_date + timedelta(days=duration_days)
            
            historical_data.append({
                'project_id': f"HIST_{i+1:04d}",
                'project_type': project_type,
                'complexity': complexity,
                'start_date': start_date,
                'end_date': end_date,
                'duration_days': duration_days,
                'team_size': np.random.randint(3, 30),
                'budget': np.random.randint(50000, 2000000),
                'total_risk_score': round(total_risk_score, 3),
                'n_risks': n_risks,
                'project_success': project_success,
                'delay_percentage': round(delay_percentage, 3),
                'cost_overrun_percentage': round(cost_overrun, 3),
                'quality_score': round(np.random.uniform(0.6, 1.0) if project_success else np.random.uniform(0.3, 0.7), 3)
            })
            
        return pd.DataFrame(historical_data)
        
    def save_synthetic_data(
        self, 
        output_dir: str = "data/",
        n_projects: int = 50,
        n_historical: int = 200
    ) -> Dict[str, str]:
        """
        Generate and save synthetic datasets.
        
        Args:
            output_dir: Directory to save data files
            n_projects: Number of current projects to generate
            n_historical: Number of historical projects to generate
            
        Returns:
            Dictionary with file paths
        """
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate current projects
        current_projects = self.generate_project_scenarios(n_projects)
        
        # Generate historical data
        historical_data = self.generate_historical_data(n_historical)
        
        # Save current projects
        current_file = os.path.join(output_dir, "current_projects.json")
        import json
        with open(current_file, 'w') as f:
            json.dump(current_projects, f, indent=2, default=str)
            
        # Save historical data
        historical_file = os.path.join(output_dir, "historical_projects.csv")
        historical_data.to_csv(historical_file, index=False)
        
        logger.info(f"Generated {n_projects} current projects and {n_historical} historical projects")
        
        return {
            'current_projects': current_file,
            'historical_projects': historical_file
        }


def load_project_data(file_path: str) -> List[Dict[str, Any]]:
    """
    Load project data from JSON file.
    
    Args:
        file_path: Path to JSON file
        
    Returns:
        List of project dictionaries
    """
    import json
    
    with open(file_path, 'r') as f:
        data = json.load(f)
        
    return data


def anonymize_project_data(projects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Anonymize project data by removing or hashing sensitive information.
    
    Args:
        projects: List of project dictionaries
        
    Returns:
        Anonymized project data
    """
    import hashlib
    
    anonymized = []
    
    for project in projects:
        anonymized_project = project.copy()
        
        # Hash project names and IDs
        if 'name' in anonymized_project:
            anonymized_project['name'] = hashlib.sha256(
                project['name'].encode()
            ).hexdigest()[:8]
            
        if 'project_id' in anonymized_project:
            anonymized_project['project_id'] = hashlib.sha256(
                project['project_id'].encode()
            ).hexdigest()[:8]
            
        # Remove or anonymize dates
        if 'start_date' in anonymized_project:
            anonymized_project['start_date'] = 'YYYY-MM-DD'
            
        anonymized.append(anonymized_project)
        
    return anonymized
