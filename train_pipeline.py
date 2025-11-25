import pandas as pd
import numpy as np
import joblib
import os
import logging
from src.causal.estimators import CausalEstimator
from src.policy.optimizer import PolicyOptimizer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_synthetic_data(n=1000):
    """Generate synthetic data emulating the harmonized dataset."""
    logger.info("Generating synthetic clinical data...")
    np.random.seed(42)
    
    data = pd.DataFrame({
        'age': np.random.normal(70, 8, n),
        'sex': np.random.binomial(1, 0.5, n),
        'bmi': np.random.normal(27, 5, n),
        'education': np.random.randint(8, 20, n),
        'apoe_e4_carrier': np.random.binomial(1, 0.25, n),
        'mind_score': np.random.normal(7.5, 2.5, n),
        'mediterranean_score': np.random.normal(4.5, 1.5, n),
        'comorbidity_count': np.random.poisson(1.5, n),
        'blood_pressure_systolic': np.random.normal(130, 15, n),
        'cholesterol_total': np.random.normal(200, 30, n),
        'physical_activity_level': np.random.randint(0, 4, n),
        'smoking_status': np.random.randint(0, 3, n)
    })
    
    # Clip values to realistic ranges
    data['mind_score'] = data['mind_score'].clip(0, 15)
    
    # Simulate Treatment (High Adherence to MIND diet)
    # People with higher education and females are slightly more likely to adhere
    prob_t = 1 / (1 + np.exp(-( -2 + 0.1*data['education'] + 0.5*data['sex'] )))
    T = np.random.binomial(1, prob_t)
    
    # Simulate Outcome (Dementia Risk Reduction / Cognitive Score)
    # Truth: MIND diet helps, but effect is weaker if Age > 80 or APOE4 carrier
    base_outcome = 0.5 * data['mind_score'] - 0.1 * data['age'] - 2.0 * data['apoe_e4_carrier']
    
    # Heterogeneous Treatment Effect (The "Truth" we want the ML to learn)
    true_cate = 2.0 - 0.02 * data['age'] - 0.5 * data['apoe_e4_carrier']
    
    # Observed Outcome Y (e.g., Cognitive Score change)
    Y = base_outcome + T * true_cate + np.random.normal(0, 1, n)
    
    return data, pd.Series(T), pd.Series(Y)

def run_training():
    # 1. Setup Directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    # 2. Get Data
    X, T, Y = generate_synthetic_data(n=2000)
    
    # Save synthetic data for reference
    full_df = X.copy()
    full_df['treatment'] = T
    full_df['outcome'] = Y
    full_df.to_parquet('data/processed/combined_data.parquet')
    
    # 3. Train Causal Model (Doubly Robust)
    logger.info("Training Causal Estimator...")
    causal_model = CausalEstimator(method='doubly_robust', outcome_model='lightgbm')
    causal_model.fit(X, T, Y)
    
    # 4. Estimate CATE for Policy Learning
    cate_estimates = causal_model.estimate_heterogeneous_effects(X)
    
    # 5. Train Policy Optimizer
    logger.info("Optimizing Policy...")
    policy_optimizer = PolicyOptimizer(constraints={'resource_limit': 0.5}) # Treat max 50% of population
    policy = policy_optimizer.learn_optimal_policy(X, cate_estimates)
    
    # 6. Save Models
    logger.info("Saving models...")
    joblib.dump(causal_model, 'models/causal_model.pkl')
    joblib.dump(policy, 'models/policy_model.pkl')
    # Save a sample of X to initialize shap explainers later if needed
    joblib.dump(X.iloc[:100], 'models/background_data.pkl')
    
    logger.info("Training pipeline completed successfully.")

if __name__ == "__main__":
    run_training()