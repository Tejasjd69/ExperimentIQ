import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
import statsmodels.stats.power as smp

def calculate_conversion_rates(df: pd.DataFrame, group_col: str = 'test group', conversion_col: str = 'converted'):
    """
    Calculates conversion rates for control and treatment groups, along with uplift.
    """
    groups = df.groupby(group_col)[conversion_col].agg(['count', 'sum', 'mean']).reset_index()
    groups.columns = ['Group', 'Total Users', 'Conversions', 'Conversion Rate']
    
    try:
        control_rate = groups[groups['Group'] == 'psa']['Conversion Rate'].values[0]
        treatment_rate = groups[groups['Group'] == 'ad']['Conversion Rate'].values[0]
        uplift = ((treatment_rate - control_rate) / control_rate) * 100
    except IndexError:
        control_rate, treatment_rate, uplift = None, None, None
        
    return groups, control_rate, treatment_rate, uplift

def perform_z_test(df: pd.DataFrame, group_col: str = 'test group', conversion_col: str = 'converted'):
    """
    Performs a Z-test for proportions to compare conversion rates between ad and psa groups.
    H0: Promotion (ad) has no effect on conversion rate compared to psa.
    H1: Promotion (ad) increases conversion rate compared to psa.
    """
    # Group by treatment and get counts/successes
    control_data = df[df[group_col] == 'psa'][conversion_col]
    treatment_data = df[df[group_col] == 'ad'][conversion_col]
    
    count = np.array([treatment_data.sum(), control_data.sum()])
    nobs = np.array([len(treatment_data), len(control_data)])
    
    # We use 'larger' because our H1 is that ad (first arg) > psa (second arg)
    stat, pval = proportions_ztest(count, nobs, alternative='larger')
    
    return stat, pval

def perform_t_test(df: pd.DataFrame, group_col: str = 'test group', conversion_col: str = 'converted'):
    """
    Performs an independent samples t-test.
    (Note: For binary outcomes and large N, t-test and z-test give very similar results).
    """
    control_data = df[df[group_col] == 'psa'][conversion_col]
    treatment_data = df[df[group_col] == 'ad'][conversion_col]
    
    # independent t-test
    stat, pval = stats.ttest_ind(treatment_data, control_data, equal_var=False, alternative='greater')
    
    return stat, pval

def calculate_confidence_interval(df: pd.DataFrame, group_col: str = 'test group', conversion_col: str = 'converted', alpha: float = 0.05):
    """
    Calculates the 95% confidence interval for the difference between the proprotions.
    (p_treatment - p_control)
    """
    control_data = df[df[group_col] == 'psa'][conversion_col]
    treatment_data = df[df[group_col] == 'ad'][conversion_col]
    
    p1 = treatment_data.mean()
    p2 = control_data.mean()
    
    n1 = len(treatment_data)
    n2 = len(control_data)
    
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = stats.norm.ppf(1 - alpha / 2)
    
    diff = p1 - p2
    ci_lower = diff - z * se
    ci_upper = diff + z * se
    
    return diff, ci_lower, ci_upper

def calculate_power_metrics(df: pd.DataFrame, control_rate: float, group_col: str = 'test group', conversion_col: str = 'converted'):
    n_treatment = len(df[df[group_col] == 'ad'])
    n_control = len(df[df[group_col] == 'psa'])
    
    # Minimum Detectable Effect (MDE) for 80% power at alpha=0.05
    # Formula approx: 2.8 * standard error
    se_null = np.sqrt(control_rate * (1 - control_rate) * (1/n_treatment + 1/n_control))
    mde_diff = 2.8 * se_null
    
    # Statistical Power using statsmodels
    treatment_rate = df[df[group_col] == 'ad'][conversion_col].mean()
    h = 2 * np.arcsin(np.sqrt(treatment_rate)) - 2 * np.arcsin(np.sqrt(control_rate))
    
    power_analysis = smp.NormalIndPower()
    power = power_analysis.solve_power(effect_size=h, nobs1=n_treatment, alpha=0.05, ratio=n_control/n_treatment)
    
    return mde_diff, n_treatment + n_control, power

def calculate_revenue_impact(df: pd.DataFrame, aov: float = 50.0, group_col: str = 'test group', conversion_col: str = 'converted'):
    control_rate = df[df[group_col] == 'psa'][conversion_col].mean()
    treatment_rate = df[df[group_col] == 'ad'][conversion_col].mean()
    
    incremental_conversions = len(df) * (treatment_rate - control_rate)
    revenue_increase = incremental_conversions * aov
    return revenue_increase
