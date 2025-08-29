import numpy as np

# ------------------------------
# Feature schema & ranges
# ------------------------------
COMMON_FEATURES = [
    "on_time_bills_ratio",
    "bnpl_repayment_ratio",
    "avg_monthly_balance_to_spend",
    "credit_utilization",
    "recent_delinquencies_12m",
    "rent_paid_6m",
]

SALARIED_FEATURES = [
    "salary_variance_6m",
    "job_tenure_months",
    "dti_ratio",
]

STUDENT_FEATURES = [
    "enrollment_verified",
    "tuition_payment_on_time_ratio",
    "parent_guarantor_strength",
]

FREELANCER_FEATURES = [
    "income_volatility_6m",
    "positive_cashflow_months_6m",
    "client_concentration_index",
]

COHORT_FEATURES = {
    "salaried": COMMON_FEATURES + SALARIED_FEATURES,
    "student": COMMON_FEATURES + STUDENT_FEATURES,
    "freelancer": COMMON_FEATURES + FREELANCER_FEATURES,
}

FEATURE_RANGES = {
    "on_time_bills_ratio": (0.0, 1.0, 0.01, 0.9),
    "bnpl_repayment_ratio": (0.0, 1.0, 0.01, 0.9),
    "avg_monthly_balance_to_spend": (0.0, 200000.0, 1000.0, 20000.0),
    "credit_utilization": (0.0, 1.0, 0.01, 0.3),
    "recent_delinquencies_12m": (0.0, 5.0, 1.0, 0.0),
    "rent_paid_6m": (0.0, 1.0, 1.0, 1.0),
    "salary_variance_6m": (0.0, 50000.0, 500.0, 3000.0),
    "job_tenure_months": (0.0, 120.0, 1.0, 18.0),
    "dti_ratio": (0.0, 1.0, 0.01, 0.25),
    "enrollment_verified": (0.0, 1.0, 1.0, 1.0),
    "tuition_payment_on_time_ratio": (0.0, 1.0, 0.01, 0.9),
    "parent_guarantor_strength": (0.0, 1.0, 0.01, 0.6),
    "income_volatility_6m": (0.0, 1.0, 0.01, 0.35),
    "positive_cashflow_months_6m": (0.0, 6.0, 1.0, 4.0),
    "client_concentration_index": (0.0, 1.0, 0.01, 0.4),
}

PRETTY_NAME = {
    "on_time_bills_ratio": "On-time Bills Ratio",
    "bnpl_repayment_ratio": "BNPL Repayment Ratio",
    "avg_monthly_balance_to_spend": "Avg Monthly Balance to Spend (₹)",
    "credit_utilization": "Credit Utilization",
    "recent_delinquencies_12m": "Delinquencies (12m)",
    "rent_paid_6m": "Rent Paid in Last 6m",
    "salary_variance_6m": "Salary Variance (6m)",
    "job_tenure_months": "Job Tenure (months)",
    "dti_ratio": "Debt-to-Income Ratio",
    "enrollment_verified": "Enrollment Verified",
    "tuition_payment_on_time_ratio": "Tuition Payments On-time",
    "parent_guarantor_strength": "Parent/Guarantor Strength",
    "income_volatility_6m": "Income Volatility (6m)",
    "positive_cashflow_months_6m": "Positive Cashflow Months (6m)",
    "client_concentration_index": "Client Concentration Index",
}

# ------------------------------
# PD -> Score mapping
# ------------------------------


def _solve_logit_mapping(pd1: float, s1: float, pd2: float, s2: float):
    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    z1, z2 = logit(pd1), logit(pd2)
    b = (s2 - s1) / (z2 - z1)
    a = s1 - b * z1
    return a, b


_A, _B = _solve_logit_mapping(0.01, 850.0, 0.25, 550.0)


def score_from_pd(pd: float) -> int:
    p = float(np.clip(pd, 1e-6, 1 - 1e-6))
    z = np.log(p / (1 - p))
    s = _A + _B * z
    s = float(np.clip(s, 300.0, 900.0))
    return int(round(s))

# ------------------------------
# Decision policy
# ------------------------------


def decision_from_score(score: int) -> str:
    if score >= 760:
        return "approve"
    elif score >= 700:
        return "approve_watchlist"
    elif score >= 640:
        return "micro_credit"
    else:
        return "decline"


def limit_and_apr(cohort: str, score: int, avg_monthly_balance_to_spend: float, dti_ratio: float = 0.0):
    k_map = {"salaried": 1.2, "student": 0.5, "freelancer": 0.8}
    k = k_map.get(cohort, 0.7)
    eff = max(0.0, 1.0 - float(dti_ratio))
    raw_limit = k * float(avg_monthly_balance_to_spend) * eff
    bounds = {"salaried": (10000, 200000), "student": (
        5000, 50000), "freelancer": (8000, 150000)}
    lo, hi = bounds.get(cohort, (5000, 100000))
    limit = int(np.clip(raw_limit, lo, hi))

    if score >= 780:
        apr = 14.5
    elif score >= 760:
        apr = 16.5
    elif score >= 720:
        apr = 18.5
    elif score >= 700:
        apr = 20.0
    elif score >= 660:
        apr = 22.0
    elif score >= 640:
        apr = 24.0
    else:
        apr = 0.0
    return limit, apr


# ------------------------------
# Reason codes (simplified)
# ------------------------------
FRIENDLY_NEG = {
    "credit_utilization": "High credit utilization",
    "recent_delinquencies_12m": "Recent delinquencies",
    "salary_variance_6m": "High salary variance",
    "dti_ratio": "High debt-to-income ratio",
    "income_volatility_6m": "High income volatility",
    "client_concentration_index": "High client concentration",
}

FRIENDLY_POS = {
    "on_time_bills_ratio": "Strong on-time bill payments",
    "bnpl_repayment_ratio": "Good BNPL repayment history",
    "avg_monthly_balance_to_spend": "Healthy average monthly balance",
    "rent_paid_6m": "Consistent rent payments",
    "job_tenure_months": "Good job tenure",
    "enrollment_verified": "Enrollment verified",
    "tuition_payment_on_time_ratio": "On-time tuition payments",
    "parent_guarantor_strength": "Strong guarantor backing",
    "positive_cashflow_months_6m": "Consistent positive cashflow months",
}


def top_reason_codes_from_logit(pipe, x_vec, feature_names, top_k: int = 3):
    scaler = None
    clf = None
    try:
        if hasattr(pipe, "steps"):
            for step_name, step in pipe.steps:
                if step.__class__.__name__ == "StandardScaler":
                    scaler = step
                if step.__class__.__name__ == "LogisticRegression":
                    clf = step
    except Exception:
        pass

    if scaler is None or clf is None:
        return []

    x_std = scaler.transform([x_vec])[0]
    coefs = clf.coef_[0]
    contributions = coefs * x_std

    idx_sorted = np.argsort(-np.abs(contributions))
    reasons = []
    for idx in idx_sorted[: top_k * 2]:
        fname = feature_names[idx]
        contrib = contributions[idx]
        if contrib >= 0:
            text = FRIENDLY_NEG.get(fname, f"Higher risk from {fname}")
        else:
            text = FRIENDLY_POS.get(fname, f"Lower risk due to {fname}")
        if text not in reasons:
            reasons.append(text)
        if len(reasons) >= top_k:
            break
    return reasons
