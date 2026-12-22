
from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.optimize import milp, Bounds, LinearConstraint

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "datasets/ghost_population/results"

BUDGET = 30
MIN_SITES_PER_REGION = 2


def optimize_field_verification():

    trends = pd.read_csv(
        RESULTS / "ecological_trends.csv"
    )

    # Identify important ecological cases

    trends["loss_case"] = (
        trends["trend_status"]
        .eq("probable_local_loss")
        .astype(int)
    )

    trends["bias_case"] = (
        trends["trend_status"]
        .eq("possible_sampling_bias")
        .astype(int)
    )

    trends["high_priority_case"] = (
        trends["investigation_priority"]
        .ge(0.7)
        .astype(int)
    )

    trends["uncertain_case"] = (
        trends["trend_status"]
        .isin([
            "uncertain_change",
            "insufficient_evidence"
        ])
        .astype(int)
    )

    # Aggregate species-level cases into site priorities

    sites = trends.groupby(
        ["site_id", "region"],
        as_index=False
    ).agg(
        audit_cost=("audit_cost", "first"),

        total_priority=(
            "investigation_priority", "sum"
        ),

        mean_priority=(
            "investigation_priority", "mean"
        ),

        max_priority=(
            "investigation_priority", "max"
        ),

        mean_uncertainty=(
            "mean_uncertainty", "mean"
        ),

        probable_losses=("loss_case", "sum"),

        sampling_bias_cases=("bias_case", "sum"),

        high_priority_cases=(
            "high_priority_case", "sum"
        ),

        uncertain_cases=("uncertain_case", "sum"),

        species_count=("species_id", "nunique")
    )

    if sites["site_id"].duplicated().any():
        raise ValueError("Duplicate site IDs")

    costs = sites["audit_cost"].to_numpy(
        dtype=float
    )

    if (
        not np.isfinite(costs).all()
        or (costs <= 0).any()
    ):
        raise ValueError("Invalid audit costs")

    # Normalize investigation benefit

    max_priority = max(
        float(sites["total_priority"].max()),
        0.000001
    )

    sites["normalized_priority"] = (
        sites["total_priority"] / max_priority
    )

    sites["loss_fraction"] = (
        sites["probable_losses"]
        / sites["species_count"]
    )

    sites["bias_fraction"] = (
        sites["sampling_bias_cases"]
        / sites["species_count"]
    )

    # Weighted scientific investigation utility

    sites["scientific_value"] = (
        0.45 * sites["normalized_priority"]
        + 0.25 * sites["mean_uncertainty"]
        + 0.20 * sites["loss_fraction"]
        + 0.10 * sites["bias_fraction"]
    )

    sites["value_per_cost"] = (
        sites["scientific_value"]
        / sites["audit_cost"]
    )

    n = len(sites)

    regions = sorted(
        sites["region"].unique().tolist()
    )

    # Binary decision variable:
    # 1 = visit site, 0 = do not visit

    objective = -sites[
        "scientific_value"
    ].to_numpy(dtype=float)

    matrix = []
    lower = []
    upper = []

    # Budget constraint

    matrix.append(costs)
    lower.append(0)
    upper.append(BUDGET)

    # Regional coverage constraints

    for region in regions:

        region_mask = (
            sites["region"]
            .eq(region)
            .astype(float)
            .to_numpy()
        )

        if region_mask.sum() < MIN_SITES_PER_REGION:
            raise ValueError(
                f"Insufficient sites in {region}"
            )

        matrix.append(region_mask)
        lower.append(MIN_SITES_PER_REGION)
        upper.append(np.inf)

    constraints = LinearConstraint(
        np.vstack(matrix),
        np.array(lower),
        np.array(upper)
    )

    result = milp(
        c=objective,
        integrality=np.ones(n),
        bounds=Bounds(
            np.zeros(n),
            np.ones(n)
        ),
        constraints=constraints
    )

    if not result.success or result.x is None:
        raise RuntimeError(
            f"Optimization failed: {result.message}"
        )

    sites["selected"] = result.x > 0.5

    selected = sites[
        sites["selected"]
    ].copy()

    selected = selected.sort_values(
        "scientific_value",
        ascending=False
    )

    selected["visit_priority_rank"] = np.arange(
        1, len(selected) + 1
    )

    total_cost = float(
        selected["audit_cost"].sum()
    )

    region_coverage = {
        str(k): int(v)
        for k, v in selected[
            "region"
        ].value_counts().items()
    }

    # Validate final constraints

    if total_cost > BUDGET + 0.000001:
        raise ValueError("Budget exceeded")

    for region in regions:

        if region_coverage.get(region, 0) < 2:
            raise ValueError(
                f"Regional coverage failed: {region}"
            )

    # Explain why each selected site matters

    def explain_site(row):

        reasons = []

        if row["probable_losses"] > 0:
            reasons.append(
                f"{int(row['probable_losses'])} "
                "probable species loss cases"
            )

        if row["sampling_bias_cases"] > 0:
            reasons.append(
                f"{int(row['sampling_bias_cases'])} "
                "possible sampling-bias cases"
            )

        if row["high_priority_cases"] > 0:
            reasons.append(
                f"{int(row['high_priority_cases'])} "
                "high-priority investigations"
            )

        if row["mean_uncertainty"] >= 0.5:
            reasons.append(
                "High occupancy uncertainty"
            )

        if not reasons:
            reasons.append(
                "Scientific value and regional coverage"
            )

        return "; ".join(reasons)

    selected["selection_reason"] = selected.apply(
        explain_site,
        axis=1
    )

    # Detailed species verification plan

    audit_cases = trends[
        trends["site_id"].isin(
            selected["site_id"]
        )
    ].copy()

    audit_cases = audit_cases.sort_values(
        "investigation_priority",
        ascending=False
    )

    # Save all results

    sites.to_csv(
        RESULTS / "site_audit_priorities.csv",
        index=False
    )

    selected.to_csv(
        RESULTS / "field_verification_plan.csv",
        index=False
    )

    audit_cases.to_csv(
        RESULTS / "field_verification_cases.csv",
        index=False
    )

    report = {
        "success": True,
        "algorithm": (
            "Mixed Integer Linear Programming"
        ),
        "optimization_status": "optimal",
        "available_budget": BUDGET,
        "budget_used": total_cost,
        "remaining_budget": BUDGET - total_cost,
        "budget_utilization_percent": (
            total_cost / BUDGET * 100
        ),
        "candidate_sites": len(sites),
        "selected_sites": len(selected),
        "regions_covered": len(region_coverage),
        "regional_coverage": region_coverage,
        "minimum_sites_per_region": (
            MIN_SITES_PER_REGION
        ),
        "total_scientific_value": float(
            selected["scientific_value"].sum()
        ),
        "probable_loss_cases_covered": int(
            selected["probable_losses"].sum()
        ),
        "sampling_bias_cases_covered": int(
            selected["sampling_bias_cases"].sum()
        ),
        "high_priority_cases_covered": int(
            selected["high_priority_cases"].sum()
        ),
        "uncertain_cases_covered": int(
            selected["uncertain_cases"].sum()
        ),
        "species_site_cases_covered": len(
            audit_cases
        ),
        "selected_site_ids": selected[
            "site_id"
        ].tolist(),
        "budget_constraint_satisfied": True,
        "regional_constraint_satisfied": True
    }

    with (
        RESULTS / "field_verification_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    return report
