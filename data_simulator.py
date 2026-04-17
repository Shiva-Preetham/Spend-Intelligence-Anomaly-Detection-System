import argparse
import json
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import (  # noqa: E402
    AGE_GROUPS,
    ANOMALY_SCENARIOS,
    CARD_TIERS,
    INCOME_BANDS,
    KAFKA_BOOTSTRAP,
    KAFKA_TOPIC_RAW,
    NUM_CUSTOMERS,
    NUM_TRANSACTIONS,
    RANDOM_STATE,
    RAW_DIR,
    SIMULATION_HISTORY_DAYS,
    SIMULATION_SPEED_HZ,
    SPEND_CATEGORIES,
)

fake = Faker("en_IN")
rng = np.random.default_rng(RANDOM_STATE)
RAW_DIR.mkdir(parents=True, exist_ok=True)


def make_customer_id(index: int) -> str:
    return f"CUST_{index:05d}"


def _choose_age_group() -> str:
    return rng.choice(list(AGE_GROUPS.keys()), p=[0.27, 0.36, 0.23, 0.14]).item()


def _income_weights(age_group: str) -> list[float]:
    return {
        "gen_z": [0.48, 0.37, 0.12, 0.03],
        "millennial": [0.18, 0.44, 0.29, 0.09],
        "gen_x": [0.10, 0.33, 0.38, 0.19],
        "boomer": [0.10, 0.24, 0.39, 0.27],
    }[age_group]


def _card_tier(income_band: str, credit_score: int) -> str:
    if income_band == "premium" and credit_score >= 760:
        return "reserve"
    if income_band in {"high", "premium"}:
        return "platinum"
    if credit_score >= 700:
        return "gold"
    return "blue"


def generate_customers(n: int = NUM_CUSTOMERS) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for index in range(n):
        age_group = _choose_age_group()
        age_low, age_high = AGE_GROUPS[age_group]
        age = int(rng.integers(age_low, age_high + 1))

        income_band = rng.choice(list(INCOME_BANDS.keys()), p=_income_weights(age_group)).item()
        income_low, income_high = INCOME_BANDS[income_band]
        income_lakhs = round(float(rng.uniform(income_low, income_high)), 2)

        city_type = rng.choice(["metro", "tier2", "tier3"], p=[0.44, 0.34, 0.22]).item()
        credit_score = int(np.clip(560 + income_lakhs * 4.8 + age * 1.7 + rng.normal(0, 35), 300, 900))
        tenure_months = int(rng.integers(6, 84))
        card_tier = _card_tier(income_band, credit_score)

        rows.append(
            {
                "customer_id": make_customer_id(index),
                "age": age,
                "age_group": age_group,
                "income_lakhs": income_lakhs,
                "income_band": income_band,
                "credit_score": credit_score,
                "city": fake.city(),
                "city_type": city_type,
                "tenure_months": tenure_months,
                "card_tier": card_tier,
                "signup_date": str((datetime.now() - timedelta(days=int(tenure_months * 30))).date()),
            }
        )

    return pd.DataFrame(rows)


def _base_category_preferences(age_group: str, card_tier: str) -> dict[str, float]:
    base = {
        "gen_z": {"travel": 0.9, "dining": 2.7, "groceries": 2.0, "entertainment": 1.8, "healthcare": 0.4, "shopping": 2.0, "utilities": 0.8},
        "millennial": {"travel": 1.5, "dining": 2.5, "groceries": 2.4, "entertainment": 1.2, "healthcare": 0.7, "shopping": 1.7, "utilities": 1.1},
        "gen_x": {"travel": 1.7, "dining": 1.8, "groceries": 2.8, "entertainment": 0.9, "healthcare": 1.3, "shopping": 1.3, "utilities": 1.4},
        "boomer": {"travel": 1.2, "dining": 1.3, "groceries": 3.0, "entertainment": 0.6, "healthcare": 1.8, "shopping": 1.0, "utilities": 1.6},
    }[age_group].copy()
    if card_tier in {"platinum", "reserve"}:
        base["travel"] *= 1.4
        base["shopping"] *= 1.25
    return base


def _transaction_amount(category: str, customer: dict[str, Any]) -> float:
    base_ranges = {
        "travel": (2200, 48000),
        "dining": (250, 3200),
        "groceries": (500, 8200),
        "entertainment": (150, 2800),
        "healthcare": (350, 16000),
        "shopping": (500, 24000),
        "utilities": (450, 5200),
    }
    low, high = base_ranges[category]
    income_multiplier = {"low": 0.65, "mid": 1.0, "high": 1.55, "premium": 2.35}[customer["income_band"]]
    city_multiplier = {"metro": 1.22, "tier2": 1.0, "tier3": 0.82}[customer["city_type"]]
    tier_multiplier = {"blue": 0.95, "gold": 1.0, "platinum": 1.18, "reserve": 1.35}[customer["card_tier"]]
    amount = rng.uniform(low, high) * income_multiplier * city_multiplier * tier_multiplier
    return round(float(amount), 2)


def _matches_filters(customer: dict[str, Any], filters: dict[str, list[str]]) -> bool:
    for key, allowed in filters.items():
        if customer.get(key) not in allowed:
            return False
    return True


def _active_scenarios(timestamp: datetime, customer: dict[str, Any]) -> list[dict[str, Any]]:
    active: list[dict[str, Any]] = []
    for scenario in ANOMALY_SCENARIOS:
        cutoff = datetime.now() - timedelta(days=int(scenario["recent_days"]))
        if timestamp >= cutoff and _matches_filters(customer, scenario["segment_filters"]):
            active.append(scenario)
    return active


def generate_transactions(
    customers: pd.DataFrame,
    n_transactions: int = NUM_TRANSACTIONS,
    scenario_names: list[str] | None = None,
) -> pd.DataFrame:
    allowed_names = set(scenario_names or [scenario["name"] for scenario in ANOMALY_SCENARIOS])
    scenario_lookup = {scenario["name"]: scenario for scenario in ANOMALY_SCENARIOS if scenario["name"] in allowed_names}

    customer_rows = customers.to_dict("records")
    rows: list[dict[str, Any]] = []

    for index in range(n_transactions):
        customer = random.choice(customer_rows)
        timestamp = datetime.now() - timedelta(days=float(rng.uniform(0, SIMULATION_HISTORY_DAYS)))

        preferences = _base_category_preferences(customer["age_group"], customer["card_tier"])
        active = [
            scenario
            for scenario in _active_scenarios(timestamp, customer)
            if scenario["name"] in scenario_lookup
        ]

        for scenario in active:
            if scenario["direction"] == "drop":
                preferences[scenario["category"]] *= float(scenario["count_multiplier"])
            else:
                preferences[scenario["category"]] *= float(scenario["count_multiplier"])

        weights = np.array([preferences[category] for category in SPEND_CATEGORIES], dtype=np.float64)
        weights = weights / weights.sum()
        category = rng.choice(SPEND_CATEGORIES, p=weights).item()
        amount = _transaction_amount(category, customer)
        applied_scenario = ""

        for scenario in active:
            if category != scenario["category"]:
                continue
            if scenario["direction"] == "drop":
                amount *= float(scenario["amount_multiplier"])
            else:
                amount *= float(scenario["amount_multiplier"])
            applied_scenario = scenario["name"]

        rows.append(
            {
                "transaction_id": f"TXN_{index:08d}",
                "customer_id": customer["customer_id"],
                "age_group": customer["age_group"],
                "income_band": customer["income_band"],
                "city_type": customer["city_type"],
                "card_tier": customer["card_tier"],
                "credit_score": customer["credit_score"],
                "category": category,
                "amount": round(float(amount), 2),
                "timestamp": timestamp.isoformat(),
                "scenario_name": applied_scenario,
                "is_scenario_period": int(bool(applied_scenario)),
            }
        )

    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


def save_demo_data(customers: pd.DataFrame, transactions: pd.DataFrame) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    customers.to_parquet(RAW_DIR / "customers.parquet", index=False)
    transactions.to_parquet(RAW_DIR / "transactions.parquet", index=False)
    pd.DataFrame(ANOMALY_SCENARIOS).to_parquet(RAW_DIR / "scenario_catalog.parquet", index=False)
    (RAW_DIR / "scenario_catalog.json").write_text(json.dumps(ANOMALY_SCENARIOS, indent=2), encoding="utf-8")


def stream_to_kafka(customers: pd.DataFrame, speed_hz: int = SIMULATION_SPEED_HZ) -> None:
    try:
        from kafka import KafkaProducer
    except ImportError:
        print("kafka-python is not installed. Run `pip install kafka-python`.")
        return

    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
        linger_ms=5,
    )

    interval = 1.0 / max(speed_hz, 1)
    customer_rows = customers.to_dict("records")

    while True:
        customer = random.choice(customer_rows)
        preferences = _base_category_preferences(customer["age_group"], customer["card_tier"])
        weights = np.array([preferences[category] for category in SPEND_CATEGORIES], dtype=np.float64)
        weights = weights / weights.sum()
        category = rng.choice(SPEND_CATEGORIES, p=weights).item()

        producer.send(
            KAFKA_TOPIC_RAW,
            value={
                "customer_id": customer["customer_id"],
                "timestamp": datetime.now().isoformat(),
                "category": category,
                "amount": _transaction_amount(category, customer),
                "income_band": customer["income_band"],
                "age_group": customer["age_group"],
                "city_type": customer["city_type"],
                "card_tier": customer["card_tier"],
            },
        )
        time.sleep(interval)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic spend intelligence data simulator")
    parser.add_argument("--mode", choices=["generate", "stream"], default="generate")
    parser.add_argument("--transactions", type=int, default=NUM_TRANSACTIONS)
    parser.add_argument("--customers", type=int, default=NUM_CUSTOMERS)
    parser.add_argument("--scenarios", nargs="*", default=[scenario["name"] for scenario in ANOMALY_SCENARIOS])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    customers = generate_customers(args.customers)

    if args.mode == "stream":
        stream_to_kafka(customers)
        return

    transactions = generate_transactions(customers, n_transactions=args.transactions, scenario_names=args.scenarios)
    save_demo_data(customers, transactions)
    print(f"Customers saved to {RAW_DIR / 'customers.parquet'}")
    print(f"Transactions saved to {RAW_DIR / 'transactions.parquet'}")
    print(f"Scenario catalog saved to {RAW_DIR / 'scenario_catalog.parquet'}")


if __name__ == "__main__":
    main()
