"""Shared fixtures. SCHEMA mirrors the real dataset so tests run offline."""

from __future__ import annotations

import pytest

from retail_agent.config import User, get_settings
from retail_agent.safety.sql_firewall import SQLFirewall


def _cols(*names: str) -> list[dict]:
    return [{"name": n, "type": "STRING", "description": ""} for n in names]


SCHEMA = {
    "orders": _cols("order_id", "user_id", "status", "gender", "created_at", "returned_at",
                    "shipped_at", "delivered_at", "num_of_item"),
    "order_items": _cols("id", "order_id", "user_id", "product_id", "inventory_item_id", "status",
                         "created_at", "shipped_at", "delivered_at", "returned_at", "sale_price"),
    "products": _cols("id", "cost", "category", "name", "brand", "retail_price", "department", "sku",
                      "distribution_center_id"),
    "users": _cols("id", "first_name", "last_name", "email", "age", "gender", "state", "street_address",
                   "postal_code", "city", "country", "latitude", "longitude", "traffic_source",
                   "created_at", "user_geom"),
}

CEO = User(user_id="ceo", display_name="CEO", role="executive", brands=("*",))
DENIM = User(user_id="denim", display_name="Denim", role="brand_manager", brands=("Levi's", "Calvin Klein"))
NOBODY = User(user_id="nobody", display_name="Nobody", role="unknown", brands=())


@pytest.fixture
def firewall() -> SQLFirewall:
    return SQLFirewall(SCHEMA, get_settings())
