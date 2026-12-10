from retail_agent.config import DEFAULT_PERSONA, get_settings, load_persona, load_users, visible_portfolios


def test_settings_load():
    s = get_settings()
    assert s.bigquery.dataset == "bigquery-public-data.thelook_ecommerce"
    assert set(s.bigquery.allowed_tables) == {"orders", "order_items", "products", "users"}
    assert "users.email" in s.pii_columns
    assert "users.traffic_source" in s.aggregate_only_columns
    assert s.min_group_size == 5
    # every configured chat model has a client-side rate limit
    for m in (s.llm.primary_model, s.llm.fallback_model, s.llm.reasoning_model, s.llm.batch_model):
        assert {"rpm", "rpd"} <= s.llm.rate_limits[m].keys()


def test_users_and_brand_access():
    users = load_users()
    assert users["ceo"].unrestricted
    assert not users["denim_mgr"].unrestricted
    assert "Levi's" in users["denim_mgr"].brands


def test_user_without_brands_fails_closed(tmp_path):
    from dataclasses import replace

    f = tmp_path / "users.yaml"
    f.write_text("users:\n  nobody:\n    display_name: X\n", encoding="utf-8")
    u = load_users(replace(get_settings(), users_file=f))["nobody"]
    assert u.brands == () and not u.unrestricted


def test_broken_persona_falls_back(tmp_path):
    """A bad edit by a non-developer must never take the agent down."""
    from dataclasses import replace

    bad = tmp_path / "persona.yaml"
    bad.write_text("tone: [unclosed", encoding="utf-8")
    assert load_persona(replace(get_settings(), persona_file=bad)) == DEFAULT_PERSONA


def test_portfolios_are_shown_only_when_all_their_brands_are_visible():
    users = load_users()
    names = lambda uid: [name for name, _, _ in visible_portfolios(users[uid], users)]  # noqa: E731
    assert names("ceo") == ["Denim", "Outdoor"]
    assert names("denim_mgr") == ["Denim"]          # never learns the Outdoor brands
    assert names("outdoor_mgr") == ["Outdoor"]
    denim = dict((n, b) for n, _, b in visible_portfolios(users["ceo"], users))["Denim"]
    assert denim == users["denim_mgr"].brands
