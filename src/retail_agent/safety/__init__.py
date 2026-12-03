"""Deterministic safety layer.

Nothing in here relies on the model behaving well: every query is parsed and
checked by code before it reaches the warehouse, and every result is checked
before it reaches the model or the user.

    user input --[input_guard]--> planner --> SQL --[sql_firewall]--> BigQuery
        --> rows --[result_guard]--> answer model --> text --[pii.scrub]--> user
"""
