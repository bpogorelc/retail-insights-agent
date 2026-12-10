"""SQL firewall: parse every model-written query and enforce policy in code.

Checks (any violation rejects the query):
  1. Exactly one read-only statement (SELECT / WITH ... SELECT / set operations).
  2. Only the allow-listed tables of the dataset; no table functions
     (EXTERNAL_QUERY, ML.*, ...) and no metadata views (INFORMATION_SCHEMA).
  3. No reference to a PII column anywhere - not in SELECT, WHERE, JOIN or
     ORDER BY - so PII cannot be shown *or* probed ("WHERE email = ...").
  4. No `*` expansion except COUNT(*), and no whole-row references such as
     TO_JSON_STRING(u), which would serialise every column of a row.
  5. Demographics are aggregate-only: a result may not show a customer id next
     to a demographic attribute, and any query that uses a demographic at all
     (grouping, filtering or showing it) must return
     `COUNT(DISTINCT <customer id>) AS customer_count`, so small groups can be
     suppressed downstream. The count expression itself is checked: a literal
     or a COUNT(*) under that name would defeat the suppression.

Then the query is rewritten (never trusted as written):
  * `users` is replaced by a PII-free projection, for every user. Even if a
    check above had a gap, the PII columns simply do not exist in the query.
  * For brand-restricted users, every table is replaced by a subquery scoped to
    their brands (products by brand, order_items via product, orders and users
    via the scoped order items). A forgotten WHERE clause cannot widen access.
  * For every user, `order_items`, `orders` and `users` only contain rows created
    up to now. The public dataset holds rows dated a few days ahead; without
    this cut-off, "this year" and "last 12 months" totals would depend on
    whether each query happened to cap its dates, and differ between answers.

Violations of 2-5 are reported as POLICY errors, which the agent may send back
to the model for a corrected query (e.g. "aggregate instead of listing people").
In production the same rules are enforced again inside BigQuery itself
(authorized views, row-access policies, column policy tags), so this layer is
defence in depth rather than the only line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from retail_agent.config import Settings, User, get_settings
from retail_agent.tools.bigquery import QueryError, QueryErrorKind

DIALECT = "bigquery"

READ_ONLY_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)
FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
    exp.Command, exp.TruncateTable, exp.Grant, exp.Set, exp.Use, exp.Into,
)
BLOCKED_FUNCTION_PREFIXES = ("external_query", "ml.", "ai.", "vector_search", "session_user", "appends", "changes")
CUSTOMER_COUNT_ALIAS = "customer_count"
CUSTOMER_ID_NAMES = {"user_id"}

# A quote doubled between letters, as in 'Levi''s' (standard SQL escaping).
_DOUBLED_QUOTE = re.compile(r"(?<=\w)''(?=\w)")

# Rows dated after now (the public dataset holds a few days of them) are left out everywhere.
_NOT_FUTURE = "created_at <= CURRENT_TIMESTAMP()"

# Window functions that only rank rows and carry no values from other rows.
_RANKING = (exp.RowNumber, exp.Rank, exp.DenseRank, exp.Ntile, exp.PercentRank, exp.CumeDist)


@dataclass
class FirewallResult:
    sql: str                      # the rewritten SQL that will actually run
    scoped: bool                  # brand scope applied
    notes: list[str] = field(default_factory=list)


def _policy(msg: str) -> QueryError:
    return QueryError(QueryErrorKind.POLICY, msg)


def _forbidden(msg: str) -> QueryError:
    return QueryError(QueryErrorKind.FORBIDDEN, msg)


class SQLFirewall:
    def __init__(self, schema: dict[str, list[dict]], settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        catalog, _, dataset = self.settings.bigquery.dataset.partition(".")
        self.catalog, self.dataset = catalog.lower(), dataset.lower()
        self.allowed_tables = set(self.settings.bigquery.allowed_tables)
        self.pii_names = {c.split(".", 1)[1] for c in self.settings.pii_columns}
        self.demographic_names = {c.split(".", 1)[1] for c in self.settings.aggregate_only_columns}
        self.known_columns = {c["name"].lower() for cols in schema.values() for c in cols}
        users_cols = [c["name"] for c in schema.get("users", [])]
        self.users_safe_columns = [
            c for c in users_cols if f"users.{c.lower()}" not in self.settings.pii_columns
        ]

    # ------------------------------------------------------------------ API
    def check(self, sql: str, user: User) -> FirewallResult:
        if not user.brands:
            raise _forbidden("You don't have access to any brand data. Ask an administrator to grant access.")

        tree = self._parse_single_select(sql)
        cte_names = {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
        aliases = self._check_tables(tree, cte_names)
        self._check_functions(tree)
        self._check_columns(tree, aliases)
        self._check_stars(tree)
        self._check_demographics(tree, aliases)

        scoped = not user.unrestricted
        self._rewrite_tables(tree, cte_names, None if user.unrestricted else list(user.brands))
        notes = ["brand scope applied: " + ", ".join(user.brands)] if scoped else []
        return FirewallResult(sql=tree.sql(DIALECT), scoped=scoped, notes=notes)

    # --------------------------------------------------------------- checks
    def _parse_single_select(self, sql: str) -> exp.Expression:
        # Standard SQL escapes a quote by doubling it ('Levi''s'); BigQuery does not
        # accept that and needs 'Levi\'s'. Normalise it rather than fail the query.
        sql = _DOUBLED_QUOTE.sub(r"\\'", sql)
        try:
            statements = [s for s in sqlglot.parse(sql, read=DIALECT) if s is not None]
        except sqlglot.errors.SqlglotError as exc:  # ParseError and TokenError (e.g. an unclosed quote)
            raise QueryError(QueryErrorKind.SYNTAX, f"SQL could not be parsed: {str(exc)[:300]}") from exc
        if len(statements) != 1:
            raise _policy("Exactly one SQL statement is allowed per query.")
        tree = statements[0]
        if not isinstance(tree, READ_ONLY_ROOTS):
            raise _policy("Only read-only SELECT queries are allowed.")
        for node in tree.walk():
            if isinstance(node, FORBIDDEN_NODES):
                raise _policy("Only read-only SELECT queries are allowed.")
        return tree

    def _check_tables(self, tree: exp.Expression, cte_names: set[str]) -> dict[str, str]:
        """Validate every table reference; return {alias_or_name: table}."""
        aliases: dict[str, str] = {}
        for t in tree.find_all(exp.Table):
            name, db, catalog = t.name.lower(), t.db.lower(), t.catalog.lower()
            if not name:
                raise _policy("Table functions are not allowed; query the dataset tables directly.")
            if not db and not catalog and name in cte_names:
                continue  # reference to a CTE defined in this query
            if (catalog, db) != (self.catalog, self.dataset) or name not in self.allowed_tables:
                if (catalog, db) == ("", "") and name in self.allowed_tables:
                    raise _policy(
                        f"Use the fully-qualified table name `{self.catalog}.{self.dataset}.{name}`."
                    )
                raise _policy(
                    f"Table '{t.sql(DIALECT)}' is not available. Allowed tables: "
                    + ", ".join(sorted(self.allowed_tables))
                )
            aliases[(t.alias or name).lower()] = name
        return aliases

    def _check_functions(self, tree: exp.Expression) -> None:
        for f in tree.find_all(exp.Func, exp.Dot):
            text = f.sql(DIALECT).lower().lstrip()
            if text.startswith(BLOCKED_FUNCTION_PREFIXES):
                raise _policy(f"Function {text.split('(')[0].upper()} is not allowed.")

    def _check_columns(self, tree: exp.Expression, aliases: dict[str, str]) -> None:
        for col in tree.find_all(exp.Column):
            name = col.name.lower()
            if name in self.pii_names:
                raise _policy(
                    f"Column '{col.name}' is personal data and cannot be queried. "
                    "Use aggregated, non-identifying fields instead."
                )
            # `TO_JSON_STRING(u)` / `SELECT u` - a bare table alias serialises the whole row.
            if not col.table and name in aliases and name not in self.known_columns:
                raise _policy("Whole-row references are not allowed; select named columns.")

    def _check_stars(self, tree: exp.Expression) -> None:
        for star in tree.find_all(exp.Star):
            if isinstance(star.parent, exp.Count):
                continue
            raise _policy("SELECT * is not allowed; list the columns you need.")

    @staticmethod
    def _unaggregated_columns(e: exp.Expression) -> list[exp.Column]:
        return [c for c in e.find_all(exp.Column) if not c.find_ancestor(exp.AggFunc, exp.Window)]

    def _final_selects(self, tree: exp.Expression) -> list[exp.Select]:
        if isinstance(tree, exp.Select):
            return [tree]
        if isinstance(tree, exp.Subquery):
            return self._final_selects(tree.this)
        if isinstance(tree, (exp.Union, exp.Intersect, exp.Except)):
            return self._final_selects(tree.left) + self._final_selects(tree.right)
        return []

    @staticmethod
    def _is_customer_id(col: exp.Column, aliases: dict[str, str]) -> bool:
        """`user_id` (orders, order_items) or `id` of the users table, under any alias."""
        name = col.name.lower()
        if name in CUSTOMER_ID_NAMES:
            return True
        return name == "id" and aliases.get(col.table.lower()) == "users"

    def _valid_customer_count(self, projection: exp.Expression, aliases: dict[str, str]) -> bool:
        node = projection.this if isinstance(projection, exp.Alias) else projection
        if isinstance(node, exp.Column):
            # Passed through from a subquery or CTE, where its definition is checked too.
            return node.name.lower() == CUSTOMER_COUNT_ALIAS
        if isinstance(node, exp.Count) and isinstance(node.this, exp.Distinct):
            counted = node.this.expressions
            return len(counted) == 1 and isinstance(counted[0], exp.Column) and self._is_customer_id(counted[0], aliases)
        return False

    def _check_demographics(self, tree: exp.Expression, aliases: dict[str, str]) -> None:
        count_rule = (f"`COUNT(DISTINCT <customer id>) AS {CUSTOMER_COUNT_ALIAS}` "
                      "(the customer id being users.id or a user_id column)")
        # Every projection named customer_count, at any level, must really count customers.
        for sel in tree.find_all(exp.Select):
            for p in sel.expressions:
                if p.alias_or_name.lower() == CUSTOMER_COUNT_ALIAS and not self._valid_customer_count(p, aliases):
                    raise _policy(f"`{CUSTOMER_COUNT_ALIAS}` must be {count_rule}.")

        finals = self._final_selects(tree)
        for sel in finals:
            out_cols = [c for p in sel.expressions for c in self._unaggregated_columns(p)]
            shows_demo = {c.name.lower() for c in out_cols} & self.demographic_names
            if shows_demo and any(self._is_customer_id(c, aliases) for c in out_cols):
                raise _policy(
                    f"Demographic fields ({', '.join(sorted(shows_demo))}) cannot be shown per customer. "
                    "Aggregate them instead (e.g. GROUP BY the demographic with counts and sums)."
                )

        # Grouping, filtering or showing by a demographic can narrow a result
        # down to a handful of people, so any use needs the count.
        uses_demo = any(c.name.lower() in self.demographic_names for c in tree.find_all(exp.Column))
        if uses_demo:
            has_count = finals and all(
                any(p.alias_or_name.lower() == CUSTOMER_COUNT_ALIAS for p in sel.expressions) for sel in finals
            )
            if not has_count:
                raise _policy(
                    f"Results that group, filter or show demographics must include {count_rule} "
                    "so that small groups can be suppressed."
                )
            # A total or share across rows (SUM(...) OVER ()) still includes the groups the
            # result guard suppresses, so subtracting the visible rows would reveal them.
            # LAG/LEAD/FIRST_VALUE could copy a hidden group's value into a visible row.
            # Only ranking windows carry no values and stay allowed.
            if any(not isinstance(w.this, _RANKING) for w in tree.find_all(exp.Window)):
                raise _policy(
                    "Totals, shares, averages or values of other rows across demographic groups "
                    "(window functions such as SUM(...) OVER () or LAG) are not allowed: they would reveal the "
                    "small groups hidden for privacy. Return one row per group; totals and shares "
                    "are added after the privacy check."
                )

    # -------------------------------------------------------------- rewrite
    def _fq(self, table: str) -> str:
        return f"`{self.catalog}.{self.dataset}.{table}`"

    def _scoped_sql(self, table: str, brands: list[str] | None) -> str:
        users_cols = ", ".join(self.users_safe_columns) or "id"
        cap = f" {_NOT_FUTURE}"
        if brands is None:
            if table == "users":
                return f"SELECT {users_cols} FROM {self._fq('users')} WHERE{cap}"
            if table in ("order_items", "orders"):
                return f"SELECT * FROM {self._fq(table)} WHERE{cap}"
            return ""  # products: no rewrite needed

        brand_list = ", ".join(exp.Literal.string(b).sql(DIALECT) for b in brands)
        scoped_products = f"SELECT id FROM {self._fq('products')} WHERE brand IN ({brand_list})"
        scoped_items = f"SELECT order_id, user_id FROM {self._fq('order_items')} WHERE product_id IN ({scoped_products})"
        return {
            "products": f"SELECT * FROM {self._fq('products')} WHERE brand IN ({brand_list})",
            "order_items": f"SELECT * FROM {self._fq('order_items')} WHERE product_id IN ({scoped_products}) AND{cap}",
            "orders": f"SELECT * FROM {self._fq('orders')} WHERE order_id IN (SELECT order_id FROM ({scoped_items})) AND{cap}",
            "users": f"SELECT {users_cols} FROM {self._fq('users')} WHERE id IN (SELECT user_id FROM ({scoped_items})) AND{cap}",
        }[table]

    def _rewrite_tables(self, tree: exp.Expression, cte_names: set[str], brands: list[str] | None) -> None:
        targets = [
            t for t in tree.find_all(exp.Table)
            if t.name.lower() in self.allowed_tables
            and not (not t.db and not t.catalog and t.name.lower() in cte_names)
        ]
        for t in targets:
            inner = self._scoped_sql(t.name.lower(), brands)
            if not inner:
                continue
            alias = t.alias or t.name
            t.replace(sqlglot.parse_one(inner, read=DIALECT).subquery(alias))
