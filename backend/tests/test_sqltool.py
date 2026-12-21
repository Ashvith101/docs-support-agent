import pytest

from app.sqltool import MAX_ROWS, UnsafeQuery, validate


def test_a_plain_select_gets_a_limit():
    assert validate("SELECT day, questions FROM daily_metrics ORDER BY day DESC").endswith(f"LIMIT {MAX_ROWS}")


def test_a_small_limit_is_kept_and_a_large_one_is_capped():
    assert validate("select * from v_tool_usage limit 5").endswith("LIMIT 5")
    assert validate("select * from v_tool_usage limit 5000").endswith(f"LIMIT {MAX_ROWS}")


def test_a_cte_over_allowed_relations_is_accepted():
    validate("WITH slow AS (SELECT * FROM v_questions WHERE latency_ms > 3000) SELECT count(*) FROM slow")


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM turns",
        "SELECT * FROM turns",  # raw table with answers
        "SELECT * FROM pg_catalog.pg_user",
        "SELECT * FROM v_questions; DROP TABLE turns",
        "UPDATE daily_metrics SET questions = 0",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT * INTO copy FROM v_questions",
        "WITH x AS (DELETE FROM turns RETURNING *) SELECT * FROM x",
        "not sql at all (",
    ],
)
def test_unsafe_queries_are_rejected(sql):
    with pytest.raises(UnsafeQuery):
        validate(sql)
