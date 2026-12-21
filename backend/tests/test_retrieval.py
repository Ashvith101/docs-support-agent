import pytest

from app.retrieval import rrf, search


def test_rrf_rewards_items_that_both_lists_rank_high():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    ids = [i for i, _ in fused]
    assert ids[0] == 1  # ranks 1 and 2
    assert ids[1] == 3  # ranks 3 and 1
    assert set(ids) == {1, 2, 3, 4}


def test_rrf_of_one_list_keeps_its_order():
    assert [i for i, _ in rrf([[7, 8, 9]])] == [7, 8, 9]


@pytest.mark.db
def test_ingest_is_incremental(corpus, fake_embedder):
    from app.config import get_settings
    from app.ingest.run import ingest

    assert corpus["updated"] == 3 and corpus["chunks"] >= 4
    again = ingest(get_settings(), fake_embedder)
    assert again["unchanged"] == 3 and again["updated"] == 0


@pytest.mark.db
@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_search_finds_the_right_page(corpus, mode):
    result = search("how do I capture and save the conversation audio", mode=mode, top_k=2)
    assert result.hits and result.hits[0].path == "guides/recording.mdx"
    assert result.hits[0].url.endswith("/guides/recording")


@pytest.mark.db
def test_a_removed_page_is_deleted_on_the_next_run(corpus, fake_embedder):
    from app.config import get_settings
    from app.ingest.run import ingest

    settings = get_settings()
    (settings.docs_dir / "guides/recording.mdx").unlink()
    assert ingest(settings, fake_embedder)["removed"] == 1
    assert all(h.path != "guides/recording.mdx" for h in search("save conversation audio", mode="keyword").hits)
