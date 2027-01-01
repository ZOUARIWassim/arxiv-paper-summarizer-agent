from datetime import date
from types import SimpleNamespace

import pytest
from conftest import FakeGemini, make_summary

from arxiv_digest import llm, pipeline, rank
from arxiv_digest.models import Paper
from arxiv_digest.rank import EmbeddingCache
from arxiv_digest.render import render

VOCAB = ["video", "robot", "tax"]


class FakeEmbedder:
    """Stands in for client.models.embed_content: one vector per text, counting topic words (plus a small constant)."""

    def __init__(self, merge=False):
        self.batches, self.merge = [], merge
        self.models = self

    def embed_content(self, model, contents, config):
        texts = [content.parts[0].text.lower() for content in contents]
        self.batches.append(texts)
        vectors = [[float(text.count(word)) for word in VOCAB] + [0.1] for text in texts]
        if self.merge:  # what gemini-embedding-2 does with a list of plain strings
            vectors = vectors[:1]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vectors])


def paper(i: int, topic: str) -> Paper:
    return Paper(f"2701.0000{i}", f"Paper {i} on {topic}", f"We study {topic}.", ["Ada"], date(2027, 1, 1), f"u{i}")


def test_cosine():
    assert rank.cosine([1, 0], [2, 0]) == pytest.approx(1.0)
    assert rank.cosine([1, 0], [0, 3]) == pytest.approx(0.0)


def test_rank_keeps_the_top_papers_best_first_with_their_closest_interest():
    papers = [paper(1, "tax"), paper(2, "robot arms"), paper(3, "video video"), paper(4, "tax")]
    top = rank.rank(papers, ["video generation", "robot learning"], top=2, client=FakeEmbedder())
    assert {(p.arxiv_id, interest) for p, _, interest in top} == {
        ("2701.00003", "video generation"),
        ("2701.00002", "robot learning"),
    }
    assert top[0][1] >= top[1][1] > 0.9  # best first; a robotics paper is not pulled down by its distance to "video"


def test_embeddings_are_batched_and_the_batch_size_respects_the_api_limit():
    client = FakeEmbedder()
    vectors = llm.embed([f"text {i}" for i in range(120)], client=client)
    assert len(vectors) == 120 and [len(b) for b in client.batches] == [50, 50, 20]
    assert llm.EMBED_BATCH <= 100


def test_a_merged_embedding_is_an_error_not_a_silent_wrong_ranking():
    with pytest.raises(ValueError, match="asked for 3 embeddings, got 1"):
        llm.embed(["a", "b", "c"], client=FakeEmbedder(merge=True))


def test_paper_embeddings_are_cached(tmp_path):
    papers = [paper(1, "video"), paper(2, "tax")]
    client = FakeEmbedder()
    first = rank.embed_papers(papers, EmbeddingCache(tmp_path), client)
    again = rank.embed_papers(papers, EmbeddingCache(tmp_path), client)
    assert again == first and len(client.batches) == 1


def test_rank_needs_an_interest():
    with pytest.raises(ValueError):
        rank.rank([paper(1, "video")], [], top=1, client=FakeEmbedder())


class FakeBoth(FakeEmbedder):
    """Embeddings and summaries: what the pipeline needs from Gemini."""

    def __init__(self):
        super().__init__()
        self.summaries = FakeGemini()

    def generate_content(self, model, contents, config):
        self.summaries.calls.append(contents)
        return SimpleNamespace(parsed=make_summary(int(contents.split("Title: Paper ")[1].split()[0])))


def test_ranked_digest_fetches_a_pool_and_summarizes_only_the_kept_papers(monkeypatch, tmp_path):
    asked = {}

    def fake_fetch(categories, n):
        asked["n"] = n
        return [paper(1, "tax"), paper(2, "video"), paper(3, "tax"), paper(4, "robot")]

    monkeypatch.setattr(pipeline, "fetch_latest", fake_fetch)
    client = FakeBoth()
    digest = pipeline.run_digest(["cs.LG"], 2, interests=["video"], pool=40, cache_dir=tmp_path, client=client)
    assert asked["n"] == 40
    assert [item.paper.arxiv_id for item in digest.items][0] == "2701.00002"
    assert len(client.summaries.calls) == 2  # 4 papers ranked, 2 summarized
    assert (tmp_path / "embeddings").is_dir() and (tmp_path / "summaries").is_dir()

    md = render(digest, "markdown")
    assert "Ranked by relevance to: video" in md and "*Relevance 1.00 · closest interest: video*" in md
    assert "relevance 1.00" in render(digest, "html")


def test_unranked_digest_fetches_only_what_it_shows(monkeypatch):
    asked = {}
    monkeypatch.setattr(pipeline, "fetch_latest", lambda c, n: asked.setdefault("n", n) and [])
    digest = pipeline.run_digest(["cs.LG"], 5, pool=40, client=FakeBoth())
    assert asked["n"] == 5 and digest.interests == []
    assert "Relevance" not in render(digest, "markdown")


def test_embedding_calls_do_not_wait_for_the_generation_limiter(monkeypatch):
    waits = []
    monkeypatch.setattr(llm, "_limiter", SimpleNamespace(wait=lambda: waits.append(1)))
    llm.embed(["a", "b"], client=FakeEmbedder())
    assert waits == []


def test_already_sent_papers_are_skipped_before_ranking(monkeypatch):
    monkeypatch.setattr(pipeline, "fetch_latest", lambda c, n: [paper(1, "video"), paper(2, "video"), paper(3, "tax")])
    client = FakeBoth()
    digest = pipeline.run_digest(["cs.LG"], 2, interests=["video"], client=client, exclude={"2701.00001"})
    assert [item.paper.arxiv_id for item in digest.items] == ["2701.00002", "2701.00003"]
    assert all("2701.00001" not in text for batch in client.batches for text in batch)  # not even embedded


def test_unranked_dedup_fetches_the_pool_and_keeps_the_newest_unseen(monkeypatch):
    asked = {}

    def fetch(c, n):
        asked["n"] = n
        return [paper(i, "x") for i in range(1, 6)]

    monkeypatch.setattr(pipeline, "fetch_latest", fetch)
    digest = pipeline.run_digest(["cs.LG"], 2, pool=30, client=FakeBoth(), exclude={"2701.00001", "2701.00002"})
    assert asked["n"] == 30 and [item.paper.arxiv_id for item in digest.items] == ["2701.00003", "2701.00004"]
