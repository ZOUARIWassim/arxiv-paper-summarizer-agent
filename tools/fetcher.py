import arxiv


def fetch_papers(query: str, max_results: int) -> list[dict]:
    """
    Fetches the latest papers from arXiv for a query, newest first.

    Args:
        query (str): arXiv query string, e.g. "cat:cs.LG" or "all:diffusion models".
        max_results (int): Maximum number of papers to return.

    Returns:
        list[dict]: Papers with title, abstract, authors, publication date and link.
    """
    search = arxiv.Search(query=query, sort_by=arxiv.SortCriterion.SubmittedDate, max_results=max_results)
    return [
        {
            "title": result.title.strip(),
            "abstract": result.summary.strip(),
            "authors": [author.name for author in result.authors],
            "published": result.published.date().isoformat(),
            "url": result.entry_id,
        }
        for result in arxiv.Client().results(search)
    ]
