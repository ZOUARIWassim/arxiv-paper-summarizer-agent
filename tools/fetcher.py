import arxiv
from typing import List, Dict

def fetch_papers(query : str, max_results : int) -> List[Dict[str, str]]:
    """
    Fetches the latest papers from arXiv based on the given query.

    Args:
        query (str): ArXiv query string 
        max_results (int): Maximum number of results to return.

    Returns:
        List[dict]: List of papers with title, abstract, authors, and date.
    """
    search = arxiv.Search(
        query=query,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        max_results=max_results,
    )

    papers = []
    for result in search.results():
        papers.append({
            "title": result.title.strip(),
            "abstract": result.summary.strip(),
            "authors": [a.name for a in result.authors],
        })

    return papers
