def search_web(query, max_results=5):
    from ddgs import DDGS

    return [
        {
            "text": row["body"],
            "source": row["href"],
            "title": row.get("title") or row["href"],
            "page": None,
        }
        for row in DDGS().text(query, max_results=max_results)
        if (row.get("body") or "").strip()
        and (row.get("href") or "").startswith(("https://", "http://"))
    ]
