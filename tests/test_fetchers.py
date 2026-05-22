import httpx
import pytest

from quizgen import fetchers
from quizgen.fetchers import gdrive, web, wikipedia


WIKI_HTML = """
<html>
  <head><title>Photosynthesis - Wikipedia</title></head>
  <body>
    <p>Photosynthesis is the process used by plants.</p>
    <h2>Light reactions</h2>
    <p>Light reactions occur in the thylakoid membrane.</p>
    <h3>Chlorophyll</h3>
    <p>Chlorophyll absorbs blue and red light.</p>
    <h2>References</h2>
    <p>This section should be skipped.</p>
  </body>
</html>
"""


def _stub_client(url_to_response):
    def handler(request):
        body, status = url_to_response[str(request.url)]
        return httpx.Response(status, text=body)

    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport)


def test_wikipedia_fetcher_accepts_index_php_url():
    url = "https://en.wikipedia.org/w/index.php?title=History_of_Austin,_Texas&oldid=12345"
    rest_url = "https://en.wikipedia.org/api/rest_v1/page/html/History_of_Austin,_Texas"
    client = _stub_client({rest_url: (WIKI_HTML, 200)})
    doc = wikipedia.fetch(url, client=client)
    assert len(doc.sections) > 0


def test_wikipedia_fetcher_parses_sections():
    url = "https://en.wikipedia.org/wiki/Photosynthesis"
    rest_url = "https://en.wikipedia.org/api/rest_v1/page/html/Photosynthesis"
    client = _stub_client({rest_url: (WIKI_HTML, 200)})

    doc = wikipedia.fetch(url, client=client)
    paths = [s.section_path for s in doc.sections]
    assert "Photosynthesis - Wikipedia" in paths[0]
    # h2 "References" must be skipped.
    assert not any("References" in p for p in paths)
    # h3 "Chlorophyll" must be nested under h2 "Light reactions".
    assert any("Light reactions" in p and "Chlorophyll" in p for p in paths)


def test_gdrive_fetcher_parses_markdown_headings():
    url = "https://docs.google.com/document/d/ABC123/edit?usp=sharing"
    export_url = "https://docs.google.com/document/d/ABC123/export?format=txt"
    body = "My Doc Title\n\n# Intro\nHello world body content.\n\n# Body\nAnother paragraph here.\n"
    client = _stub_client({export_url: (body, 200)})

    doc = gdrive.fetch(url, client=client)
    assert doc.title == "My Doc Title"
    paths = [s.section_path for s in doc.sections]
    assert paths == ["My Doc Title > Intro", "My Doc Title > Body"]


def test_gdrive_fetcher_rejects_non_doc_urls():
    with pytest.raises(ValueError):
        gdrive.fetch("https://drive.google.com/file/d/XYZ/view")


def test_gdrive_fetcher_raises_permission_error_on_403():
    url = "https://docs.google.com/document/d/HIDDEN/edit"
    export_url = "https://docs.google.com/document/d/HIDDEN/export?format=txt"
    client = _stub_client({export_url: ("", 403)})
    with pytest.raises(PermissionError):
        gdrive.fetch(url, client=client)


GENERIC_HTML = """
<html>
  <head><title>Generic Blog</title></head>
  <body>
    <header><nav>nav links</nav></header>
    <article>
      <h1>Why Bees Matter</h1>
      <p>Bees pollinate many crops we depend on every day.</p>
      <h2>Pollination</h2>
      <p>Pollination is the transfer of pollen between flowers.</p>
    </article>
    <footer>footer junk</footer>
  </body>
</html>
"""


def test_web_fetcher_extracts_article_and_sections():
    url = "https://example.com/bees"
    client = _stub_client({url: (GENERIC_HTML, 200)})
    doc = web.fetch(url, client=client)
    assert doc.title == "Why Bees Matter"
    paths = [s.section_path for s in doc.sections]
    assert any("Pollination" in p for p in paths)


def test_dispatch_routes_by_host():
    wiki_url = "https://en.wikipedia.org/wiki/Cat"
    rest_url = "https://en.wikipedia.org/api/rest_v1/page/html/Cat"
    client = _stub_client({rest_url: ("<html><body><p>Cats are animals.</p></body></html>", 200)})
    doc = fetchers.fetch(wiki_url, client=client)
    assert str(doc.url) == wiki_url
