"""Export helpers for the web app — no Streamlit, no network."""

import io
import zipfile

from PIL import Image

from contentalchemy.web_app.export import (
    STARTERS, export_zip, file_stem, link_citations, suggest_followups, to_html, to_markdown,
)
from contentalchemy.workflow.state import Artifact, ArtifactVersion

SOURCES = [{"title": "A", "url": "https://a.example"}, {"title": "B", "url": "https://b.example"}]


def art(id, type, content="text", **meta):
    return Artifact(id=id, type=type, title=f"{id} title",
                    versions=[ArtifactVersion(version=1, content=content, metadata=meta)])


def test_link_citations_links_known_numbers_and_leaves_links_alone():
    text = "Up 20% [1]. Both [1, 2]. Unknown [7]. See [Title](https://x.example) and ![alt](img.png)."
    out = link_citations(text, SOURCES)
    assert "Up 20% \\[[1](https://a.example)\\]." in out
    assert "\\[[1](https://a.example), [2](https://b.example)\\]" in out
    assert "Unknown \\[7\\]" in out
    assert "[Title](https://x.example)" in out and "![alt](img.png)" in out


def test_blog_html_has_meta_linked_citations_and_slugged_name():
    blog = art("blog_1", "blog", "# Cold brew\n\nIt grew [1].", slug="cold-brew", sources=SOURCES,
               meta_title="Cold Brew Guide", meta_description='Learn "cold" brew')
    page = to_html(blog)
    assert "<title>Cold Brew Guide</title>" in page
    assert 'content="Learn &quot;cold&quot; brew"' in page
    assert "<h1>Cold brew</h1>" in page
    assert '<a href="https://a.example">1</a>' in page
    assert file_stem(blog) == "blog_1-cold-brew"


def test_linkedin_markdown_and_html_keep_line_breaks_and_first_comment():
    post = art("linkedin_1", "linkedin_post", "Hook line\nSecond line\n\n#coffee", first_comment="Sources:\n1. A")
    assert to_markdown(post).endswith("---\nFirst comment:\nSources:\n1. A\n")
    assert "Hook line<br />\nSecond line" in to_html(post)


def test_zip_has_text_files_and_image(tmp_path):
    path = tmp_path / "x.jpg"
    Image.new("RGB", (4, 4)).save(path)
    artifacts = {"blog_1": art("blog_1", "blog", "# T", slug="t"),
                 "image_1": art("image_1", "image", "", path=str(path), alt_text="alt", prompt="p")}
    names = zipfile.ZipFile(io.BytesIO(export_zip(artifacts))).namelist()
    assert sorted(names) == ["blog_1-t.html", "blog_1-t.md", "image_1.jpg", "image_1.md"]
    assert 'src="data:image/jpeg;base64,' in to_html(artifacts["image_1"])


def test_missing_image_file_does_not_break_export():
    image = art("image_1", "image", "", path="/nope/x.jpg")
    assert "image missing" in to_html(image)
    assert zipfile.ZipFile(io.BytesIO(export_zip({"image_1": image}))).namelist() == ["image_1.md"]


def test_followups():
    assert suggest_followups({}, []) == STARTERS
    blog = art("blog_1", "blog")
    assert suggest_followups({"blog_1": blog}, ["blog_1"]) == [
        "Make blog_1 shorter and more casual", "Turn blog_1 into a LinkedIn post",
        "Create a header image for blog_1"]
    both = {"blog_1": blog, "linkedin_1": art("linkedin_1", "linkedin_post")}
    assert "Turn blog_1 into a LinkedIn post" not in suggest_followups(both, ["blog_1", "linkedin_1"])
    assert suggest_followups({"blog_1": blog}, []) == []  # chat turn: nothing new to suggest
