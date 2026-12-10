"""SEO and readability measurements — pure functions."""

from contentalchemy.utils.seo import analyse, flesch_reading_ease, plain_text, slugify, trim_to

GOOD_POST = """# Cold brew coffee guide

Cold brew coffee is smoother than hot coffee. This guide covers how to make it at home.

## Why cold brew coffee tastes smoother
Cold water pulls fewer acids from the grounds [1]. The result is mellow and sweet.

## Equipment you need
A jar, a filter and coarse grounds are enough.
{filler}

## Steeping time
Steep for twelve to eighteen hours in the fridge.
""".format(filler="Use a clean jar and keep the grounds coarse so the drink stays clear. " * 35)


def test_good_post_passes_every_check():
    report = analyse(GOOD_POST, "Cold brew coffee guide: smoother at home",
                     "Make cold brew coffee at home with a jar and a filter.", "cold brew coffee", target_words=500)
    assert report.problems == [], report.problems
    assert report.h2_count == 3 and report.keyword_count == 3


def test_problems_are_reported():
    post = "# Title\n\n### Sub first\n\nText.\n\n## Only one H2\nMore text."
    report = analyse(post, "x" * 61, "y" * 156, "cold brew", target_words=500)
    problems = "\n".join(report.problems)
    for expected in ("only 1 H2", "H3 comes before any H2", "meta title is 61 chars", "meta description is 156",
                     'missing from H1', "keyword density 0.0%", "words (target 500)"):
        assert expected in problems, expected


def test_no_length_check_without_a_target():
    assert not any("target" in p for p in analyse(GOOD_POST, "t", "d", "", target_words=None).problems)


def test_keyword_density_is_uses_per_100_words():
    text = "# cold brew\n\n" + "cold brew is good. " * 10  # 42 words, 11 uses
    report = analyse(text, "", "", "cold brew", None)
    assert report.keyword_count == 11
    assert report.keyword_density == round(100 * 11 / 42, 2)


def test_plain_text_strips_markdown_and_citations():
    assert plain_text("## Head\n- item [1, 2] and [a link](https://x.test) **bold**") == "Head\nitem  and a link bold"


def test_flesch_simple_text_scores_higher_than_complex():
    simple = "The cat sat on the mat. It was a good day."
    complex_ = "Organizational transformation necessitates comprehensive institutional reconfiguration."
    assert flesch_reading_ease(simple) > 80 > flesch_reading_ease(complex_)


def test_slugify_and_trim():
    assert slugify("Cold Brew: The Ultimate Café Guide (2026)!") == "cold-brew-the-ultimate-cafe-guide-2026"
    assert trim_to("one two three four", 13) == "one two three"
    assert trim_to("one two three four", 13, ellipsis=True) == "one two…"
    assert trim_to("short", 60) == "short"
