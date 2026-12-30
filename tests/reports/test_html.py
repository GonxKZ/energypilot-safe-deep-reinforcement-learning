"""Whatever a name says, it is only text."""

from energypilot.reports._html import Markup, tag, together


def test_a_text_can_never_become_markup() -> None:
    assert tag("td", '<script>alert("1")</script>') == "<td>&lt;script&gt;alert(&quot;1&quot;)&lt;/script&gt;</td>"
    assert tag("svg", aria_label='" onload="alert(1)') == '<svg aria-label="&quot; onload=&quot;alert(1)"></svg>'


def test_a_piece_goes_inside_another_as_it_is() -> None:
    assert tag("tr", tag("td", "a & b"), tag("td", "c"), class_="row") == '<tr class="row"><td>a &amp; b</td><td>c</td></tr>'
    assert together("1 < 2", Markup("<br>")) == "1 &lt; 2<br>"


def test_an_attribute_is_written_with_the_digits_that_are_seen_or_left_out() -> None:
    assert tag("circle", cx=12.3456, r=4.0, x=3, fill=None) == '<circle cx="12.35" r="4" x="3"></circle>'
