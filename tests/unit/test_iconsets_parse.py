import pytest

from odl_renderer.iconsets import IconPath, parse_iconify

SQUARE = "M2 2h20v20H2z"


def _set(icons, **extra):
    return {"prefix": "t", "icons": icons, **extra}


def test_single_path_with_set_dimensions():
    parsed = parse_iconify(_set({"sq": {"body": f'<path fill="currentColor" d="{SQUARE}"/>'}}, width=24, height=24))
    assert parsed.icons == {"sq": IconPath(0, 0, 24, 24, SQUARE)}
    assert parsed.skipped == {}


def test_default_dimensions_are_16():
    parsed = parse_iconify(_set({"sq": {"body": f'<path d="{SQUARE}"/>'}}))
    assert (parsed.icons["sq"].width, parsed.icons["sq"].height) == (16, 16)


def test_per_icon_dimensions_override_set():
    icon = {"body": f'<path d="{SQUARE}"/>', "left": 1, "top": 2, "width": 48, "height": 32}
    parsed = parse_iconify(_set({"sq": icon}, width=24, height=24))
    assert parsed.icons["sq"] == IconPath(1, 2, 48, 32, SQUARE)


def test_multiple_paths_are_joined():
    body = '<path fill="currentColor" d="M0 0h1v1z"/><path d="M5 5h1v1z" fill="currentColor"></path>'
    assert parse_iconify(_set({"two": {"body": body}})).icons["two"].d == "M0 0h1v1z M5 5h1v1z"


def test_nonzero_fill_rule_and_clip_rule_accepted():
    body = f'<path fill="currentColor" fill-rule="nonzero" clip-rule="evenodd" d="{SQUARE}"/>'
    assert "ok" in parse_iconify(_set({"ok": {"body": body}})).icons


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ('<circle cx="12" cy="12" r="5"/>', "unsupported element <circle>"),
        (f'<defs><path d="{SQUARE}"/></defs>', "unsupported element <defs>"),
        (f'<path d="{SQUARE}" transform="rotate(45)"/>', "unsupported attribute 'transform'"),
        (f'<path d="{SQUARE}" fill="url(#a)"/>', "unsupported fill 'url(#a)'"),
        ('<path fill="currentColor"/>', "missing path data"),
        ("", "unparseable body"),
        ("just text", "unparseable body"),
    ],
)
def test_skip_reasons(body, reason):
    parsed = parse_iconify(_set({"bad": {"body": body}}))
    assert parsed.icons == {}
    assert parsed.skipped == {"bad": reason}


def test_plain_alias_and_alias_chain():
    data = _set(
        {"sq": {"body": f'<path d="{SQUARE}"/>'}},
        aliases={"a": {"parent": "sq"}, "b": {"parent": "a"}},
    )
    parsed = parse_iconify(data)
    assert parsed.icons["a"] == parsed.icons["b"] == parsed.icons["sq"]


def test_alias_problems_are_skipped():
    data = _set(
        {"sq": {"body": f'<path d="{SQUARE}"/>'}},
        aliases={
            "flip": {"parent": "sq", "hFlip": True},
            "orphan": {"parent": "nope"},
            "x": {"parent": "y"},
            "y": {"parent": "x"},
        },
    )
    skipped = parse_iconify(data).skipped
    assert skipped["flip"] == "alias with transform"
    assert skipped["orphan"] == skipped["x"] == skipped["y"] == "alias parent not found"


def test_hidden_icons_are_included():
    assert "h" in parse_iconify(_set({"h": {"body": f'<path d="{SQUARE}"/>', "hidden": True}})).icons


@pytest.mark.parametrize("data", [{}, {"icons": []}, {"icons": "x"}, [], None])
def test_not_an_icon_set_raises_value_error(data):
    with pytest.raises(ValueError, match="Iconify"):
        parse_iconify(data)


@pytest.mark.parametrize("icon", [{}, {"body": 5}, "nope", None])
def test_icon_without_string_body_is_skipped(icon):
    assert parse_iconify(_set({"bad": icon})).skipped == {"bad": "unparseable body"}


def test_later_path_starting_with_relative_move_is_made_absolute():
    body = '<path d="M2 2h4v4H2z"/><path d="m10 10h4v4h-4z"/>'
    assert parse_iconify(_set({"two": {"body": body}})).icons["two"].d == "M2 2h4v4H2z M10 10h4v4h-4z"


def test_relative_move_with_implicit_lines_keeps_them_relative():
    body = '<path d="M0 0h1v1z"/><path d="m1 1 2 2-3,0z"/><path d="m-.5.5e1l1 1z"/>'
    assert parse_iconify(_set({"p": {"body": body}})).icons["p"].d == "M0 0h1v1z M1 1l2 2-3,0z M-.5 .5e1l1 1z"


@pytest.mark.parametrize("width", [float("inf"), float("nan"), 10**400])
def test_non_finite_dimensions_are_skipped(width):
    icon = {"body": f'<path d="{SQUARE}"/>', "width": width}
    assert parse_iconify(_set({"bad": icon})).skipped == {"bad": "invalid dimensions"}


def test_malformed_aliases_are_skipped():
    data = _set(
        {"sq": {"body": f'<path d="{SQUARE}"/>'}}, aliases={"a": "sq", "b": {"parent": 5}, "sq": {"parent": "x"}}
    )
    parsed = parse_iconify(data)
    assert parsed.skipped == {"a": "alias parent not found", "b": "alias parent not found"}
    assert parsed.icons["sq"].d == SQUARE


def test_other_fill_rule_values_are_skipped():
    body = f'<path fill-rule="inherit" d="{SQUARE}"/>'
    assert parse_iconify(_set({"x": {"body": body}})).skipped == {"x": "unsupported attribute 'fill-rule'"}


def test_set_level_dimensions_that_are_not_numbers_fall_back_to_defaults():
    parsed = parse_iconify(_set({"sq": {"body": f'<path d="{SQUARE}"/>'}}, width="24"))
    assert parsed.icons["sq"].width == 16


A = "M0 0h1v1z"
B = "M5 5h1v1z"


@pytest.mark.parametrize(
    ("body", "d"),
    [
        (f'<g fill="currentColor"><path d="{A}"/><path d="{B}"/></g>', f"{A} {B}"),
        (f'<g><g fill="currentColor"><path d="{A}"/></g></g>', A),
        (f'<path d="{A}"/><g><path d="{B}"/></g>', f"{A} {B}"),
        (f'<g fill="none"><path fill="currentColor" d="{A}"/></g>', A),
        (f'<g fill-rule="evenodd"><path fill-rule="nonzero" d="{A}"/></g>', A),
        (f'<g fill="currentColor" fill-rule="nonzero" clip-rule="evenodd">\n  <path d="{A}"/>\n</g>', A),
        (f'<g fill="none"><g fill="currentColor"><path d="{A}"/></g></g>', A),
    ],
)
def test_groups_are_flattened(body, d):
    parsed = parse_iconify(_set({"g": {"body": body}}))
    assert parsed.skipped == {}
    assert parsed.icons["g"].d == d


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (f'<g fill="none"><path d="{A}"/></g>', "unsupported fill 'none'"),
        (f'<g fill="currentColor"><g fill="none"><path d="{A}"/></g></g>', "unsupported fill 'none'"),
        (f'<g fill="url(#a)"><path d="{A}"/></g>', "unsupported fill 'url(#a)'"),
        (
            f'<g fill="none" stroke="currentColor" stroke-width="2"><path d="{A}"/></g>',
            "unsupported attribute 'stroke'",
        ),
        (f'<g transform="translate(1 1)"><path d="{A}"/></g>', "unsupported attribute 'transform'"),
        (f'<g opacity=".2"><path d="{A}"/></g>', "unsupported attribute 'opacity'"),
        ('<g fill="currentColor"><circle r="2"/></g>', "unsupported element <circle>"),
        ('<g fill="currentColor"></g>', "missing path data"),
        (f'<g><path d="{A}"/>', "unparseable body"),
        (f'<path d="{A}"/></g>', "unparseable body"),
        (f'<g><path d="{A}"/></g></g>', "unparseable body"),
        (f'<path d="{A}"><g/></path>', "unparseable body"),
        (f'<g>text<path d="{A}"/></g>', "unparseable body"),
    ],
)
def test_group_skip_reasons(body, reason):
    parsed = parse_iconify(_set({"g": {"body": body}}))
    assert parsed.icons == {}
    assert parsed.skipped == {"g": reason}


def test_very_deep_nesting_is_handled_without_recursion():
    depth = 20_000
    body = "<g>" * depth + f'<path d="{A}"/>' + "</g>" * depth
    assert parse_iconify(_set({"deep": {"body": body}})).icons["deep"].d == A


@pytest.mark.parametrize(
    "body",
    [
        f'<path fill="#f00" d="{A}"/>',
        f'<path fill="#FF0000" d="{A}"/><path fill="#ff0000" d="{B}"/>',
        f'<g fill="#1a73e8"><path d="{A}"/><path d="{B}"/></g>',
        f'<path fill="rebeccapurple" d="{A}"/>',
        f'<path fill="rgb(10, 20, 30)" d="{A}"/><path fill="rgb(10,20,30)" d="{B}"/>',
        f'<path fill="#f00f" d="{A}"/>',
        f'<g fill="#f00"><path fill="none" d="{B}"/><path d="{A}"/></g>',
    ],
)
def test_icons_in_one_fixed_colour_are_accepted_as_monochrome(body):
    parsed = parse_iconify(_set({"logo": {"body": body}}))
    assert parsed.skipped == {}
    assert parsed.icons["logo"].d.startswith(A) or parsed.icons["logo"].d == A


def test_invisible_paths_are_dropped_from_a_fixed_colour_icon():
    body = f'<g fill="#f00"><path fill="none" d="{B}"/><path fill="transparent" d="{B}"/><path d="{A}"/></g>'
    assert parse_iconify(_set({"logo": {"body": body}})).icons["logo"].d == A


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (f'<path fill="#f00" d="{A}"/><path fill="#00f" d="{B}"/>', "multiple colours"),
        (f'<path fill="#f00" d="{A}"/><path fill="currentColor" d="{B}"/>', "multiple colours"),
        (f'<path fill="#f00" d="{A}"/><path d="{B}"/>', "multiple colours"),
        (f'<g fill="#f00"><path d="{A}"/><path fill="#fff" d="{B}"/></g>', "multiple colours"),
        (f'<path fill="#ff000080" d="{A}"/>', "unsupported fill '#ff000080'"),
        (f'<path fill="#f008" d="{A}"/>', "unsupported fill '#f008'"),
        (f'<path fill="rgba(1,2,3,.5)" d="{A}"/>', "unsupported fill 'rgba(1,2,3,.5)'"),
        (f'<path fill="#12" d="{A}"/>', "unsupported fill '#12'"),
        (f'<path fill="" d="{A}"/>', "unsupported fill ''"),
        (f'<path fill="#f00" d="{A}"/><path fill="none" stroke="#f00" d="{B}"/>', "unsupported attribute 'stroke'"),
    ],
)
def test_fixed_colour_skip_reasons(body, reason):
    parsed = parse_iconify(_set({"logo": {"body": body}}))
    assert parsed.icons == {}
    assert parsed.skipped == {"logo": reason}


def test_plain_and_current_colour_paths_still_mix():
    body = f'<path d="{A}"/><path fill="currentColor" d="{B}"/>'
    assert parse_iconify(_set({"x": {"body": body}})).icons["x"].d == f"{A} {B}"


def test_a_path_without_fill_inside_a_fill_none_group_is_still_skipped():
    body = f'<g fill="none"><path d="{A}"/></g>'
    assert parse_iconify(_set({"x": {"body": body}})).skipped == {"x": "unsupported fill 'none'"}


def test_even_odd_paths_are_kept_apart_from_nonzero_ones():
    body = (
        f'<path fill-rule="evenodd" d="{A}"/>'
        f'<g fill-rule="evenodd"><path d="m5 5h1v1z"/><path fill-rule="nonzero" d="{B}"/></g>'
        f'<path clip-rule="evenodd" d="{SQUARE}"/>'
    )
    icon = parse_iconify(_set({"x": {"body": body}}, width=24, height=24)).icons["x"]
    assert icon.d == f"{B} {SQUARE}"
    assert icon.even_odd == (A, "M5 5h1v1z")


def test_icon_with_only_even_odd_paths_is_accepted():
    icon = parse_iconify(_set({"x": {"body": f'<path fill-rule="evenodd" d="{A}"/>'}})).icons["x"]
    assert (icon.d, icon.even_odd) == ("", (A,))


def test_nonzero_icons_have_no_even_odd_paths():
    assert parse_iconify(_set({"x": {"body": f'<path d="{A}"/>'}})).icons["x"].even_odd == ()
