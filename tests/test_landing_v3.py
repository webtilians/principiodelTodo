"""The interactive landing for investors (landing/, served at /landing): every scene playable, the page self-contained.

It loads nothing from other sites, because the server sends a policy that only allows its own files, and because at a
stand the network may be gone."""
import json
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANDING = ROOT / "landing"
RED = LANDING / "red"
SITE = ROOT / "remote/deploy/vps/infinito-remote.caddy"


def config():
    text = (LANDING / "escenas.js").read_text(encoding="utf-8")
    assert "window.INFINITO_LANDING = {" in text
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.scripts_with_code = 0
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        self._in_script = tag == "script"

    def handle_endtag(self, tag):
        if tag == "script":
            self._in_script = False

    def handle_data(self, data):
        if self._in_script and data.strip():
            self.scripts_with_code += 1


def page(folder=LANDING):
    parser = Page()
    parser.feed((folder / "index.html").read_text(encoding="utf-8"))
    return parser


def test_the_scenes_of_the_brief_are_all_there_between_four_and_six():
    scenes = config()["scenes"]
    ids = [scene["id"] for scene in scenes]
    assert 4 <= len(scenes) <= 6 and len(set(ids)) == len(ids)
    assert {"identidad", "foto", "ordenador", "jardin", "robot"} <= set(ids)


def test_every_flow_points_at_something_the_page_can_draw():
    cfg = config()
    ids = {scene["id"] for scene in cfg["scenes"]}
    arts = set(re.findall(r"^\s{4}(\w+):\s*$", (LANDING / "landing.js").read_text(encoding="utf-8"), re.M))
    assert {step["id"] for step in cfg["steps"]} == {"recoge", "recuerda", "analiza", "actua"}
    assert cfg["idle"]["title"].strip() and cfg["idle"]["text"].strip() and cfg["apps"]
    for scene in cfg["scenes"]:
        assert scene["side"] in {"left", "right"} and scene["art"] in arts, scene["id"]
        assert scene["packet"].strip() and scene["action"].strip() and scene["explain"].strip(), scene["id"]
        assert scene.get("memory") or scene.get("recalls") in ids, scene["id"]
        if scene.get("packetArt"):
            assert scene["packetArt"] in arts
        output = scene["output"]
        if output:
            assert output["to"] in {"apps", "self"} | ids and output["result"].strip(), scene["id"]
            assert output["to"] == "apps" or output["packet"].strip(), scene["id"]


def test_the_page_loads_only_its_own_files_and_runs_under_a_strict_policy():
    parsed = page()
    for tag, attrs in parsed.tags:
        for name in ("src", "href"):
            value = attrs.get(name)
            if value is None or tag == "a" or value.startswith("#"):
                continue
            assert "://" not in value and not value.startswith("//"), (tag, value)
            assert (LANDING / value).is_file(), value
        assert "style" not in attrs, tag  # no inline styles: the policy is style-src 'self'
        assert not any(name.startswith("on") for name in attrs), tag  # no inline handlers
    assert parsed.scripts_with_code == 0  # no inline scripts: the policy is script-src 'self'
    for name in ("landing.css", "landing.js", "escenas.js"):
        text = (LANDING / name).read_text(encoding="utf-8")
        assert not re.search(r"""url\(\s*['"]?(https?:)?//""", text), name
        assert "@import" not in text and "fetch(" not in text and "XMLHttpRequest" not in text, name


def test_every_anchor_in_the_page_has_its_section():
    ids = {attrs["id"] for _, attrs in page().tags if "id" in attrs}
    for tag, attrs in page().tags:
        href = attrs.get("href", "")
        if tag == "a" and href.startswith("#"):
            assert href[1:] in ids, href


def test_links_out_of_the_page_go_only_to_infinito_and_its_code():
    allowed = ("https://infinitomemory.com/", "https://github.com/webtilians/principiodelTodo")
    for tag, attrs in page().tags:
        href = attrs.get("href", "")
        if tag == "a" and "://" in href:
            assert href.startswith(allowed), href


def test_the_site_serves_the_landing_folder_at_slash_landing_with_its_policy():
    site = SITE.read_text(encoding="utf-8")
    assert "redir /landing /landing/ 308" in site
    block = site[site.index("handle_path /landing/*"):]
    block = block[:block.index("\n\t}\n")]
    assert "root * /opt/infinito-remote/landing" in block and "file_server" in block
    assert "Content-Security-Policy" in block and "default-src 'none'" in block and "script-src 'self'" in block
    # It comes before the catch-all that hands everything else to the memory server.
    assert site.index("handle_path /landing/*") < site.index("\thandle {\n")


def test_the_roadmap_sells_the_vision_without_development_status():
    """The landing is a campaign: it shows where INFINITO is going, not what is finished and what is not."""
    text = (LANDING / "index.html").read_text(encoding="utf-8")
    roadmap = text[text.index('<ol class="roadmap">'):text.index("</ol>", text.index('<ol class="roadmap">'))]
    for word in ("conseguido", "en marcha", "siguiente", "objetivo", "horizonte", "pendiente", "en desarrollo"):
        assert word not in roadmap.lower(), word
    steps = [attrs.get("class", "") for tag, attrs in page().tags if tag == "li" and "road" in attrs.get("class", "").split()]
    assert len(steps) == 7 and set(steps) <= {"road", "road road-horizon"}, steps
    assert "road-state" not in text and "ya en marcha" not in text.lower()


# --- landing/red/: the memory as an AI sees it, a network of what it remembers and the tools that reach it ---

def red_config():
    text = (RED / "herramientas.js").read_text(encoding="utf-8")
    assert "window.INFINITO_RED = {" in text
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def test_the_ai_view_draws_250_nodes_and_every_tool_once():
    cfg = red_config()
    families = cfg["families"]
    assert sum(family["size"] for family in families) == cfg["nodes"] == 250
    tools = [name for family in families for name in family.get("tools", [])]
    assert len(tools) == len(set(tools)) and set(tools) == set(cfg["tools"])
    for family in families:
        hubs = family.get("tools") or family["members"]
        assert family["size"] > len(hubs) and family["kinds"], family["id"]
    assert cfg["bar"][0] == "recall" and "overview" in cfg["bar"] and set(cfg["bar"]) <= set(tools)
    assert set(cfg["barMinor"]) <= set(cfg["bar"])
    assert {tool.get("panel") for tool in cfg["tools"].values()} == {None, "recall", "status"}
    for name, tool in cfg["tools"].items():
        assert tool["access"] in cfg["access"] and tool["text"].strip(), name


def test_the_ai_view_shows_only_tools_the_memory_server_has_with_their_real_parameters():
    """What the page says an AI sees must be what an AI connected to INFINITO is offered."""
    paths = sorted((ROOT / "src/infinito3").glob("remote*.py"))
    source = "".join(path.read_text(encoding="utf-8") for path in paths)
    for name, tool in red_config()["tools"].items():
        # A helper elsewhere may share the tool's name: the tool is the definition that takes what the page shows.
        defined = [set(re.findall(r"(\w+)\s*:", found.group(1)))
                   for found in re.finditer(r"\bdef " + name + r"\(([^()]*)\)\s*->", source)]
        assert defined, name
        shown = tool["signature"]
        assert shown.startswith(name + "(") and shown.endswith(")"), name
        params = {param.strip().rstrip("?") for param in shown[len(name) + 1:-1].split(",") if param.strip()}
        assert any(params <= real for real in defined), (name, params)


def test_the_ai_view_has_a_section_for_connected_apps_and_one_for_devices():
    """Who writes in the memory: the apps people connect and the devices that send what they saw."""
    cfg = red_config()
    sections = cfg["sections"]
    assert cfg["barSections"] == ["apps", "dispositivos"] and set(sections) == {"apps", "dispositivos"}
    for family in (family for family in cfg["families"] if "members" in family):
        section = sections[family["section"]]
        assert family["members"] == [item["name"] for item in section["items"]], family["id"]
        assert "ejemplo" in section["note"].lower() and section["title"].strip() and section["label"].strip()
        for item in section["items"]:
            assert item["detail"].strip() and item["when"].strip(), item["name"]
            assert set(item.get("tools", [])) <= set(cfg["tools"]), item["name"]
    assert {family.get("section") for family in cfg["families"]} >= {"apps", "dispositivos"}
    # Every app shown is one the front page tells people how to connect.
    home = (ROOT / "src/infinito3/remote_home.py").read_text(encoding="utf-8")
    for item in sections["apps"]["items"]:
        assert item["name"] in home, item["name"]


def test_the_ai_view_panels_have_their_content_and_say_it_is_an_example():
    cfg = red_config()
    cards = cfg["recall"]["cards"]
    assert 3 <= len(cards) <= 8
    for card in cards:
        assert card["title"].strip() and card["body"].strip() and card["when"].strip() and card["full"], card["title"]
    assert "ejemplo" in cfg["recall"]["note"].lower() and "ejemplo" in cfg["status"]["note"].lower()
    assert cfg["recall"]["call"].startswith("recall(") and cfg["status"]["call"].startswith("overview(")
    for metric in cfg["status"]["metrics"]:
        assert metric["label"].strip() and 0 <= metric["value"] <= metric.get("of", 100), metric["label"]


def test_the_ai_view_loads_only_its_own_files_and_runs_under_the_landing_policy():
    parsed = page(RED)
    for tag, attrs in parsed.tags:
        for name in ("src", "href"):
            value = attrs.get(name)
            if value is None or tag == "a" or value.startswith("#"):
                continue
            assert "://" not in value and not value.startswith("//"), (tag, value)
            assert (RED / value).resolve().is_file(), value
        assert "style" not in attrs, tag
        assert not any(name.startswith("on") for name in attrs), tag
    assert parsed.scripts_with_code == 0
    for name in ("red.css", "red.js", "herramientas.js"):
        text = (RED / name).read_text(encoding="utf-8")
        assert not re.search(r"""url\(\s*['"]?(https?:)?//""", text), name
        assert "@import" not in text and "fetch(" not in text and "XMLHttpRequest" not in text, name
        assert "innerHTML" not in text and "eval(" not in text, name


def test_the_landing_and_the_ai_view_link_to_each_other():
    assert any(tag == "a" and attrs.get("href") == "red/" and attrs.get("class") == "nav-red" for tag, attrs in page().tags)
    # On a phone the other section links go, but this one stays in the header.
    css = (LANDING / "landing.css").read_text(encoding="utf-8")
    assert ".nav nav { display: none; }" not in css and ".nav nav a:not(.nav-red) { display: none; }" in css
    assert any(tag == "a" and attrs.get("href") == "../" for tag, attrs in page(RED).tags)
    assert "redir /landing/red /landing/red/ 308" in SITE.read_text(encoding="utf-8")
