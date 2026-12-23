"""Which addresses are opened, and what is read from a page."""

import asyncio
import io
import socket

import pytest

pytest.importorskip("aiohttp")

from aiohttp import web  # noqa: E402
from astrbot_plugin_gpt_web import page as pages  # noqa: E402
from astrbot_plugin_gpt_web.page import Page, PageError, PageReader, Raw  # noqa: E402
from PIL import Image  # noqa: E402


def read(url, **options):
    return asyncio.run(PageReader().read(url, **{"render": False, **options}))


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost/",
        "http://127.1/",
        "http://2130706433/",
        "http://[::1]/",
        "http://[::ffff:192.168.1.1]/",
        "http://172.20.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://0.0.0.0/",
        "http://[64:ff9b::7f00:1]/",
        "http://[::10.0.0.1]/",
        "http://[fec0::1]/",
        "http://example.com:6185/",
        "file:///etc/passwd",
    ],
)
@pytest.mark.parametrize("proxy", ["", "http://127.0.0.1:9"])
def test_private_addresses_are_refused(monkeypatch, url, proxy):
    monkeypatch.setattr(pages, "NAME_SERVICES", ())
    with pytest.raises(PageError):
        read(url, proxy=proxy)
    with pytest.raises(PageError):
        asyncio.run(PageReader().look(url, proxy=proxy))


async def serve(routes, work):
    app = web.Application()
    for path, answer in routes.items():
        app.router.add_get(path, answer)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        return await work(f"http://127.0.0.1:{port}", port)
    finally:
        await runner.cleanup()


def test_redirect_into_the_private_network_is_refused(monkeypatch):
    real = pages.is_public
    hits = []

    async def away(request):
        raise web.HTTPFound("http://127.0.0.2/secret")

    async def work(base, port):
        monkeypatch.setattr(pages, "PORTS", {80, port})
        monkeypatch.setattr(pages, "is_public", lambda a: a == "127.0.0.1" or real(a))
        with pytest.raises(PageError, match="内网"):
            await PageReader().read(f"{base}/go", render=False)

    asyncio.run(serve({"/go": away}, work))
    assert not hits


def test_name_that_turns_private_is_refused_when_connecting(monkeypatch):
    """The address is checked again by the connection itself."""

    async def passes(url, proxy):
        return None

    monkeypatch.setattr(pages, "check_host", passes)
    with pytest.raises(PageError, match="连不上"):
        read("http://localhost/")


@pytest.mark.parametrize(
    ("proxy", "real", "local", "refused"),
    [
        # Where a site is blocked, the own network may answer with anything.
        ("http://proxy", ["142.250.1.1"], ["127.0.0.1"], None),
        ("", None, ["174.132.167.252", "2001::1"], None),
        # The proxy could take the private one of two.
        ("http://proxy", ["142.250.1.1", "10.0.0.5"], ["142.250.1.1"], "内网"),
        # Names that only the own network knows.
        ("http://proxy", [], ["172.18.0.3"], "找不到"),
        ("", None, ["172.18.0.3"], "内网"),
        # Nobody could be asked through the proxy.
        ("http://proxy", None, ["172.18.0.3"], "内网"),
    ],
)
def test_the_real_address_decides(monkeypatch, proxy, real, local, refused):
    async def ask(host, proxy):
        return real

    monkeypatch.setattr(pages, "real_addresses", ask)
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", (x, 0)) for x in local]
    )
    check = pages.check_host("https://site.example/", proxy)
    if refused is None:
        asyncio.run(check)
    else:
        with pytest.raises(PageError, match=refused):
            asyncio.run(check)


def test_only_public_addresses_are_connected_to(monkeypatch):
    async def resolve(self, host, port=0, family=0):
        return [{"host": "127.0.0.1"}, {"host": "8.8.8.8"}, {"host": "2001::1"}]

    monkeypatch.setattr(pages.aiohttp.ThreadedResolver, "resolve", resolve)

    async def work():
        return await pages.PublicResolver().resolve("site.example")

    assert [item["host"] for item in asyncio.run(work())] == ["8.8.8.8"]


def test_article_is_read_without_the_frame():
    body = (
        "<html><head><title>首页 - 站</title><meta property='og:title' content='标题'>"
        "</head><body><nav>菜单</nav><main><h1>标题</h1><p>"
        + "正文。"
        * 100
        + "<a href='/b'>下一篇</a></p></main><footer>备案</footer><script>1</script>"
        "</body></html>"
    ).encode("gb18030")
    page = pages.to_page(Raw("https://a.com/x/", 200, "text/html", "gb18030", body))
    assert page.title == "标题" and not page.thin
    assert "[下一篇](https://a.com/b)" in page.text
    assert "菜单" not in page.text and "备案" not in page.text


def test_empty_shell_goes_to_the_renderer(monkeypatch):
    shell = b"<html><body><div id=app></div><script src=a.js></script></body></html>"

    async def opened(self, url, proxy):
        return Raw(url, 200, "text/html", None, shell)

    async def rendered(self, url, proxy):
        return Page(url, "店", "真正的内容")

    monkeypatch.setattr(pages, "check_host", lambda *a, **k: asyncio.sleep(0))
    monkeypatch.setattr(PageReader, "_open", opened)
    monkeypatch.setattr(PageReader, "_render", rendered)
    assert read("https://a.com", render=True).text == "真正的内容"
    with pytest.raises(PageError, match="没有文字"):
        read("https://a.com", render=False)


def test_page_is_seen_screen_by_screen(monkeypatch):
    """The model scrolls by number, and must learn where the page ends."""
    colors = ["red", "lime", "blue"]
    whole = Image.new("RGB", (100, 240))
    for index, color in enumerate(colors):
        whole.paste(color, (0, index * 100, 100, 240))
    asked = []

    async def capture(self, url, kind, proxy):
        asked.append(kind)
        picture = whole if kind == "pageshot" else whole.crop((0, 0, 100, 100))
        buffer = io.BytesIO()
        picture.save(buffer, "PNG")
        return buffer.getvalue()

    monkeypatch.setattr(pages, "check_host", lambda *a, **k: asyncio.sleep(0))
    monkeypatch.setattr(PageReader, "_capture", capture)

    async def work():
        reader = PageReader()
        shots = [await reader.look("https://a.com", number) for number in (1, 2, 3)]
        with pytest.raises(PageError, match="第 3 屏就结束了"):
            await reader.look("https://a.com", 4)
        return shots

    shots = asyncio.run(work())
    # The whole page is only fetched to scroll, and only once.
    assert asked == ["screenshot", "pageshot"]
    assert [shot.screens for shot in shots] == [0, 3, 3]
    for shot, color in zip(shots, [(254, 0, 0), (0, 255, 1), (0, 0, 254)], strict=True):
        with Image.open(io.BytesIO(shot.data)) as image:
            assert image.format == "JPEG"
            middle = image.getpixel((50, image.height // 2))
            assert all(abs(a - b) < 12 for a, b in zip(middle, color, strict=True))


def test_long_page_can_be_read_to_the_end():
    page = Page("https://a.com", "长文", "".join(str(i % 10) for i in range(2500)))
    first = pages.excerpt(page, 1, 1000)
    assert "start 填 1001" in first and "全文 2500 字" in first
    last = pages.excerpt(page, 2001, 1000)
    assert page.text[2000:] in last and "结束" in last
