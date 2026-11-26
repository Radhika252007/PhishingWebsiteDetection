from __future__ import annotations

import ipaddress
import re
import socket
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, urlunsplit

import certifi
import urllib3


MODEL_FEATURES = (
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "CharContinuationRate",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "HasTitle",
    "DomainTitleMatchScore",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
)

EXCLUDED_FEATURES = (
    "URLSimilarityIndex",
    "TLDLegitimateProb",
    "URLCharProb",
    "LetterRatioInURL",
    "LineOfCode",
    "LargestLineLength",
)

MAX_HTML_BYTES = 1_000_000
MAX_REDIRECTS = 5
REQUEST_TIMEOUT = urllib3.Timeout(connect=4.0, read=6.0)
SOCIAL_HOSTS = (
    "facebook.com",
    "instagram.com",
    "linkedin.com",
    "pinterest.com",
    "t.me",
    "twitter.com",
    "x.com",
    "youtube.com",
)


def normalize_url(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("Enter a URL.")
    if len(value) > 2048:
        raise ValueError("The URL must be 2048 characters or fewer.")
    if any(character.isspace() for character in value):
        raise ValueError("The URL cannot contain spaces.")

    if "://" not in value:
        value = "https://" + value

    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        parsed.port
    except ValueError as exc:
        raise ValueError("Enter a valid HTTP or HTTPS URL.") from exc

    if parsed.scheme.lower() not in {"http", "https"} or not hostname:
        raise ValueError("Enter a valid HTTP or HTTPS URL.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs containing embedded credentials are not supported.")
    expected_port = 443 if parsed.scheme.lower() == "https" else 80
    if parsed.port is not None and parsed.port != expected_port:
        raise ValueError("Only standard HTTP (80) and HTTPS (443) ports are supported.")

    try:
        ascii_host = hostname.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise ValueError("The URL contains an invalid domain name.") from exc

    netloc = f"[{ascii_host}]" if ":" in ascii_host else ascii_host
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunsplit(
        (parsed.scheme.lower(), netloc, parsed.path or "/", parsed.query, "")
    )


def _is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _resolve_public_address(hostname: str, port: int) -> str:
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            results = socket.getaddrinfo(
                hostname, port, type=socket.SOCK_STREAM
            )
        except socket.gaierror as exc:
            raise ValueError("The URL's host could not be resolved.") from exc
        addresses = list(dict.fromkeys(result[4][0] for result in results))
    else:
        addresses = [str(literal)]

    if not addresses or any(not _is_public_address(address) for address in addresses):
        raise ValueError(
            "For safety, this app only fetches URLs hosted on public IP addresses."
        )
    return addresses[0]


class SafePageFetcher:
    """Fetches public pages while pinning each connection to its checked IP."""

    def fetch_html(self, url: str) -> tuple[str, str, int, int]:
        current_url = normalize_url(url)
        redirect_count = 0
        self_redirect_count = 0

        while True:
            parsed = urlsplit(current_url)
            host = parsed.hostname
            if host is None:
                raise ValueError("The URL does not contain a hostname.")

            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            address = _resolve_public_address(host, port)
            response, pool = self._request(current_url, host, port, address)
            try:
                if response.status in {301, 302, 303, 307, 308}:
                    location = response.headers.get("Location")
                    if not location:
                        raise ValueError("The website returned an invalid redirect.")
                    if redirect_count >= MAX_REDIRECTS:
                        raise ValueError("The website redirected too many times.")

                    next_url = normalize_url(urljoin(current_url, location))
                    next_host = urlsplit(next_url).hostname
                    redirect_count += 1
                    if next_host == host:
                        self_redirect_count += 1
                    current_url = next_url
                    continue

                if response.status < 200 or response.status >= 300:
                    raise ValueError(
                        f"The website returned HTTP {response.status}."
                    )

                content_type = response.headers.get("Content-Type", "").lower()
                if not any(
                    kind in content_type
                    for kind in ("text/html", "application/xhtml+xml")
                ):
                    raise ValueError("The URL did not return an HTML page.")

                body = response.read(MAX_HTML_BYTES + 1, decode_content=True)
                if len(body) > MAX_HTML_BYTES:
                    raise ValueError(
                        "The page is larger than the 1 MB analysis limit."
                    )
                encoding = response.headers.get("Content-Type", "")
                match = re.search(r"charset=([\w-]+)", encoding, re.IGNORECASE)
                charset = match.group(1) if match else "utf-8"
                try:
                    html = body.decode(charset, errors="replace")
                except LookupError:
                    html = body.decode("utf-8", errors="replace")
                return html, current_url, redirect_count, self_redirect_count
            finally:
                response.close()
                pool.close()

    @staticmethod
    def _request(url: str, host: str, port: int, address: str):
        parsed = urlsplit(url)
        request_target = urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
        host_header = f"[{host}]" if ":" in host else host
        default_port = 443 if parsed.scheme == "https" else 80
        if port != default_port:
            host_header = f"{host_header}:{port}"
        headers = {
            "Host": host_header,
            "User-Agent": "PhishingURLChecker/1.0",
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Encoding": "identity",
            "Connection": "close",
        }

        pool_options = {
            "host": address,
            "port": port,
            "timeout": REQUEST_TIMEOUT,
            "maxsize": 1,
            "block": True,
            "retries": False,
        }
        if parsed.scheme == "https":
            pool = urllib3.HTTPSConnectionPool(
                **pool_options,
                server_hostname=host,
                assert_hostname=host,
                cert_reqs="CERT_REQUIRED",
                ca_certs=certifi.where(),
            )
        else:
            pool = urllib3.HTTPConnectionPool(**pool_options)

        try:
            response = pool.request(
                "GET",
                request_target,
                headers=headers,
                redirect=False,
                retries=False,
                preload_content=False,
            )
            return response, pool
        except Exception:
            pool.close()
            raise


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: Counter[str] = Counter()
        self.links: list[str] = []
        self.form_actions: list[str] = []
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.meta_names: set[str] = set()
        self.icons = 0
        self.stylesheets = 0
        self.input_types: list[str] = []
        self.has_submit_button = False
        self._in_title = False
        self._in_script_or_style = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attributes = {key.lower(): value or "" for key, value in attrs}
        self.tags[tag] += 1

        if tag == "title":
            self._in_title = True
        elif tag in {"script", "style"}:
            self._in_script_or_style = True
        elif tag == "meta":
            self.meta_names.add(attributes.get("name", "").lower())
        elif tag == "input":
            input_type = attributes.get("type", "").lower()
            self.input_types.append(input_type)
            if input_type == "submit":
                self.has_submit_button = True
        elif tag == "button":
            if attributes.get("type", "submit").lower() == "submit":
                self.has_submit_button = True
        elif tag == "link":
            rel = attributes.get("rel", "").lower().split()
            if "icon" in rel:
                self.icons += 1
            if "stylesheet" in rel:
                self.stylesheets += 1
        elif tag == "a":
            self.links.append(attributes.get("href", ""))
        elif tag == "form":
            self.form_actions.append(attributes.get("action", ""))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
        elif tag in {"script", "style"}:
            self._in_script_or_style = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif not self._in_script_or_style:
            self.text_parts.append(data)


def extract_features(
    url: str,
    html: str,
    redirect_count: int = 0,
    self_redirect_count: int = 0,
) -> dict[str, float]:
    url = normalize_url(url)
    parsed_url = urlsplit(url)
    host = parsed_url.hostname or ""
    host_labels = host.strip(".").split(".")
    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0

    parser = PageParser()
    parser.feed(html)
    parser.close()
    title = " ".join(" ".join(parser.title_parts).split())
    page_text = " ".join(parser.text_parts)
    title_tokens = set(re.findall(r"[a-z0-9]+", title.lower()))
    domain_tokens = set(
        re.findall(r"[a-z0-9]+", host_labels[-2].lower())
        if len(host_labels) > 1
        else re.findall(r"[a-z0-9]+", host.lower())
    )
    title_match = (
        100.0 * len(domain_tokens & title_tokens) / len(domain_tokens)
        if domain_tokens
        else 0.0
    )

    url_chars = len(url)
    letters = sum(character.isalpha() for character in url)
    digits = sum(character.isdigit() for character in url)
    special_char_url = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)
    special_char_url = re.sub(r"^www\.", "", special_char_url, flags=re.IGNORECASE)
    special_char_url = special_char_url.rstrip("/")
    other_special_chars = sum(
        not character.isalnum() for character in special_char_url
    )
    obfuscated_chars = len(re.findall(r"%[0-9a-fA-F]{2}|@|0x[0-9a-fA-F]+", url))
    character_classes = [
        "letter" if char.isalpha() else "digit" if char.isdigit() else "other"
        for char in url
    ]
    continuation_rate = (
        sum(a == b for a, b in zip(character_classes, character_classes[1:]))
        / max(1, len(character_classes) - 1)
    )

    no_self_refs = 0
    no_external_refs = 0
    no_empty_refs = 0
    has_social_net = 0
    for href in parser.links:
        href = href.strip()
        if not href or href.startswith("#"):
            no_empty_refs += 1
            continue
        target = urlsplit(urljoin(url, href))
        target_host = (target.hostname or "").lower()
        if target_host and (
            target_host == host.lower()
            or target_host.endswith("." + host.lower())
        ):
            no_self_refs += 1
        elif target.scheme in {"http", "https"} and target_host:
            no_external_refs += 1
        if any(
            target_host == social_host or target_host.endswith("." + social_host)
            for social_host in SOCIAL_HOSTS
        ):
            has_social_net = 1

    has_external_form = 0
    for action in parser.form_actions:
        target_host = (urlsplit(urljoin(url, action)).hostname or "").lower()
        if target_host and target_host != host.lower() and not target_host.endswith(
            "." + host.lower()
        ):
            has_external_form = 1
            break

    url_lower = url.lower()
    page_text_lower = page_text.lower()
    combined_text = f"{url_lower} {title.lower()} {page_text_lower}"
    lines = html.splitlines() or [html]

    features = {
        "URLLength": float(url_chars),
        "DomainLength": float(len(host)),
        "IsDomainIP": float(is_ip),
        "CharContinuationRate": float(continuation_rate),
        "TLDLength": float(len(host_labels[-1]) if host_labels else 0),
        "NoOfSubDomain": float(max(0, len(host_labels) - 2)),
        "HasObfuscation": float(obfuscated_chars > 0),
        "NoOfObfuscatedChar": float(obfuscated_chars),
        "ObfuscationRatio": float(obfuscated_chars / max(1, url_chars)),
        "LetterRatioInURL": float(letters / max(1, url_chars)),
        "NoOfDegitsInURL": float(digits),
        "DegitRatioInURL": float(digits / max(1, url_chars)),
        "NoOfEqualsInURL": float(url.count("=")),
        "NoOfQMarkInURL": float(url.count("?")),
        "NoOfAmpersandInURL": float(url.count("&")),
        "NoOfOtherSpecialCharsInURL": float(other_special_chars),
        "SpacialCharRatioInURL": float(
            round(other_special_chars / max(1, url_chars), 3)
        ),
        "IsHTTPS": float(parsed_url.scheme == "https"),
        "LineOfCode": float(len(lines)),
        "LargestLineLength": float(max(map(len, lines), default=0)),
        "HasTitle": float(bool(title)),
        "DomainTitleMatchScore": float(title_match),
        "HasFavicon": float(parser.icons > 0),
        "Robots": float("robots" in parser.meta_names),
        "IsResponsive": float(
            "viewport" in parser.meta_names
        ),
        "NoOfURLRedirect": float(redirect_count),
        "NoOfSelfRedirect": float(self_redirect_count),
        "HasDescription": float("description" in parser.meta_names),
        "NoOfPopup": float(len(re.findall(r"window\s*\.\s*open\s*\(", html, re.I))),
        "NoOfiFrame": float(parser.tags["iframe"]),
        "HasExternalFormSubmit": float(has_external_form),
        "HasSocialNet": float(has_social_net),
        "HasSubmitButton": float(parser.has_submit_button),
        "HasHiddenFields": float("hidden" in parser.input_types),
        "HasPasswordField": float("password" in parser.input_types),
        "Bank": float(bool(re.search(r"\bbank(?:ing)?\b", combined_text))),
        "Pay": float(bool(re.search(r"\bpay(?:ment)?\b", combined_text))),
        "Crypto": float(bool(re.search(r"\bcrypto(?:currency)?\b", combined_text))),
        "HasCopyrightInfo": float(
            bool(re.search(r"©|\bcopyright\b|\bcopy\s*right\b", page_text, re.I))
        ),
        "NoOfImage": float(parser.tags["img"]),
        "NoOfCSS": float(parser.stylesheets + parser.tags["style"]),
        "NoOfJS": float(parser.tags["script"]),
        "NoOfSelfRef": float(no_self_refs),
        "NoOfEmptyRef": float(no_empty_refs),
        "NoOfExternalRef": float(no_external_refs),
    }

    return {name: features[name] for name in MODEL_FEATURES}


def fetch_page(url: str) -> tuple[str, str, int, int]:
    return SafePageFetcher().fetch_html(url)
